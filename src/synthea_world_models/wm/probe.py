"""``swm task probe``: the world-model probe for any task.

Embeddings (the final hidden state at the index time, ``embed``) depend only on the
training run and the index set, so they are cached per (training run, index set, population)
in ``data/processed/<pop>/embeddings/<training run>/<index key>.npy``, row-aligned with the
index set file. Every task on that index set reuses them.

Per outcome: standardize on the outcome's train set, then ``fit_probe`` (C on val; refit
on val when the train-val gap is large). Predictions cover val and every evaluation set.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from synthea_world_models.config import ProbeConfig, WorldModelConfig
from synthea_world_models.datasets import processed_dir
from synthea_world_models.eval.metrics import patient_weights
from synthea_world_models.runs import RunContext
from synthea_world_models.tasks.build import index_set_path, task_frames
from synthea_world_models.tasks.sets import analysis_sets, prediction_frame
from synthea_world_models.tasks.spec import TaskSpec
from synthea_world_models.tokenizer.codec import build_input
from synthea_world_models.tokenizer.store import TokenStore
from synthea_world_models.tokenizer.vocab import Tokenizer
from synthea_world_models.wm.model import GPT
from synthea_world_models.wm.run import index_frame, items

Embedder = Callable[[pl.DataFrame, str], np.ndarray]  # (index frame, population) -> features


@torch.no_grad()
def embed(
    model: GPT,
    tok: Tokenizer,
    idx: pl.DataFrame,
    store: TokenStore,
    batch_tokens: int,
    device: torch.device,
) -> np.ndarray:
    """Final-layer hidden state (after the last norm) at the last input token."""
    ctx = model.cfg.context_length
    inputs = [
        build_input(it.tokens, it.times, it.index_s, it.sex, it.birth_s, tok, ctx)[0]
        for it in items(idx, store)
    ]
    order = np.argsort([-len(x) for x in inputs], kind="stable")
    out = np.zeros((len(inputs), model.cfg.d_model), dtype=np.float32)
    i = 0
    bar = tqdm(total=len(inputs), desc="embed", leave=False)
    while i < len(order):
        t = len(inputs[order[i]])
        b = max(1, batch_tokens // t)
        rows = order[i : i + b]
        ids = np.full((len(rows), t), tok.pad_id, dtype=np.int64)
        for r, j in enumerate(rows):
            ids[r, : len(inputs[j])] = inputs[j]
        last = torch.tensor([len(inputs[j]) - 1 for j in rows], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, _ = model(torch.from_numpy(ids).to(device))
        out[rows] = h[torch.arange(len(rows), device=device), last].float().cpu().numpy()
        i += b
        bar.update(len(rows))
    bar.close()
    return out


def _fit_lr(x: np.ndarray, y: np.ndarray, w: np.ndarray, c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=5000).fit(x, y, sample_weight=w)


def fit_probe(
    xs: dict[str, np.ndarray],
    ys: dict[str, np.ndarray],
    ws: dict[str, np.ndarray],
    val_groups: np.ndarray,
    pcfg: ProbeConfig,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """L2 logistic regression on standardized embeddings: C by val log loss; if the train-val
    AUROC gap exceeds ``max_gap_auroc``, refit on val with C by grouped 5-fold CV."""
    grid = []
    fits = {}
    for c in pcfg.c_grid:
        fits[c] = _fit_lr(xs["train"], ys["train"], ws["train"], c)
        p = fits[c].predict_proba(xs["val"])[:, 1]
        grid.append(
            {
                "C": c,
                "val_logloss": log_loss(ys["val"], p, sample_weight=ws["val"]),
                "val_auroc": roc_auc_score(ys["val"], p, sample_weight=ws["val"]),
            }
        )
    best = min(grid, key=lambda g: g["val_logloss"])
    lr = fits[best["C"]]

    def auroc(k: str, m: LogisticRegression = lr) -> float:
        return float(roc_auc_score(ys[k], m.predict_proba(xs[k])[:, 1], sample_weight=ws[k]))

    train_auroc, val_auroc = auroc("train"), auroc("val")
    gap = train_auroc - val_auroc
    info: dict[str, Any] = {
        "grid": grid,
        "C": best["C"],
        "train_auroc": train_auroc,
        "val_auroc": val_auroc,
        "train_val_gap": gap,
        "refit_on_val": False,
    }
    if gap > pcfg.max_gap_auroc:
        # the probe may be reading memorized training futures; refit on val with grouped CV
        cv = []
        for c in pcfg.c_grid:
            losses = []
            for tr, te in GroupKFold(5).split(xs["val"], ys["val"], val_groups):
                m = _fit_lr(xs["val"][tr], ys["val"][tr], ws["val"][tr], c)
                losses.append(
                    log_loss(
                        ys["val"][te],
                        m.predict_proba(xs["val"][te])[:, 1],
                        sample_weight=ws["val"][te],
                        labels=[0, 1],
                    )
                )
            cv.append({"C": c, "cv_logloss": float(np.mean(losses))})
        c_val = min(cv, key=lambda g: g["cv_logloss"])["C"]
        lr = _fit_lr(xs["val"], ys["val"], ws["val"], c_val)
        info |= {"refit_on_val": True, "val_cv": cv, "C": c_val}
    return lr, info


def embeddings_path(population: str, train_run: str, index_key: str) -> Path:
    return processed_dir(population) / "embeddings" / train_run / f"{index_key}.npy"


def index_embeddings(
    population: str, train_run: str, index_key: str, embedder: Embedder, rebuild: bool = False
) -> np.ndarray:
    """Embeddings for every row of an index set, computed once and cached."""
    idx = index_frame(population, index_key, None)
    path = embeddings_path(population, train_run, index_key)
    if path.exists() and not rebuild:
        x = np.load(path)
        if x.shape[0] != idx.height:
            raise ValueError(f"{path} has {x.shape[0]} rows; the index set has {idx.height}")
        return x
    x = embedder(idx, population)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    meta = {
        "train_run": train_run,
        "index_key": index_key,
        "population": population,
        "rows": int(x.shape[0]),
        "dim": int(x.shape[1]),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return x


def task_embeddings(
    task: TaskSpec,
    frames: dict[str, pl.DataFrame],
    train_run: str,
    embedder: Embedder,
    rebuild: bool = False,
) -> dict[str, np.ndarray]:
    """Embeddings per task row (same order as ``frames``)."""
    out = {}
    for pop, df in frames.items():
        key = task.index.key(pop)
        emb = index_embeddings(pop, train_run, key, embedder, rebuild)
        pos = pl.read_parquet(
            index_set_path(pop, key), columns=["patient_id", "index_time"]
        ).with_row_index("_pos")
        rows = df.select("patient_id", "index_time").join(
            pos, on=["patient_id", "index_time"], how="left", validate="1:1", maintain_order="left"
        )
        if rows["_pos"].null_count():
            raise ValueError(f"{pop}: task rows missing from index set {key}")
        out[pop] = emb[rows["_pos"].to_numpy()]
    return out


def run_task_probe(
    task: TaskSpec,
    cfg: WorldModelConfig,
    train_run: str,
    embedder: Embedder,
    run: RunContext,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Fit the probe per outcome; writes ``predictions.parquet`` for val and every evaluation
    set and returns the fit details per outcome."""
    frames = task_frames(task)
    emb = task_embeddings(task, frames, train_run, embedder, rebuild)
    results: dict[str, Any] = {}
    preds = []
    for o in task.outcomes:
        sets = analysis_sets(task, o, frames)
        raw = {k: emb[p][m] for k, (p, m) in sets.items()}
        scaler = StandardScaler().fit(raw["train"])
        xs = {k: scaler.transform(v) for k, v in raw.items()}
        sub = {k: frames[p].filter(pl.Series(m)) for k, (p, m) in sets.items()}
        ys = {k: df[o.name].to_numpy().astype(int) for k, df in sub.items()}
        ws = {k: patient_weights(df["patient_id"].to_numpy()) for k, df in sub.items()}
        lr, info = fit_probe(xs, ys, ws, sub["val"]["patient_id"].to_numpy(), cfg.probe)
        for k in sets:
            if k not in ("train", "val") and 0 < ys[k].sum() < len(ys[k]):
                p = lr.predict_proba(xs[k])[:, 1]
                info[f"{k}_auroc"] = float(roc_auc_score(ys[k], p, sample_weight=ws[k]))
        run.log(event="probe", outcome=o.name, **{k: v for k, v in info.items() if k != "grid"})
        results[o.name] = info
        for k, (p, m) in sets.items():
            if k != "train":
                pr = {"probe": lr.predict_proba(xs[k])[:, 1]}
                preds.append(prediction_frame(frames[p], m, o.name, k, pr))
    pl.concat(preds).write_parquet(run.path("predictions.parquet"))
    return results
