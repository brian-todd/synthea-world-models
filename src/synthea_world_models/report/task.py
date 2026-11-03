"""Per-task evaluation (``swm task report``).

Every model's predictions come from pinned runs (``reports/tasks/<name>/runs.json``):

- ``baselines``: ``swm task baselines`` (prevalence, age-only, LightGBM)
- ``probe``: ``swm task probe``
- ``score``: ``swm wm score`` over the index set's val and evaluation simulations

The simulation's estimate is ``p_sim`` (primary sets) or ``p_sim_sens`` (sensitivity sets). It
is recalibrated per (outcome, sensitivity) with a Platt map fitted on val. Smoothing uses
the futures the estimate conditions on: those that didn't die within the horizon for primary
sets of ``exclude`` outcomes (``K - n_dead``), all K otherwise.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from synthea_world_models.config import RUNS_DIR, EvalConfig
from synthea_world_models.eval.metrics import bootstrap, patient_weights, reliability
from synthea_world_models.eval.recalibrate import Platt, fit_platt
from synthea_world_models.runs import finished_run, latest_run, read_json, run_config
from synthea_world_models.tasks.build import task_frames
from synthea_world_models.tasks.spec import TaskSpec

ROLES = ("baselines", "probe", "score")
KEYS = ["patient_id", "index_time", "set", "outcome"]
PAIRS = [
    ("probe", "lightgbm"),
    ("simulation", "lightgbm"),
    ("simulation", "probe"),
    ("simulation_cal", "lightgbm"),
]
SUBGROUPS = ("age_group", "index_class", "sex", "race", "ethnicity")


def run_names(task: str) -> dict[str, str]:
    """The run name each role gets from its command."""
    return {
        "baselines": f"task-baselines-{task}",
        "probe": f"task-probe-{task}",
        "score": f"wm-score-{task}",
    }


def resolve_runs(
    task: str,
    pinned: dict[str, str],
    latest: bool,
    runs_dir: Path = RUNS_DIR,
) -> dict[str, Path]:
    """Run directories per role: ``pinned`` names, else (with ``latest``) the newest finished
    run with the role's name."""
    out = {k: finished_run(v, runs_dir) for k, v in pinned.items() if k in ROLES and v}
    if latest:
        for role, name in run_names(task).items():
            if role not in out:
                out[role] = latest_run(name, runs_dir)
    missing = [r for r in ROLES if r not in out]
    if missing:
        raise FileNotFoundError(f"no run pinned for {missing}; pass them or use --latest")
    return out


def _source(run: Path) -> str | None:
    src = run_config(run).get("source_run")
    return None if src is None else Path(src).name


def training_run(runs: dict[str, Path]) -> str:
    """The training run behind the probe and every scored simulation (they must agree)."""
    sims = run_config(runs["score"])["sim_runs"]
    sources = {_source(runs["score"].parent / Path(s).name) for s in sims}
    sources.add(_source(runs["probe"]))
    if len(sources) != 1 or None in sources:
        raise ValueError(f"probe and simulations come from different training runs: {sources}")
    return str(next(iter(sources)))


# ---------------------------------------------------------------------- predictions


def sim_frame(task: TaskSpec, score_run: Path) -> pl.DataFrame:
    """``KEYS, p_simulation, n_sim, label_sim`` from a score run."""
    include = [o.name for o in task.outcomes if o.death == "include"]
    sens = pl.col("set").str.ends_with("_sensitivity")
    conditional = ~sens & ~pl.col("outcome").is_in(include)
    return pl.read_parquet(score_run / "predictions.parquet").select(
        *KEYS,
        pl.when(sens).then(pl.col("p_sim_sens")).otherwise(pl.col("p_sim")).alias("p_simulation"),
        pl.when(conditional)
        .then(pl.col("k") - pl.col("n_dead"))
        .otherwise(pl.col("k"))
        .cast(pl.Float64)
        .alias("n_sim"),
        pl.col("label").alias("label_sim"),
    )


def _is_sens(s: str) -> bool:
    return s.endswith("_sensitivity")


def recalibration(sim: pl.DataFrame) -> dict[tuple[str, bool], Platt]:
    """Platt maps fitted on val, per (outcome, sensitivity set)."""
    val = sim.filter(pl.col("set").is_in(["val", "val_sensitivity"]))
    if val.is_empty():
        raise ValueError("the score run has no val predictions to recalibrate on")
    maps = {}
    for (outcome, s), df in val.group_by("outcome", "set"):
        maps[(str(outcome), _is_sens(str(s)))] = fit_platt(
            df["p_simulation"].to_numpy(),
            df["n_sim"].to_numpy(),
            df["label_sim"].to_numpy(),
            patient_weights(df["patient_id"].to_numpy()),
        )
    return maps


def joined_predictions(
    task: TaskSpec, runs: dict[str, Path], maps: dict[tuple[str, bool], Platt]
) -> pl.DataFrame:
    """One row per (index time, set, outcome) in the evaluation sets, with ``p_<model>``."""
    sim = sim_frame(task, runs["score"])
    parts = []
    for (outcome, s), df in sim.group_by("outcome", "set"):
        if str(s) in ("val", "val_sensitivity"):
            continue
        f = maps[(str(outcome), _is_sens(str(s)))]
        cal = f(df["p_simulation"].to_numpy(), df["n_sim"].to_numpy())
        parts.append(df.with_columns(pl.Series("p_simulation_cal", cal)))
    sim = pl.concat(parts).drop("n_sim")
    base = (
        pl.read_parquet(runs["baselines"] / "predictions.parquet")
        .select(*KEYS, "split", "label", "p_prevalence", "p_age_only", "p_lightgbm")
        .filter(~pl.col("set").is_in(["val", "val_sensitivity"]))
    )
    probe = pl.read_parquet(runs["probe"] / "predictions.parquet").select(*KEYS, "p_probe")
    out = base
    for df in [probe, sim]:
        # keep the baselines' row order: ECE bins tied predictions in row order
        out = out.join(df, on=KEYS, how="inner", maintain_order="left")
    if out.height != base.height:
        raise ValueError(f"joined {out.height} rows of {base.height}: predictions don't line up")
    if not (out["label"] == out["label_sim"]).all():
        raise ValueError("simulation labels differ from the baselines' labels")
    return out.drop("label_sim")


def models_of(preds: pl.DataFrame) -> list[str]:
    """Model names, from the ``p_<model>`` columns."""
    return [c[2:] for c in preds.columns if c.startswith("p_")]


# ---------------------------------------------------------------------- metrics


def eval_sets(preds: pl.DataFrame, outcome: str) -> list[str]:
    """The outcome's evaluation sets: test, then other populations, then sensitivity sets."""
    present = set(preds.filter(pl.col("outcome") == outcome)["set"].unique().to_list())
    primary = sorted(s for s in present if not _is_sens(s))
    primary.sort(key=lambda s: s != "test")  # test first, then other populations
    return primary + [f"{s}_sensitivity" for s in primary if f"{s}_sensitivity" in present]


def discrimination(task: TaskSpec, preds: pl.DataFrame, ecfg: EvalConfig) -> dict[str, Any]:
    """Per outcome and evaluation set: sizes, bootstrap metrics and paired differences, and
    (primary sets) reliability curves and mean predictions."""
    models = models_of(preds)
    out: dict[str, Any] = {}
    for o in task.outcomes:
        res: dict[str, Any] = {"evals": {}, "reliability": {}, "sizes": {}, "mean_p": {}}
        for s in eval_sets(preds, o.name):
            df = preds.filter((pl.col("outcome") == o.name) & (pl.col("set") == s))
            y = df["label"].to_numpy()
            pids = df["patient_id"].to_numpy()
            p = {m: df[f"p_{m}"].to_numpy() for m in models}
            w = patient_weights(pids)
            res["sizes"][s] = {
                "index_times": df.height,
                "patients": len(np.unique(pids)),
                "positives": int(y.sum()),
                "positive_patients": len(np.unique(pids[y.astype(bool)])),
                "rate": float(np.average(y, weights=w)),
            }
            t = bootstrap(y, p, pids, ecfg.bootstrap_reps, ecfg.bootstrap_seed, PAIRS)
            res["evals"][s] = t.to_dicts()
            if not _is_sens(s):
                res["reliability"][s] = {
                    m: [a.tolist() for a in reliability(y, v, w, ecfg.calibration_bins)]
                    for m, v in p.items()
                }
                res["mean_p"][s] = {m: float(np.average(v, weights=w)) for m, v in p.items()}
        out[o.name] = res
    return out


def subgroup_table(
    df: pl.DataFrame, preds: dict[str, np.ndarray], cols: list[str], ecfg: EvalConfig
) -> list[dict[str, Any]]:
    """Per value of each subgroup column: size, base rate and (with at least 20 patients and
    both labels) each model's AUROC and Brier with bootstrap intervals."""
    y = df["label"].to_numpy()
    pids_all = df["patient_id"].to_numpy()
    rows = []
    for col in cols:
        values = df[col].to_numpy()
        for v in sorted(set(values.tolist()), key=str):
            m = values == v
            pids = pids_all[m]
            n_pat = len(np.unique(pids))
            row: dict[str, Any] = {
                "subgroup": col,
                "value": str(v),
                "index_times": int(m.sum()),
                "patients": n_pat,
                "base_rate": float(np.average(y[m], weights=patient_weights(pids))),
            }
            if n_pat >= 20 and 0 < row["base_rate"] < 1:
                t = bootstrap(
                    y[m],
                    {k: p[m] for k, p in preds.items()},
                    pids,
                    ecfg.bootstrap_reps // 5,
                    ecfg.bootstrap_seed,
                )
                for r in t.filter(pl.col("metric").is_in(["auroc", "brier"])).iter_rows(named=True):
                    row[f"{r['model']}_{r['metric']}"] = r["value"]
                    row[f"{r['model']}_{r['metric']}_ci"] = (r["lo"], r["hi"])
            rows.append(row)
    return rows


def subgroups(task: TaskSpec, preds: pl.DataFrame, ecfg: EvalConfig) -> dict[str, Any]:
    """Subgroup tables on main test (primary set)."""
    rows = task_frames(task)[task.populations.train]
    cols = [c for c in SUBGROUPS if c in rows.columns]
    rows = rows.select("patient_id", "index_time", *cols)
    models = models_of(preds)
    out = {}
    for o in task.outcomes:
        df = preds.filter((pl.col("outcome") == o.name) & (pl.col("set") == "test"))
        df = df.join(rows, on=["patient_id", "index_time"], how="left")
        p = {m: df[f"p_{m}"].to_numpy() for m in models}
        out[o.name] = subgroup_table(df, p, cols, ecfg)
    return out


def costs(runs: dict[str, Path]) -> dict[str, Any]:
    """GPU time per simulation run and CPU time to score it."""
    score = read_json(runs["score"] / "summary.json")
    sims = []
    for s in score:
        d = runs["score"].parent / s["sim_run"]
        summ = read_json(d / "summary.json") if (d / "summary.json").exists() else {}
        sims.append(
            {
                "sim_run": s["sim_run"],
                "set": s["set"],
                "index_times": summ.get("index_times"),
                "futures": summ.get("rows"),
                "gpu_minutes": summ["seconds"] / 60 if "seconds" in summ else None,
                "score_seconds": s["seconds"],
                "score_ms_per_index_time": 1000 * (s["seconds_per_index_time"] or 0),
            }
        )
    return {"simulations": sims}


def evaluate(task: TaskSpec, runs: dict[str, Path], ecfg: EvalConfig) -> dict[str, Any]:
    """Everything in the task report (``report.json``)."""
    train = training_run(runs)
    maps = recalibration(sim_frame(task, runs["score"]))
    preds = joined_predictions(task, runs, maps)
    probe = read_json(runs["probe"] / "results.json")
    return {
        "task": task.model_dump(mode="json"),
        "runs": {k: v.name for k, v in runs.items()} | {"train": train},
        "git": {k: read_json(v / "git.json").get("commit") for k, v in runs.items()},
        "models": models_of(preds),
        "pairs": PAIRS,
        "probe": {o: {k: v for k, v in r.items() if k != "grid"} for o, r in probe.items()},
        "recalibration": [
            {"outcome": o, "sensitivity": sens, "a": f.a, "b": f.b}
            for (o, sens), f in sorted(maps.items())
        ],
        "discrimination": discrimination(task, preds, ecfg),
        "subgroups": subgroups(task, preds, ecfg),
        "costs": costs(runs),
    }
