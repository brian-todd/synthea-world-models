"""``swm task baselines``: prevalence, age-only and LightGBM per outcome.

LightGBM uses the generic features (``baselines.generic``): bag of codes, common labs,
encounter recency and task-aware features. Models are fit on the train population's train
split with per-patient weights over each outcome's primary set (``tasks.sets``); LightGBM
stops early on val. Evaluation happens in the task report; this writes predictions for val
and every evaluation set.
"""

from typing import Any

import polars as pl

from synthea_world_models.baselines.generic import Features, Vocab, generic_features
from synthea_world_models.baselines.models import LightGBMModel, Prevalence, fit_age_only
from synthea_world_models.config import BaselinesConfig
from synthea_world_models.datasets import processed_dir
from synthea_world_models.eval.metrics import patient_weights
from synthea_world_models.runs import RunContext
from synthea_world_models.tasks.build import task_frames
from synthea_world_models.tasks.sets import analysis_sets, prediction_frame
from synthea_world_models.tasks.spec import TaskSpec


def features(
    task: TaskSpec, frames: dict[str, pl.DataFrame], tokenizer: str
) -> tuple[dict[str, Features], dict[str, Any]]:
    """Generic features per population, with a vocabulary from the train population."""
    vocab = Vocab.from_catalog(task.populations.train, tokenizer)
    out = {
        p: generic_features(processed_dir(p) / "events.parquet", df, vocab, list(task.outcomes))
        for p, df in frames.items()
    }
    info = {
        "classes": vocab.classes,
        "labs": vocab.labs,
        "vocabulary": vocab.codes.height,
        "n_features": len(out[task.populations.train].names),
    }
    return out, info


def run_task_baselines(
    task: TaskSpec, cfg: BaselinesConfig, tokenizer: str, run: RunContext
) -> dict[str, Any]:
    """Fit the baselines per outcome; writes ``predictions.parquet`` and returns the fit
    details (prevalence, best iteration, top features) per outcome."""
    frames = task_frames(task)
    feats, info = features(task, frames, tokenizer)
    run.log(event="features", **{k: v for k, v in info.items() if k != "labs"})
    names = feats[task.populations.train].names
    categorical = feats[task.populations.train].categorical
    results: dict[str, Any] = {"features": info, "outcomes": {}}
    preds_out = []
    for o in task.outcomes:
        sets = analysis_sets(task, o, frames)
        rows = {k: frames[p].filter(pl.Series(m)) for k, (p, m) in sets.items()}
        w = {k: patient_weights(df["patient_id"].to_numpy()) for k, df in rows.items()}
        y = {k: df[o.name].to_numpy() for k, df in rows.items()}
        x = {k: feats[p].rows(m) for k, (p, m) in sets.items()}
        age = {k: df["age"].to_numpy() for k, df in rows.items()}
        prev = Prevalence().fit(y["train"], w["train"])
        age_model = fit_age_only(age["train"], y["train"], w["train"], cfg.age_only)
        gbm = LightGBMModel(cfg.lightgbm, cfg.seed).fit(
            x["train"], y["train"], w["train"], x["val"], y["val"], w["val"], names, categorical
        )
        assert gbm.booster is not None
        run.log(event="fit", outcome=o.name, best_iteration=gbm.booster.best_iteration)
        results["outcomes"][o.name] = {
            "prevalence": prev.rate,
            "best_iteration": gbm.booster.best_iteration,
            "importance": gbm.importance().head(30).to_dicts(),
        }
        for name in [k for k in sets if k != "train"]:
            preds = {
                "prevalence": prev.predict(len(y[name])),
                "age_only": age_model.predict_proba(age[name].reshape(-1, 1))[:, 1],
                "lightgbm": gbm.predict(x[name]),
            }
            pop, mask = sets[name]
            preds_out.append(prediction_frame(frames[pop], mask, o.name, name, preds))
    pl.concat(preds_out).write_parquet(run.path("predictions.parquet"))
    return results
