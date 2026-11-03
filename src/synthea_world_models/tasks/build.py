"""``swm task build``: index sets, cohort, labels, counts and the
simulability audit for one task.

Writes, per population:
- ``data/processed/<pop>/index_sets/<key>.parquet`` (+ ``.json``): the sampled index set,
  unlabeled, shared by every task with the same index spec;
- ``data/processed/<pop>/tasks/<name>.parquet``: the cohort's rows with label columns.

And ``reports/tasks/<name>/build.{json,md}`` with counts per split and the audit.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from synthea_world_models.config import DataConfig, resolve
from synthea_world_models.datasets import load_patients, processed_dir
from synthea_world_models.eval.metrics import patient_weights
from synthea_world_models.tasks.index import (
    apply_cohort,
    build_index_set,
    cohort_matchers,
    label,
    scan_events,
)
from synthea_world_models.tasks.sets import primary
from synthea_world_models.tasks.simulability import (
    agreement,
    audit_sample,
    coverage,
    matching_tokens,
    threshold_bins,
)
from synthea_world_models.tasks.spec import TaskSpec
from synthea_world_models.tokenizer.store import TokenStore, store_dir, tokenizer_path
from synthea_world_models.tokenizer.vocab import Tokenizer

REPORTS = Path("reports/tasks")


def index_set_path(population: str, key: str) -> Path:
    return processed_dir(population) / "index_sets" / f"{key}.parquet"


def task_path(population: str, name: str) -> Path:
    return processed_dir(population) / "tasks" / f"{name}.parquet"


def load_task_rows(population: str, name: str) -> pl.DataFrame:
    return pl.read_parquet(task_path(population, name))


def task_frames(task: TaskSpec) -> dict[str, pl.DataFrame]:
    """The task's rows in its train and evaluation populations."""
    pops = dict.fromkeys([task.populations.train, *task.populations.eval])
    return {p: load_task_rows(p, task.name) for p in pops}


def index_set(
    task: TaskSpec, population: str, events: pl.DataFrame, cfg: DataConfig, rebuild: bool
) -> tuple[pl.DataFrame, str]:
    """The task's index set in ``population``, built once per spec and reused."""
    key = task.index.key(population)
    path = index_set_path(population, key)
    if path.exists() and not rebuild:
        return pl.read_parquet(path), key
    idx = build_index_set(
        events, load_patients(population), task.index, cfg.end_date, cfg.age_groups
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    idx.write_parquet(path)
    meta = {
        "key": key,
        "population": population,
        "index": task.index.model_dump(mode="json"),
        "end_date": cfg.end_date.isoformat(),
        "rows": idx.height,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return idx, key


def split_counts(rows: pl.DataFrame, task: TaskSpec) -> list[dict[str, Any]]:
    """Per split and outcome: the evaluated set's size, positives and patient-weighted rate.

    For ``death = "exclude"`` outcomes this is the primary set (deaths in the window removed).
    """
    out = []
    for split in sorted(rows["split"].unique().to_list()):
        df = rows.filter(pl.col("split") == split)
        for o in task.outcomes:
            d = df.filter(primary(o))
            y = d[o.name]
            w = patient_weights(d["patient_id"].to_numpy())
            out.append(
                {
                    "split": split,
                    "outcome": o.name,
                    "index_times": d.height,
                    "patients": d["patient_id"].n_unique(),
                    "positives": int(y.sum()),
                    "positive_patients": d.filter(y)["patient_id"].n_unique(),
                    "rate": float(np.average(y.to_numpy(), weights=w)) if d.height else None,
                    "deaths_excluded": df.height - d.height,
                }
            )
    return out


def build_task(
    task: TaskSpec,
    cfg: DataConfig,
    tokenizer: str = "main",
    audit_split: str = "val",
    audit_n: int = 2000,
    rebuild_index: bool = False,
) -> dict[str, Any]:
    pops = list(dict.fromkeys([task.populations.train, *task.populations.eval]))
    matchers = [
        task.index.trigger,
        *(o.event for o in task.outcomes),
        *cohort_matchers(task.cohort),
    ]
    summary: dict[str, Any] = {"task": task.model_dump(mode="json"), "populations": {}}
    tok = Tokenizer.load(tokenizer_path(tokenizer))
    for pop in pops:
        events = scan_events(pop, *matchers)
        idx, key = index_set(task, pop, events, cfg, rebuild_index)
        rows = label(apply_cohort(idx, events, task.cohort), events, task)
        rows = rows.with_columns(pl.lit(key).alias("index_key"))
        task_path(pop, task.name).parent.mkdir(parents=True, exist_ok=True)
        rows.write_parquet(task_path(pop, task.name))
        summary["populations"][pop] = {
            "index_key": key,
            "index_set_rows": idx.height,
            "cohort_rows": rows.height,
            "counts": split_counts(rows, task),
        }
        if pop == task.populations.train:
            train_ids = load_patients(pop).filter(pl.col("split") == "train")["patient_id"]
            train_events = events.filter(pl.col("patient_id").is_in(train_ids.implode()))
            sample = audit_sample(rows.filter(pl.col("split") == audit_split), audit_n)
            store = TokenStore.open(store_dir(tokenizer, pop))
            agree = agreement(sample, list(task.outcomes), store, tok, cfg.roles)
            summary["audit"] = {
                "tokenizer": tokenizer,
                "population": pop,
                "split": audit_split,
                "outcomes": {
                    o.name: {
                        "tokens": matching_tokens(o.event, tok),
                        "coverage_train": coverage(train_events, o.event, tok),
                        "thresholds": threshold_bins(o.event, tok),
                        "agreement": agree[o.name],
                    }
                    for o in task.outcomes
                },
            }
    return summary


COUNT_COLS = [
    "split",
    "outcome",
    "index times",
    "patients",
    "positives",
    "positive patients",
    "rate",
    "deaths excluded",
]
AUDIT_COLS = [
    "outcome",
    "tokens",
    "train events",
    "with own token",
    "sample",
    "raw +",
    "decoded +",
    "agreement",
    "decoded given raw",
    "raw given decoded",
]


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _header(cols: list[str]) -> list[str]:
    return [_row(cols), "|" + "---|" * 2 + "---:|" * (len(cols) - 2)]


def render(summary: dict[str, Any]) -> str:
    task = summary["task"]
    lines = [f"# Task `{task['name']}`", "", task.get("description", ""), ""]
    lines += ["## Definition", "", "```json", json.dumps(task, indent=1), "```", ""]
    lines += ["## Counts", ""]
    for pop, p in summary["populations"].items():
        lines += [
            f"**{pop}**: index set `{p['index_key']}` has {p['index_set_rows']:,} rows; "
            f"the cohort keeps {p['cohort_rows']:,}.",
            "",
            *_header(COUNT_COLS),
        ]
        for c in p["counts"]:
            rate = "–" if c["rate"] is None else f"{c['rate']:.3f}"
            cells = [
                c["split"],
                c["outcome"],
                f"{c['index_times']:,}",
                f"{c['patients']:,}",
                f"{c['positives']:,}",
                f"{c['positive_patients']:,}",
                rate,
                f"{c['deaths_excluded']:,}",
            ]
            lines.append(_row(cells))
        lines.append("")
    a = summary.get("audit")
    if a:
        lines += [
            "## Simulability",
            "",
            f"Tokenizer `{a['tokenizer']}`; agreement on {a['population']}/{a['split']}: raw-event "
            "labels vs labels from the same future's tokens decoded back to events.",
            "",
            *_header(AUDIT_COLS),
        ]

        def f(x: float | None) -> str:
            return "–" if x is None else f"{x:.3f}"

        for name, o in a["outcomes"].items():
            c, g = o["coverage_train"], o["agreement"]
            cells = [
                name,
                str(len(o["tokens"])),
                f"{c['events']:,}",
                f(c["with_token"]),
                f"{g['index_times']:,}",
                f"{g['raw_positive']:,}",
                f"{g['decoded_positive']:,}",
                f(g["agreement"]),
                f(g["decoded_given_raw"]),
                f(g["raw_given_decoded"]),
            ]
            lines.append(_row(cells))
        lines.append("")
        for name, o in a["outcomes"].items():
            for t in o["thresholds"]:
                if not t.get("binned", True):
                    lines.append(f"- `{name}`: code {t['code']} has no value bins.")
                    continue
                where = "on a cut point" if t["on_cut"] else f"inside bin Q{t['bin']}"
                lines.append(
                    f"- `{name}`: {t['side']} threshold {t['threshold']} for {t['code']} falls "
                    f"{where}; {t['bin_share_on_outcome_side']:.0%} of that bin's train "
                    "distribution is on the outcome side."
                )
            if not o["tokens"]:
                lines.append(
                    f"- `{name}`: **no token can decode to a matching event; the "
                    "simulation can't estimate it.**"
                )
        lines.append("")
    return "\n".join(lines)


def write_report(summary: dict[str, Any]) -> Path:
    out = resolve(REPORTS) / summary["task"]["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "build.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (out / "build.md").write_text(render(summary))
    return out / "build.md"
