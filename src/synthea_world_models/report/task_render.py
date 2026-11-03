"""Render ``reports/tasks/<name>/report.md`` and its figures from ``report.task.evaluate``."""

from pathlib import Path
from typing import Any

from synthea_world_models.eval.plots import reliability_figure

TITLES = {
    "prevalence": "prevalence",
    "age_only": "age-only LR",
    "lightgbm": "LightGBM",
    "probe": "WM probe",
    "simulation": "WM simulation",
    "simulation_cal": "WM simulation (recalibrated)",
}
METRICS = ("auroc", "auprc", "brier", "ece")
HEADLINE = ("lightgbm", "probe", "simulation_cal")
# Reliability plots show four series; six in one panel fail the palette validator's
# all-pairs checks. Blue, yellow, red, green passes them (CVD worst pair 7.2, so markers and
# the legend carry identity too). Prevalence and age-only stay in the tables.
RELIABILITY = ("lightgbm", "probe", "simulation", "simulation_cal")
RELIABILITY_COLORS = ("#2a78d6", "#eda100", "#e34948", "#008300")
RARE = 0.10  # below this base rate, AUPRC leads


def _ci(r: dict[str, Any], digits: int = 3) -> str:
    return f"{r['value']:.{digits}f} ({r['lo']:.{digits}f} to {r['hi']:.{digits}f})"


def _name(m: str) -> str:
    if " - " in m:
        a, b = m.split(" - ")
        return f"{TITLES[a]} \N{MINUS SIGN} {TITLES[b]}"
    return TITLES[m]


def _by(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["model"], r["metric"]): r for r in rows}


def _set_title(s: str) -> str:
    base = s.removesuffix("_sensitivity")
    name = "main test" if base == "test" else base
    return f"{name}, deaths kept (sensitivity)" if s != base else f"{name} (primary)"


def _verdict(rows: list[dict[str, Any]], a: str, b: str, metric: str = "auroc") -> str:
    r = _by(rows).get((f"{a} - {b}", metric))
    if r is None:
        return ""
    label = metric.upper()
    d = f"{r['value']:+.3f} (95% CI {r['lo']:+.3f} to {r['hi']:+.3f})"
    if r["lo"] > 0:
        return f"{TITLES[a]} beats {TITLES[b]} on {label} by {d}."
    if r["hi"] < 0:
        return f"{TITLES[b]} beats {TITLES[a]} on {label}: difference {d}."
    return f"{TITLES[a]} and {TITLES[b]} are not distinguishable on {label}: {d}."


def _summary(res: dict[str, Any]) -> list[str]:
    models = [m for m in HEADLINE if m in res["models"]]
    md = [
        "| outcome | set | index times | positives (patients) | rate | metric | "
        + " | ".join(TITLES[m] for m in models)
        + " |",
        "|---|---|---:|---:|---:|---|" + "---|" * len(models),
    ]
    for o, d in res["discrimination"].items():
        for s, size in d["sizes"].items():
            if s.endswith("_sensitivity"):
                continue
            metric = "auprc" if size["rate"] < RARE else "auroc"
            by = _by(d["evals"][s])
            cells = [_ci(by[(m, metric)]) for m in models]
            md.append(
                f"| {o} | {s} | {size['index_times']:,} | {size['positives']:,} "
                f"({size['positive_patients']:,}) | {size['rate']:.3f} | {metric.upper()} | "
                + " | ".join(cells)
                + " |"
            )
    md += [
        "",
        f"Primary sets, 95% patient-bootstrap intervals. AUPRC leads where the base rate is "
        f"below {RARE:.0%} (its floor is the base rate); every metric is in the sections below.",
        "",
    ]
    return md


def _metric_table(rows: list[dict[str, Any]], models: list[str]) -> list[str]:
    by = _by(rows)
    out = ["| model | AUROC | AUPRC | Brier | ECE |", "|---|---|---|---|---|"]
    for m in models:
        out.append(f"| {_name(m)} | " + " | ".join(_ci(by[(m, k)]) for k in METRICS) + " |")
    return [*out, ""]


def _subgroups(rows: list[dict[str, Any]], models: list[str]) -> list[str]:
    ms = [m for m in models if m != "prevalence"]
    out = []
    for group in dict.fromkeys(r["subgroup"] for r in rows):
        out += [
            f"**{group}**",
            "",
            "| value | index times | patients | base rate | "
            + " | ".join(f"{TITLES[m]} AUROC" for m in ms)
            + " |",
            "|---|---:|---:|---:|" + "---|" * len(ms),
        ]
        for r in rows:
            if r["subgroup"] != group:
                continue
            cells = [
                r["value"],
                f"{r['index_times']:,}",
                f"{r['patients']:,}",
                f"{100 * r['base_rate']:.1f}%",
            ]
            for m in ms:
                k = f"{m}_auroc"
                cells.append(
                    f"{r[k]:.2f} ({r[k + '_ci'][0]:.2f} to {r[k + '_ci'][1]:.2f})"
                    if k in r
                    else "–"
                )
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    return out


def render(res: dict[str, Any], out_dir: Path) -> str:
    """The report's markdown; writes the reliability figures to ``out_dir / "figures"``."""
    task = res["task"]
    models = res["models"]
    figures = out_dir / "figures"
    md = [f"# Task `{task['name']}`", "", task.get("description", ""), ""]
    md += ["## Summary", "", *_summary(res)]
    for o, d in res["discrimination"].items():
        md += [f"## {o}", ""]
        spec = next(x for x in task["outcomes"] if x["name"] == o)
        md += [
            f"Horizon {spec['horizon_days']} d, death policy `{spec['death']}`. "
            f"Mean prediction vs observed rate: "
            + "; ".join(
                f"{s}: observed {d['sizes'][s]['rate']:.3f}, "
                + ", ".join(f"{TITLES[m]} {v:.3f}" for m, v in mp.items() if m in HEADLINE)
                for s, mp in d["mean_p"].items()
            ),
            "",
        ]
        for s, rows in d["evals"].items():
            md += [f"### {_set_title(s)}", "", *_metric_table(rows, models)]
            md += [
                f"- {v}"
                for a, b in res["pairs"]
                for v in [_verdict(rows, a, b), _verdict(rows, a, b, "auprc")]
                if v
            ]
            md.append("")
        series = [m for m in RELIABILITY if m in models]
        path = reliability_figure(
            d["reliability"],
            series,
            f"{o}: reliability",
            figures / f"reliability_{o}.png",
            RELIABILITY_COLORS,
        )
        md += [f"![reliability, {o}](figures/{path.name})", ""]
        md += ["### Subgroups (main test, primary set)", ""]
        md += _subgroups(res["subgroups"][o], models)
    md += [
        "## Probe",
        "",
        "| outcome | C | refit on val | train AUROC | val AUROC |",
        "|---|---:|---|---:|---:|",
    ]
    for o, r in res["probe"].items():
        md.append(
            f"| {o} | {r['C']} | {r['refit_on_val']} | {r['train_auroc']:.3f} | "
            f"{r['val_auroc']:.3f} |"
        )
    md += [
        "",
        "## Recalibration (Platt on val)",
        "",
        "| outcome | set | a | b |",
        "|---|---|---:|---:|",
    ]
    for r in res["recalibration"]:
        s = "sensitivity" if r["sensitivity"] else "primary"
        md.append(f"| {r['outcome']} | {s} | {r['a']:.3f} | {r['b']:.3f} |")
    md += [
        "",
        "## Simulation runs",
        "",
        "| run | set | index times | futures | GPU min | scoring ms / index time |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in res["costs"]["simulations"]:
        gpu = "–" if c["gpu_minutes"] is None else f"{c['gpu_minutes']:.1f}"
        ms = f"{c['score_ms_per_index_time']:.1f}"
        md.append(
            f"| {c['sim_run']} | {c['set']} | {c['index_times'] or '–'} | "
            f"{c['futures'] or '–'} | {gpu} | {ms} |"
        )
    md += ["", "## Runs", "", "| role | run | commit |", "|---|---|---|"]
    for k, v in res["runs"].items():
        md.append(f"| {k} | `{v}` | {(res['git'].get(k) or '–')[:10]} |")
    md.append("")
    return "\n".join(md)
