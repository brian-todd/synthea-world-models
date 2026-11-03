"""The ``swm`` command line."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from synthea_world_models.config import load_synthea_config

if TYPE_CHECKING:
    import torch

app = typer.Typer(no_args_is_help=True, help="Synthea World Models.")
synthea_app = typer.Typer(no_args_is_help=True, help="Synthea data generation.")
app.add_typer(synthea_app, name="synthea")
data_app = typer.Typer(no_args_is_help=True, help="Data pipeline.")
app.add_typer(data_app, name="data")
tok_app = typer.Typer(no_args_is_help=True, help="Tokenizer.")
app.add_typer(tok_app, name="tokenizer")
wm_app = typer.Typer(no_args_is_help=True, help="World model: train, simulate, score.")
app.add_typer(wm_app, name="wm")
codes_app = typer.Typer(no_args_is_help=True, help="Code lookup for task specs.")
app.add_typer(codes_app, name="codes")
task_app = typer.Typer(no_args_is_help=True, help="Prediction tasks (configs/tasks).")
app.add_typer(task_app, name="task")

ConfigOpt = Annotated[str, typer.Option(help="Config file, relative to configs/.")]
TaskArg = Annotated[str, typer.Argument(help="Task name (configs/tasks/<name>.toml) or path.")]
RunOpt = Annotated[Path, typer.Option("--run", help="Training run directory.")]


def _device() -> torch.device:
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@synthea_app.command("fetch")
def synthea_fetch(
    config: ConfigOpt = "synthea.toml",
    force: Annotated[bool, typer.Option(help="Re-download even if a verified jar exists.")] = False,
) -> None:
    """Download the pinned Synthea jar and verify its SHA-256."""
    from synthea_world_models.synthea.fetch import fetch_jar

    cfg = load_synthea_config(config)
    path = fetch_jar(cfg.jar, force=force)
    typer.echo(f"OK {cfg.jar.version} {cfg.jar.sha256} {path}")


@synthea_app.command("generate")
def synthea_generate(
    population: Annotated[str, typer.Argument(help="Population name from the config.")],
    config: ConfigOpt = "synthea.toml",
    out: Annotated[
        str | None, typer.Option(help="Output directory (default data/raw/<population>).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Delete existing output first.")] = False,
) -> None:
    """Run Synthea for one population and write manifest.json."""
    from synthea_world_models.synthea.generate import generate

    cfg = load_synthea_config(config)
    out_dir = generate(cfg, population, Path(out) if out else None, force=force)
    typer.echo(f"OK {population} -> {out_dir}")


@synthea_app.command("compare")
def synthea_compare(
    a: Annotated[str, typer.Argument(help="First output directory.")],
    b: Annotated[str, typer.Argument(help="Second output directory.")],
) -> None:
    """Check that two generations have the same CSV content (order-independent)."""
    from synthea_world_models.synthea.generate import compare_manifests

    ma = json.loads((Path(a) / "manifest.json").read_text())
    mb = json.loads((Path(b) / "manifest.json").read_text())
    diffs = compare_manifests(ma, mb)
    for d in diffs:
        typer.echo(d)
    if diffs:
        raise typer.Exit(1)
    typer.echo(f"identical CSV content ({len(ma['files'])} files)")


@data_app.command("ingest")
def data_ingest(
    population: Annotated[str, typer.Argument(help="Population name (data/raw/<population>).")],
    config: ConfigOpt = "synthea.toml",
) -> None:
    """Load a population's CSVs into typed Parquet under data/interim/<population>."""
    from synthea_world_models.config import resolve
    from synthea_world_models.synthea.generate import population_dir
    from synthea_world_models.synthea.ingest import ingest_population

    cfg = load_synthea_config(config)
    out = resolve(Path("data/interim")) / population
    summary = ingest_population(population_dir(cfg, population), out, cfg.tables)
    for table, info in summary["tables"].items():
        typer.echo(f"{table:15s} {info['rows']:>12,d} rows  {info['bytes'] / 1e6:8.1f} MB")


@data_app.command("build")
def data_build(
    population: Annotated[str, typer.Argument(help="Population name.")],
    data_config: Annotated[str, typer.Option(help="Data config.")] = "data.toml",
) -> None:
    """Build data/processed/<population>: the event table and patients with splits."""
    from synthea_world_models import datasets
    from synthea_world_models.config import load_data_config

    out = datasets.build_events(population, load_data_config(data_config))
    typer.echo(f"events + patients -> {out}")


@tok_app.command("fit")
def tokenizer_fit(
    population: Annotated[
        str | None, typer.Argument(help="Population to fit on (default from config).")
    ] = None,
    tokenizer_config: Annotated[str, typer.Option(help="Tokenizer config.")] = "tokenizer.toml",
) -> None:
    """Fit the tokenizer on a population's training split."""
    import polars as pl

    from synthea_world_models import datasets
    from synthea_world_models.config import load_tokenizer_config
    from synthea_world_models.runs import RunContext
    from synthea_world_models.tokenizer.store import tokenizer_path
    from synthea_world_models.tokenizer.vocab import fit

    cfg = load_tokenizer_config(tokenizer_config)
    pop = population or cfg.fit_population
    patients = datasets.load_patients(pop).filter(pl.col("split") == "train")
    train_ids = set(patients["patient_id"].to_list())
    events = pl.scan_parquet(datasets.processed_dir(pop) / "events.parquet").filter(
        pl.col("patient_id").is_in(list(train_ids))
    )
    with RunContext(f"tokenizer-fit-{pop}", cfg, seed=0) as run:
        tok = fit(events, patients["sex"].to_list(), train_ids, cfg, meta={"population": pop})
        path = tokenizer_path(pop)
        tok.save(path)
        tok.save(run.path("tokenizer.json"))
        run.log(vocab=len(tok.vocab), numeric_codes=len(tok.cuts), path=str(path))
    typer.echo(f"vocab {len(tok.vocab)} tokens, {len(tok.cuts)} numeric codes -> {path}")


@tok_app.command("encode")
def tokenizer_encode(
    population: Annotated[str, typer.Argument(help="Population to encode.")],
    tokenizer: Annotated[str, typer.Option(help="Tokenizer name (fit population).")] = "main",
) -> None:
    """Encode a population's full timelines into data/tokens/<tokenizer>/<population>."""
    from synthea_world_models import datasets
    from synthea_world_models.tokenizer.store import build_store, store_dir, tokenizer_path
    from synthea_world_models.tokenizer.vocab import Tokenizer

    tok = Tokenizer.load(tokenizer_path(tokenizer))
    summary = build_store(
        datasets.processed_dir(population) / "events.parquet",
        datasets.load_patients(population),
        tok,
        store_dir(tokenizer, population),
    )
    typer.echo(f"{population}: {summary}")


@wm_app.command("train")
def wm_train(
    config: Annotated[str, typer.Option(help="Model config.")] = "model/small.toml",
) -> None:
    """Train the world model; the best checkpoint is saved in the run directory."""
    from synthea_world_models.config import load_world_model_config
    from synthea_world_models.runs import RunContext
    from synthea_world_models.wm.train import train

    cfg = load_world_model_config(config)
    with RunContext(f"wm-train-{cfg.name}", cfg, seed=cfg.seed) as run:
        typer.echo(f"run {run.dir}")
        summary = train(cfg, run, _device())
        run.path("summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    typer.echo(json.dumps(summary, indent=2))


@wm_app.command("simulate")
def wm_simulate(
    run_dir: RunOpt,
    task: Annotated[str, typer.Option(help="Simulate this task's index set to its follow-up.")],
    population: Annotated[str, typer.Option(help="Population.")] = "main",
    split: Annotated[str, typer.Option(help="Split (train/val/test, or all).")] = "test",
    limit: Annotated[int | None, typer.Option(help="Random subset of index times.")] = None,
    samples: Annotated[int | None, typer.Option(help="K, overriding the config.")] = None,
    max_new_tokens: Annotated[
        int | None, typer.Option(help="Token cap, overriding the config.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Simulate even if a matching run exists.")] = False,
) -> None:
    """Simulate K futures per index time and store them for ``swm wm score``.

    A finished run with the same settings is reused.
    """
    from synthea_world_models.runs import RunContext
    from synthea_world_models.tasks.spec import load_task
    from synthea_world_models.wm import registry
    from synthea_world_models.wm.run import index_frame, run_simulation
    from synthea_world_models.wm.train import load_checkpoint

    device = _device()
    model, cfg, tok = load_checkpoint(run_dir, device)
    over = {"n_samples": samples, "max_new_tokens": max_new_tokens}
    over = {k: v for k, v in over.items() if v is not None}
    cfg = cfg.model_copy(update={"simulate": cfg.simulate.model_copy(update=over)})
    spec = load_task(task)
    days = spec.index.follow_up_days
    index_key = spec.index.key(population)
    wanted = registry.settings(run_dir, index_key, population, split, days, cfg.simulate, limit)
    found = registry.find_simulation(wanted)
    if found is not None and not force:
        typer.echo(f"reusing {found} (same settings; --force to simulate again)")
        return
    idx = index_frame(population, index_key, split)
    if limit is not None:
        idx = idx.sample(min(limit, idx.height), seed=cfg.simulate.seed).sort("key")
    conf = {
        "source_run": str(run_dir),
        "model": cfg.model_dump(),
        "population": population,
        "split": split,
        "task": task,
        "settings": wanted,
    }
    name = f"wm-simulate-{index_key[:8]}-{population}-{split}-{days}d"
    if over:
        name += f"-k{cfg.simulate.n_samples}"
    with RunContext(name, conf, seed=cfg.simulate.seed) as run:
        summary = run_simulation(model, tok, cfg, population, idx, days, run, device)
    typer.echo(json.dumps(summary, indent=2, default=str))
    typer.echo(f"run {run.dir}")


@wm_app.command("score")
def wm_score(
    sim_runs: Annotated[list[Path], typer.Argument(help="Simulation run directories.")],
    task: Annotated[str, typer.Option(help="Task whose outcomes to score.")],
    data_config: Annotated[str, typer.Option(help="Data config.")] = "data.toml",
) -> None:
    """Score stored futures against a task's outcomes (CPU); writes r, n and p per outcome."""
    from synthea_world_models.config import load_data_config
    from synthea_world_models.runs import RunContext
    from synthea_world_models.tasks.spec import load_task
    from synthea_world_models.wm.score import score_task

    spec = load_task(task)
    roles = load_data_config(data_config).roles
    conf = {"task": spec.model_dump(mode="json"), "sim_runs": [str(r) for r in sim_runs]}
    with RunContext(f"wm-score-{spec.name}", conf, seed=0) as run:
        for st in score_task(spec, sim_runs, roles, run):
            typer.echo(f"{st['sim_run']}: {st}")
    typer.echo(f"run {run.dir}")


@codes_app.command("search")
def codes_search(
    query: Annotated[str, typer.Argument(help="Words to find in the code or description.")],
    table: Annotated[str | None, typer.Option(help="Only this table.")] = None,
    population: Annotated[str, typer.Option(help="Population for counts.")] = "main",
    tokenizer: Annotated[str, typer.Option(help="Tokenizer name.")] = "main",
    limit: Annotated[int, typer.Option(help="Rows to show (0 = all).")] = 30,
    rebuild: Annotated[bool, typer.Option(help="Rebuild the cached catalog.")] = False,
) -> None:
    """Find event codes: description, train counts, and whether the code has its own token."""
    import polars as pl

    from synthea_world_models.tasks.codes import load_catalog, search

    res = search(load_catalog(population, tokenizer, rebuild), query, table, limit or None)
    with pl.Config(
        tbl_rows=-1, fmt_str_lengths=60, tbl_width_chars=200, tbl_hide_dataframe_shape=True
    ):
        typer.echo(res.drop("tokens"))


@task_app.command("build")
def task_build(
    name: TaskArg,
    data_config: Annotated[str, typer.Option(help="Data config.")] = "data.toml",
    tokenizer: Annotated[str, typer.Option(help="Tokenizer for the simulability audit.")] = "main",
    audit_split: Annotated[str, typer.Option(help="Split for the agreement check.")] = "val",
    audit_n: Annotated[int, typer.Option(help="Index times in the agreement check.")] = 2000,
    rebuild_index: Annotated[bool, typer.Option(help="Rebuild cached index sets.")] = False,
) -> None:
    """Build a task: index sets, cohort, labels, counts per split and the simulability audit."""
    from synthea_world_models.config import load_data_config
    from synthea_world_models.runs import RunContext
    from synthea_world_models.tasks.build import build_task, write_report
    from synthea_world_models.tasks.spec import load_task

    task = load_task(name)
    with RunContext(f"task-build-{task.name}", task, seed=task.index.seed) as run:
        summary = build_task(
            task, load_data_config(data_config), tokenizer, audit_split, audit_n, rebuild_index
        )
        run.path("build.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        path = write_report(summary)
    typer.echo(path.read_text())
    typer.echo(f"wrote {path}; run {run.dir}")


@task_app.command("baselines")
def task_baselines(
    name: TaskArg,
    baselines_config: Annotated[str, typer.Option(help="Baselines config.")] = "baselines.toml",
    tokenizer: Annotated[str, typer.Option(help="Tokenizer whose vocabulary the bag uses.")] = (
        "main"
    ),
) -> None:
    """Fit prevalence, age-only and LightGBM per outcome; write predictions for every set."""
    from synthea_world_models.baselines.task import run_task_baselines
    from synthea_world_models.config import load_baselines_config
    from synthea_world_models.runs import RunContext
    from synthea_world_models.tasks.spec import load_task

    task, cfg = load_task(name), load_baselines_config(baselines_config)
    conf = {"task": task.model_dump(), "baselines": cfg.model_dump(), "tokenizer": tokenizer}
    with RunContext(f"task-baselines-{task.name}", conf, seed=cfg.seed) as run:
        results = run_task_baselines(task, cfg, tokenizer, run)
        run.path("results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    for o, r in results["outcomes"].items():
        typer.echo(f"{o}: prevalence {r['prevalence']:.4f}, best iteration {r['best_iteration']}")
    typer.echo(f"run {run.dir}")


@task_app.command("probe")
def task_probe(
    name: TaskArg,
    run_dir: RunOpt,
    rebuild_embeddings: Annotated[bool, typer.Option(help="Recompute cached embeddings.")] = False,
) -> None:
    """Fit the world-model probe per outcome on cached index-time embeddings."""
    import numpy as np
    import polars as pl

    from synthea_world_models.runs import RunContext
    from synthea_world_models.tasks.spec import load_task
    from synthea_world_models.tokenizer.store import TokenStore, store_dir
    from synthea_world_models.wm.probe import embed, run_task_probe
    from synthea_world_models.wm.train import load_checkpoint

    task = load_task(name)
    device = _device()
    model, cfg, tok = load_checkpoint(run_dir, device)

    def embedder(idx: pl.DataFrame, population: str) -> np.ndarray:
        store = TokenStore.open(store_dir(cfg.tokenizer, population))
        return embed(model, tok, idx, store, cfg.probe.batch_tokens, device)

    conf = {"task": task.model_dump(), "source_run": run_dir.name, "model": cfg.model_dump()}
    with RunContext(f"task-probe-{task.name}", conf, seed=cfg.seed) as run:
        results = run_task_probe(task, cfg, run_dir.name, embedder, run, rebuild_embeddings)
        run.path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    for o, r in results.items():
        aurocs = " ".join(f"{k[:-6]} {v:.3f}" for k, v in r.items() if k.endswith("_auroc"))
        typer.echo(f"{o}: C={r['C']} refit={r['refit_on_val']} {aurocs}")
    typer.echo(f"run {run.dir}")


@task_app.command("report")
def task_report(
    name: TaskArg,
    baselines: Annotated[str | None, typer.Option(help="Baselines run.")] = None,
    probe: Annotated[str | None, typer.Option(help="Task probe run.")] = None,
    score: Annotated[str | None, typer.Option(help="Score run (val and evaluation sets).")] = None,
    latest: Annotated[
        bool, typer.Option(help="Fill roles not pinned with the newest finished run.")
    ] = False,
    eval_config: Annotated[str, typer.Option(help="Eval config.")] = "eval.toml",
) -> None:
    """Evaluate every model on a task; write reports/tasks/<name>/report.{md,json} and runs.json.

    Runs come from the options, then from the task's existing runs.json, then (with --latest)
    from the newest finished run of each role.
    """
    from synthea_world_models.config import load_eval_config, resolve
    from synthea_world_models.report.task import evaluate, resolve_runs
    from synthea_world_models.report.task_render import render
    from synthea_world_models.tasks.build import REPORTS
    from synthea_world_models.tasks.spec import load_task

    task = load_task(name)
    out = resolve(REPORTS) / task.name
    pins_path = out / "runs.json"
    pins = json.loads(pins_path.read_text()) if pins_path.exists() else {}
    given = {"baselines": baselines, "probe": probe, "score": score}
    runs = resolve_runs(task.name, pins | {k: v for k, v in given.items() if v}, latest)
    for k, v in runs.items():
        typer.echo(f"{k}: {v.name}")
    res = evaluate(task, runs, load_eval_config(eval_config))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    (out / "report.md").write_text(render(res, out))
    pins_path.write_text(json.dumps({k: v.name for k, v in runs.items()}, indent=2) + "\n")
    typer.echo(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    app()
