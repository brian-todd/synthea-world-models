"""Generic baseline features, analysis sets and the embedding cache."""

from datetime import timedelta

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from synthea_world_models.baselines import generic
from synthea_world_models.baselines.generic import Vocab, generic_features, safe
from synthea_world_models.baselines.models import LightGBMModel
from synthea_world_models.config import load_baselines_config
from synthea_world_models.tasks import build
from synthea_world_models.tasks.sets import analysis_sets
from synthea_world_models.tasks.spec import EventMatcher, IndexSpec, OutcomeSpec, TaskSpec
from synthea_world_models.wm import probe
from tests.test_tasks import DAY, T, ev, frame

SBP = "8480-6"
HIGH = OutcomeSpec(
    name="sbp_high",
    horizon_days=365,
    event=EventMatcher(table="observations", codes=(SBP,), value_min=140),
)
DEATH = OutcomeSpec(
    name="dead", horizon_days=365, event=EventMatcher(table="death"), death="include"
)


def _features(tmp_path) -> generic.Features:
    rows = [
        ev("p", T - 400 * DAY, "observations", SBP, 120.0),
        ev("p", T - 10 * DAY, "observations", SBP, 150.0),
        ev("p", T + 5 * DAY, "observations", SBP, 160.0),  # after t: ignored
        ev("p", T - 200 * DAY, "conditions", "C1", kind="start"),
        ev("p", T - 20 * DAY, "conditions", "C1", kind="start"),
        ev("p", T - 5 * DAY, "conditions", "C1", kind="stop"),  # stops aren't counted
        ev("p", T, "procedures", "P1"),  # at t: counted
        ev("p", T, "procedures", "ZZ"),  # not in the vocabulary
        ev("p", T - 100 * DAY, "encounters", "E", kind="start", category="emergency"),
        ev("p", T - 10 * DAY, "encounters", "E", kind="start", category="wellness"),
    ]
    path = tmp_path / "events.parquet"
    frame(rows).write_parquet(path)
    vocab = Vocab(
        pl.DataFrame(
            {
                "table": ["conditions", "encounters", "observations", "procedures"],
                "code": ["C1", "E", SBP, "P1"],
                "col": [0, 1, 2, 3],
            }
        ),
        labs=[SBP],
        classes=["emergency", "wellness"],
    )
    idx = pl.DataFrame(
        {
            "patient_id": ["p", "q"],
            "index_time": [T, T],
            "age": [50.0, 60.0],
            "sex": ["M", "F"],
            "index_class": ["wellness", "inpatient"],
        }
    )
    return generic_features(path, idx, vocab, [HIGH, DEATH])


def test_generic_features(tmp_path) -> None:
    f = _features(tmp_path)
    x = f.x.toarray()

    def col(name: str) -> np.ndarray:
        return x[:, f.names.index(safe(name))]

    assert col("age").tolist() == [50.0, 60.0]
    assert col("male").tolist() == [1.0, 0.0]
    assert col("index_class").tolist() == [1.0, 2.0]  # wellness; unknown class -> len(classes)
    for name, want in [
        ("n_30d|conditions=C1", 1),
        ("n_1y|conditions=C1", 2),
        ("n_all|conditions=C1", 2),
        ("n_30d|procedures=P1", 1),
        ("n_all|observations=8480-6", 2),
        ("n_1y|observations=8480-6", 1),
        ("n_1y|encounters=E", 2),
        ("n_30d|encounters=E", 1),
    ]:
        assert col(name)[0] == want, name
    assert col(f"lab_value|{SBP}")[0] == 150.0
    assert col(f"lab_days|{SBP}")[0] == pytest.approx(10.0)
    assert col("enc_days|emergency")[0] == pytest.approx(100.0)
    assert col("task_days|sbp_high")[0] == pytest.approx(10.0)
    assert col("task_n_all|sbp_high")[0] == 1
    # q has no history: missing recency is NaN, counts are zero
    assert np.isnan(col(f"lab_value|{SBP}")[1])
    assert np.isnan(col("task_days|sbp_high")[1])
    assert np.isnan(col("enc_days|wellness")[1])
    assert col("task_n_all|sbp_high")[1] == 0
    assert col("n_all|conditions=C1")[1] == 0
    assert not any("dead" in n for n in f.names)  # no task features for death outcomes
    assert len(f.names) == x.shape[1] == len(set(f.names))


def _frames() -> tuple[TaskSpec, dict[str, pl.DataFrame]]:
    task = TaskSpec(
        name="t",
        index=IndexSpec(follow_up_days=365, seed=0),
        outcomes=(HIGH, DEATH),
    )
    main = pl.DataFrame(
        {
            "split": ["train", "train", "val", "test", "test"],
            "death_365d": [False, True, False, False, True],
        }
    )
    ood = pl.DataFrame({"split": ["test", "train"], "death_365d": [True, False]})
    return task, {"main": main, "ood": ood}


def test_analysis_sets_follow_death_policy() -> None:
    task, frames = _frames()
    ex = {k: (p, m.tolist()) for k, (p, m) in analysis_sets(task, HIGH, frames).items()}
    assert ex == {
        "train": ("main", [True, False, False, False, False]),
        "val": ("main", [False, False, True, False, False]),
        "test": ("main", [False, False, False, True, False]),
        "ood": ("ood", [False, True]),  # every split of a non-train population
        "test_sensitivity": ("main", [False, False, False, True, True]),
        "ood_sensitivity": ("ood", [True, True]),
    }
    inc = analysis_sets(task, DEATH, frames)
    assert set(inc) == {"train", "val", "test", "ood"}
    assert inc["train"][1].tolist() == [True, True, False, False, False]


def test_lightgbm_fits_sparse() -> None:
    rng = np.random.default_rng(0)
    n = 600
    dense = rng.normal(size=(n, 3))
    y = (dense[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    cls = rng.integers(0, 3, size=n).astype(float)
    x = sp.csr_matrix(np.column_stack([cls, dense, np.zeros((n, 50))]))
    names = ["index_class", "a", "b", "c", *[f"z{i}" for i in range(50)]]
    cfg = load_baselines_config()
    small = cfg.lightgbm.model_copy(update={"min_data_in_leaf": 5, "max_rounds": 50})
    w = np.ones(n)
    m = LightGBMModel(small, 0).fit(
        x[:400], y[:400], w[:400], x[400:], y[400:], w[400:], names, ["index_class"]
    )
    p = m.predict(x[400:])
    assert p.shape == (200,)
    assert np.corrcoef(p, dense[400:, 0])[0, 1] > 0.5


def test_embedding_cache_and_row_mapping(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "processed_dir", lambda pop: tmp_path / pop)
    monkeypatch.setattr(probe, "processed_dir", lambda pop: tmp_path / pop)
    task = TaskSpec(name="t", index=IndexSpec(follow_up_days=365, seed=0), outcomes=(HIGH,))
    key = task.index.key("main")
    times = [T + i * DAY for i in range(4)]
    idx = pl.DataFrame({"patient_id": ["a", "b", "c", "d"], "index_time": times, "split": "test"})
    path = build.index_set_path("main", key)
    path.parent.mkdir(parents=True)
    idx.write_parquet(path)
    calls = []

    def embedder(df: pl.DataFrame, population: str) -> np.ndarray:
        calls.append(population)
        return np.arange(df.height, dtype=np.float32).reshape(-1, 1) * np.ones((1, 2))

    rows = pl.DataFrame({"patient_id": ["d", "b"], "index_time": [times[3], times[1]]})
    for _ in range(2):
        got = probe.task_embeddings(task, {"main": rows}, "train-run", embedder)
        assert got["main"][:, 0].tolist() == [3.0, 1.0]
    assert calls == ["main"]  # the second call read the cache
    assert probe.embeddings_path("main", "train-run", key).exists()
    missing = pl.DataFrame({"patient_id": ["x"], "index_time": [T + timedelta(days=9)]})
    with pytest.raises(ValueError, match="missing"):
        probe.task_embeddings(task, {"main": missing}, "train-run", embedder)
