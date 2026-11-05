"""Scoring stored futures."""

import json
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import polars as pl
import pytest

from synthea_world_models.config import DataConfig, SimulateConfig, load_data_config
from synthea_world_models.tasks.spec import EventMatcher, IndexSpec, OutcomeSpec, TaskSpec
from synthea_world_models.tokenizer.store import TokenStore
from synthea_world_models.tokenizer.vocab import Tokenizer
from synthea_world_models.wm import registry
from synthea_world_models.wm.run import index_frame
from synthea_world_models.wm.score import StoredFutures, predictions, probabilities, score
from tests.tok_fixtures import fitted

DAY = 86_400
T = datetime(2020, 1, 1, tzinfo=UTC)
TS = int(T.timestamp())
UNPLANNED = EventMatcher(table="encounters", kind="start", categories=("emergency",))


def _stored() -> tuple[StoredFutures, TokenStore, Tokenizer]:
    tok, _ = fitted()
    er = tok.id("encounters:emergency/E1")
    gap = int(tok.gap_ids[0])
    death = tok.death_id
    # four futures for one index time (offsets in seconds from the index time):
    #   0: ED visit at day 10        1: death at day 5
    #   2: ED visit at day 100       3: DEATH with no gap (offset 0)
    futs = [
        ([gap, er], [10 * DAY, 10 * DAY]),
        ([gap, death], [5 * DAY, 5 * DAY]),
        ([gap, er], [100 * DAY, 100 * DAY]),
        ([death], [0]),
    ]
    tokens = np.concatenate([np.array(t, dtype=np.uint16) for t, _ in futs])
    times = np.concatenate([np.array(s, dtype=np.int32) for _, s in futs])
    offsets = np.concatenate([[0], np.cumsum([len(t) for t, _ in futs])])
    stored = StoredFutures(
        tokens,
        times,
        offsets,
        pl.DataFrame(
            {
                "key": [0] * 4,
                "sample": [0, 1, 2, 3],
                "stop": ["horizon", "death", "horizon", "death"],
            },
            schema={"key": pl.UInt32, "sample": pl.Int64, "stop": pl.String},
        ),
        pl.DataFrame(
            {"key": [0], "patient_id": ["p"], "index_time": [T], "index_s": [TS]},
            schema={
                "key": pl.UInt32,
                "patient_id": pl.String,
                "index_time": pl.Datetime("us", "UTC"),
                "index_s": pl.Int64,
            },
        ),
        seed=0,
        horizon_days=182,
    )
    hist = np.array([tok.id("encounters:wellness/E1")], dtype=np.uint16)
    store = TokenStore(
        hist,
        np.array([TS - DAY], dtype=np.int64),
        pl.DataFrame(
            {
                "patient_id": ["p"],
                "split": ["test"],
                "sex": ["F"],
                "birth_s": [0],
                "start": [0],
                "end": [1],
            }
        ),
    )
    return stored, store, tok


def _outcome(days: int, death: Literal["exclude", "include"] = "exclude") -> OutcomeSpec:
    return OutcomeSpec(name=f"ed_{days}d", horizon_days=days, event=UNPLANNED, death=death)


def test_death_offsets() -> None:
    stored, _, _ = _stored()
    assert stored.death_offsets().tolist() == [-1, 5 * DAY, -1, 0]


@pytest.mark.parametrize(
    ("days", "n_dead", "r_alive", "r_all"),
    [(182, 2, 2, 2), (30, 2, 1, 1), (3, 1, 0, 0)],  # day-5 death is outside a 3-day window
)
def test_score_counts_per_horizon(days: int, n_dead: int, r_alive: int, r_all: int) -> None:
    stored, store, tok = _stored()
    dcfg: DataConfig = load_data_config()
    sc = score(stored, [_outcome(days)], store, tok, dcfg.roles, progress=False)
    assert sc.select("k", "n_dead", "r_alive", "r_all").row(0) == (4, n_dead, r_alive, r_all)


def test_horizon_longer_than_run_is_refused() -> None:
    stored, store, tok = _stored()
    with pytest.raises(ValueError, match="exceeds"):
        score(stored, [_outcome(365)], store, tok, load_data_config().roles, progress=False)


def test_probabilities() -> None:
    raw = pl.DataFrame(
        {
            "key": [0, 1, 2],
            "outcome": ["a", "a", "b"],
            "k": [4, 4, 4],
            "n_dead": [2, 4, 2],
            "r_alive": [1, 0, 1],
            "r_all": [1, 2, 3],
        }
    )
    outs = [
        _outcome(30).model_copy(update={"name": "a"}),
        _outcome(30, "include").model_copy(update={"name": "b"}),
    ]
    p = probabilities(raw, outs)
    assert p["p_sim"].to_list() == [0.5, 0.5, 0.75]  # 1/2; all dead -> 2/4; include -> 3/4
    assert p["n"].to_list() == [2, 4, 4]
    assert p["p_sim_sens"].to_list() == [0.25, 0.5, 0.75]


def test_predictions_sets_follow_death_policy() -> None:
    a = _outcome(30).model_copy(update={"name": "a"})
    b = OutcomeSpec(name="b", horizon_days=30, event=EventMatcher(table="death"), death="include")
    task = TaskSpec(name="t", index=IndexSpec(follow_up_days=30, seed=0), outcomes=(a, b))
    rows = pl.DataFrame(
        {
            "patient_id": ["p", "q"],
            "index_time": [T, T],
            "split": ["test"] * 2,
            "a": [True, False],
            "b": [False, True],
            "death_30d": [False, True],
        }
    )
    sc = pl.DataFrame(
        {
            "patient_id": ["p", "q"] * 2,
            "index_time": [T] * 4,
            "outcome": ["a", "a", "b", "b"],
            "p_sim": [0.5] * 4,
            "p_sim_sens": [0.4] * 4,
            "n": [4] * 4,
            "k": [4] * 4,
            "n_dead": [0] * 4,
        }
    )
    pr = predictions(sc, rows, task, "test")
    got = {(o, s): n for o, s, n in pr.group_by("outcome", "set").len().iter_rows()}
    assert got == {("a", "test"): 1, ("a", "test_sensitivity"): 2, ("b", "test"): 2}


def test_registry_settings_ignore_batch_layout(tmp_path) -> None:
    sim = SimulateConfig(
        n_samples=32, temperature=1.0, max_new_tokens=2048, rows=128, reprefill_slack=1024, seed=0
    )
    a = registry.settings("runs/x", "k", "main", "test", 182, sim, None)
    wide = sim.model_copy(update={"rows": 64})
    b = registry.settings("/abs/x", "k", "main", "test", 182, wide, None)
    assert a == b
    assert registry.find_simulation(a, tmp_path) is None
    for name, state in (("1-sim", "finished"), ("2-sim", "failed")):
        d = tmp_path / name
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"name": "sim", "state": state}))
        (d / "config.json").write_text(json.dumps({"config": {"settings": a}}))
    assert registry.find_simulation(a, tmp_path) == tmp_path / "1-sim"
    assert registry.find_simulation(a | {"limit": 10}, tmp_path) is None


def test_death_with_no_gap_counts_as_a_death() -> None:
    stored, store, tok = _stored()
    death = OutcomeSpec(
        name="death", horizon_days=3, event=EventMatcher(table="death"), death="include"
    )
    dcfg: DataConfig = load_data_config()
    sc = score(stored, [death], store, tok, dcfg.roles, progress=False)
    assert sc.select("n_dead", "r_all").row(0) == (1, 1)


def test_empty_split_is_refused_by_name(tmp_path, monkeypatch) -> None:
    path = tmp_path / "index.parquet"
    pl.DataFrame({"patient_id": ["p"], "index_time": [T], "split": ["ood"]}).write_parquet(path)
    monkeypatch.setattr("synthea_world_models.wm.run.index_set_path", lambda *_: path)
    assert index_frame("ood", "key", "all").height == 1
    with pytest.raises(ValueError, match=r"split 'test', only \['ood'\]"):
        index_frame("ood", "key", "test")
