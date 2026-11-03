"""Checks on the generated dev population (run with ``pytest -m integration``).

Needs: ``swm synthea generate dev``, ``swm data ingest dev``, ``swm data build dev``,
``swm tokenizer fit dev``, ``swm tokenizer encode dev --tokenizer dev``.
"""

from datetime import UTC, datetime

import numpy as np
import pytest

from synthea_world_models import datasets
from synthea_world_models.config import load_data_config
from synthea_world_models.tokenizer.codec import build_input, decode, encode_events
from synthea_world_models.tokenizer.store import TokenStore, store_dir, tokenizer_path
from synthea_world_models.tokenizer.vocab import Tokenizer

pytestmark = pytest.mark.integration
POP = "dev"


@pytest.fixture(scope="module")
def store() -> tuple[Tokenizer, TokenStore]:
    if not tokenizer_path(POP).exists():
        pytest.skip("dev tokenizer not fit")
    return Tokenizer.load(tokenizer_path(POP)), TokenStore.open(store_dir(POP, POP))


def test_splits_disjoint() -> None:
    if not (datasets.processed_dir(POP) / "patients.parquet").exists():
        pytest.skip("dev not built")
    patients = datasets.load_patients(POP)
    assert patients["patient_id"].is_unique().all()
    assert set(patients["split"].unique()) <= {"train", "val", "test"}


def test_real_inputs_end_at_cut(store: tuple[Tokenizer, TokenStore]) -> None:
    tok, st = store
    rng = np.random.default_rng(0)
    for pid in st.patients["patient_id"].sample(300, seed=0):
        toks, times = st.patient(pid)
        info = st.info(pid)
        cut = int(times[rng.integers(len(times))])
        ids, start = build_input(toks, times, cut, info["sex"], info["birth_s"], tok)
        n = len(ids) - 2
        assert len(ids) <= tok.config["context_length"]
        assert times[start + n - 1] <= cut
        if start + n < len(toks):
            assert times[start + n] > cut


def test_real_round_trip(store: tuple[Tokenizer, TokenStore]) -> None:
    tok, st = store
    roles = load_data_config().roles
    rng = np.random.default_rng(0)
    for pid in st.patients["patient_id"].sample(100, seed=1):
        toks, times = st.patient(pid)
        dec = decode(toks, datetime.fromtimestamp(int(times[0]), UTC), pid, tok, roles, rng)
        assert not dec.invalid
        assert np.array_equal(encode_events(dec.events, tok).tokens, toks)
