import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from synthea_world_models.eval.metrics import bootstrap, metrics, patient_weights, reliability
from synthea_world_models.eval.recalibrate import Platt, fit_platt, smooth


@pytest.mark.parametrize("seed", range(5))
def test_weighted_metrics_match_sklearn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 500
    y = rng.random(n) < 0.3
    # rounded predictions to force ties
    p = np.round(np.clip(0.3 + 0.3 * (y - 0.3) + rng.normal(0, 0.2, n), 0, 1), 2)
    w = rng.random(n) + 0.1
    m = metrics(y, p, w)
    assert m["auroc"] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert m["auprc"] == pytest.approx(average_precision_score(y, p, sample_weight=w))
    assert m["brier"] == pytest.approx(np.average((p - y) ** 2, weights=w))


def test_ece_zero_when_calibrated_per_bin() -> None:
    p = np.repeat(np.linspace(0.05, 0.95, 10), 100)
    y = np.concatenate([np.arange(100) < round(q * 100) for q in np.linspace(0.05, 0.95, 10)])
    m = metrics(y, p, np.ones_like(p))
    assert m["ece"] == pytest.approx(0.0, abs=1e-12)
    mean_p, obs, _ = reliability(y, p, np.ones_like(p))
    assert np.allclose(mean_p, obs)


def test_patient_weights() -> None:
    w = patient_weights(np.array(["a", "a", "b", "c", "c", "c"]))
    assert w.tolist() == pytest.approx([0.5, 0.5, 1, 1 / 3, 1 / 3, 1 / 3])


def test_bootstrap_shapes_and_paired_difference() -> None:
    rng = np.random.default_rng(0)
    pids = np.repeat(np.arange(200), 3)
    y = rng.random(600) < 0.4
    good = np.clip(y * 0.6 + rng.random(600) * 0.4, 0, 1)
    bad = rng.random(600)
    out = bootstrap(y, {"good": good, "bad": bad}, pids, n_reps=200, pairs=[("good", "bad")])
    row = out.filter((out["model"] == "good - bad") & (out["metric"] == "auroc")).row(0, named=True)
    assert row["lo"] > 0  # clearly better, and the paired CI shows it
    pt = out.filter((out["model"] == "good") & (out["metric"] == "auroc")).row(0, named=True)
    assert pt["lo"] <= pt["value"] <= pt["hi"]
    # point estimate uses 1/n patient weights
    assert pt["value"] == pytest.approx(roc_auc_score(y, good, sample_weight=patient_weights(pids)))


def test_platt_recovers_known_map() -> None:
    rng = np.random.default_rng(0)
    n = np.full(20_000, 32.0)
    p = rng.integers(0, 33, n.size) / 32
    true = Platt(0.3, 0.6)
    y = rng.random(n.size) < true(p, n)
    got = fit_platt(p, n, y, np.ones(n.size))
    assert got.a == pytest.approx(0.3, abs=0.05)
    assert got.b == pytest.approx(0.6, abs=0.05)
    assert smooth(np.array([0.0, 1.0]), np.array([32.0, 32.0])).tolist() == [0.5 / 33, 32.5 / 33]
