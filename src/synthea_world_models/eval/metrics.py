"""Weighted metrics and the patient-level bootstrap.

Every metric takes per-row weights. Index times are weighted 1/n per patient, and the
bootstrap resamples *patients*, multiplying each row's weight by how often its patient was
drawn. Predictions are sorted once per model, so a bootstrap replicate costs O(n).

- AUROC: probability a random positive outranks a random negative (ties count half)
- AUPRC: average precision (step-wise, as ``sklearn.metrics.average_precision_score``)
- Brier score
- ECE: |mean label - mean prediction| over 10 bins of equal weight, weighted by bin weight
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl


def patient_weights(patient_ids: np.ndarray) -> np.ndarray:
    """1/n per patient, where n is the patient's number of rows."""
    _, inverse, counts = np.unique(patient_ids, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


@dataclass
class Sorted:
    """Predictions sorted descending, with tie groups, for fast weighted metrics."""

    order: np.ndarray
    y: np.ndarray
    p: np.ndarray
    group_end: np.ndarray  # True at the last row of each tie group (in sorted order)

    @classmethod
    def of(cls, y: np.ndarray, p: np.ndarray) -> Sorted:
        order = np.argsort(-p, kind="stable")
        ps = p[order]
        end = np.ones(len(ps), dtype=bool)
        end[:-1] = ps[:-1] != ps[1:]
        return cls(order, y[order].astype(float), ps, end)


def _auroc(s: Sorted, w: np.ndarray) -> float:
    wp = w * s.y
    wn = w * (1 - s.y)
    tp = np.cumsum(wp)[s.group_end]
    fp = np.cumsum(wn)[s.group_end]
    P, N = tp[-1], fp[-1]
    if P <= 0 or N <= 0:
        return float("nan")
    tp0 = np.concatenate([[0.0], tp])
    fp0 = np.concatenate([[0.0], fp])
    # trapezoid over the ROC curve's tie-group steps = AUROC with half credit for ties
    return float(np.sum((fp0[1:] - fp0[:-1]) * (tp0[1:] + tp0[:-1]) / 2) / (P * N))


def _auprc(s: Sorted, w: np.ndarray) -> float:
    tp = np.cumsum(w * s.y)[s.group_end]
    allw = np.cumsum(w)[s.group_end]
    P = tp[-1]
    if P <= 0:
        return float("nan")
    precision = np.divide(tp, allw, out=np.zeros_like(tp), where=allw > 0)
    recall = tp / P
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def _brier(s: Sorted, w: np.ndarray) -> float:
    return float(np.sum(w * (s.p - s.y) ** 2) / np.sum(w))


def _ece(s: Sorted, w: np.ndarray, n_bins: int = 10) -> float:
    # ascending by prediction; bin edges at equal cumulative weight
    p, y, ww = s.p[::-1], s.y[::-1], w[::-1]
    cw = np.cumsum(ww)
    total = cw[-1]
    b = np.minimum((cw - ww / 2) / total * n_bins, n_bins - 1e-9).astype(int)
    W = np.bincount(b, ww, n_bins)
    py = np.bincount(b, ww * y, n_bins)
    pp = np.bincount(b, ww * p, n_bins)
    nz = W > 0
    return float(np.sum(np.abs(py[nz] - pp[nz])) / total)


FUNCS: dict[str, Callable[[Sorted, np.ndarray], float]] = {
    "auroc": _auroc,
    "auprc": _auprc,
    "brier": _brier,
    "ece": _ece,
}


def metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict[str, float]:
    s = Sorted.of(np.asarray(y), np.asarray(p, dtype=float))
    ws = np.asarray(w, dtype=float)[s.order]
    return {m: f(s, ws) for m, f in FUNCS.items()}


def reliability(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-weight bins: (mean prediction, observed rate, bin weight)."""
    order = np.argsort(p, kind="stable")
    p, y, w = p[order], y[order].astype(float), w[order]
    cw = np.cumsum(w)
    b = np.minimum((cw - w / 2) / cw[-1] * n_bins, n_bins - 1e-9).astype(int)
    W = np.bincount(b, w, n_bins)
    return np.bincount(b, w * p, n_bins) / W, np.bincount(b, w * y, n_bins) / W, W


def bootstrap(
    y: np.ndarray,
    preds: Mapping[str, np.ndarray],
    patient_ids: np.ndarray,
    n_reps: int = 1000,
    seed: int = 0,
    pairs: list[tuple[str, str]] | None = None,
) -> pl.DataFrame:
    """Point estimates and 95% patient-bootstrap CIs for each model, plus paired differences.

    Weights are 1/n per patient; in a replicate, each row's weight is multiplied by the
    number of times its patient was drawn. All models (and differences) share replicates.
    """
    y = np.asarray(y)
    uniq, pidx = np.unique(patient_ids, return_inverse=True)
    base_w = patient_weights(patient_ids)
    sorted_ = {m: Sorted.of(y, np.asarray(p, dtype=float)) for m, p in preds.items()}
    point = {m: {k: f(s, base_w[s.order]) for k, f in FUNCS.items()} for m, s in sorted_.items()}
    rng = np.random.default_rng(seed)
    reps = {m: {k: np.empty(n_reps) for k in FUNCS} for m in preds}
    for r in range(n_reps):
        draws = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = base_w * draws[pidx]
        for m, s in sorted_.items():
            ws = w[s.order]
            for k, f in FUNCS.items():
                reps[m][k][r] = f(s, ws)
    rows = []
    for m in preds:
        for k in FUNCS:
            lo, hi = np.nanpercentile(reps[m][k], [2.5, 97.5])
            rows.append({"model": m, "metric": k, "value": point[m][k], "lo": lo, "hi": hi})
    for a, b in pairs or []:
        for k in FUNCS:
            d = reps[a][k] - reps[b][k]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append(
                {
                    "model": f"{a} - {b}",
                    "metric": k,
                    "value": point[a][k] - point[b][k],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pl.DataFrame(rows)
