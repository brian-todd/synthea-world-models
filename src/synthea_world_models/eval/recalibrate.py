"""Recalibrating the simulation's Monte Carlo fractions.

A simulated probability is r / n: r of the n scored futures had the outcome. With n = 32 it
can be exactly 0 or 1, and it is too extreme on ``return_unplanned``. Two steps fix that:

1. Smooth: (r + 1/2) / (n + 1), so no estimate is 0 or 1 and the logit is finite.
2. Platt scaling fitted on val: p = sigmoid(a + b * logit(smoothed)), patient-weighted.

Both are monotone in r / n for fixed n (b > 0 is checked), so AUROC barely changes; only
ties between equal fractions with different n can reorder.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


def smooth(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(r + 1/2) / (n + 1) from fractions p = r / n."""
    return (p * n + 0.5) / (n + 1.0)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


@dataclass(frozen=True)
class Platt:
    a: float
    b: float

    def __call__(self, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        z = self.a + self.b * _logit(smooth(p, n))
        return 1.0 / (1.0 + np.exp(-z))


def fit_platt(p: np.ndarray, n: np.ndarray, y: np.ndarray, w: np.ndarray) -> Platt:
    x = _logit(smooth(p, n))[:, None]
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
    lr.fit(x, y.astype(int), sample_weight=w)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    if b <= 0:
        raise ValueError(f"Platt slope {b:.3f} is not positive: the map would not be monotone")
    return Platt(a, b)
