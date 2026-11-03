"""Baseline models: prevalence, age-only logistic regression, LightGBM.

All are fit with per-patient weights (1/n index times per patient) on the training split.
"""

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer

from synthea_world_models.config import AgeOnlyConfig, LightGBMConfig

Matrix = np.ndarray | sp.csr_matrix


@dataclass
class Prevalence:
    rate: float = 0.0

    def fit(self, y: np.ndarray, w: np.ndarray) -> Prevalence:
        self.rate = float(np.average(y, weights=w))
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.rate)


def fit_age_only(age: np.ndarray, y: np.ndarray, w: np.ndarray, cfg: AgeOnlyConfig) -> Pipeline:
    model = make_pipeline(
        SplineTransformer(n_knots=cfg.n_knots, degree=cfg.degree, extrapolation="linear"),
        LogisticRegression(C=cfg.C, max_iter=2000),
    )
    model.fit(age.reshape(-1, 1), y, logisticregression__sample_weight=w)
    return model


class LightGBMModel:
    """LightGBM on a dense or sparse matrix, with early stopping on val."""

    def __init__(self, cfg: LightGBMConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed
        self.booster: lgb.Booster | None = None
        self.features: list[str] = []

    def params(self) -> dict[str, Any]:
        c = self.cfg
        return {
            "objective": c.objective,
            "learning_rate": c.learning_rate,
            "num_leaves": c.num_leaves,
            "min_data_in_leaf": c.min_data_in_leaf,
            "feature_fraction": c.feature_fraction,
            "bagging_fraction": c.bagging_fraction,
            "lambda_l2": c.lambda_l2,
            "num_threads": c.num_threads,
            "deterministic": c.deterministic,
            "force_row_wise": c.force_row_wise,
            "seed": self.seed,
            "verbosity": -1,
            "metric": "binary_logloss",
        }

    def fit(
        self,
        x_tr: Matrix,
        y_tr: np.ndarray,
        w_tr: np.ndarray,
        x_va: Matrix,
        y_va: np.ndarray,
        w_va: np.ndarray,
        names: list[str],
        categorical: list[str],
    ) -> LightGBMModel:
        """Fit with feature ``names``; ``categorical`` columns hold integer codes."""
        self.features = names
        dtr = lgb.Dataset(
            x_tr,
            y_tr,
            weight=w_tr,
            feature_name=self.features,
            categorical_feature=categorical,
            free_raw_data=False,
        )
        dva = lgb.Dataset(
            x_va,
            y_va,
            weight=w_va,
            reference=dtr,
            feature_name=self.features,
            categorical_feature=categorical,
            free_raw_data=False,
        )
        self.booster = lgb.train(
            self.params(),
            dtr,
            num_boost_round=self.cfg.max_rounds,
            valid_sets=[dva],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, x: Matrix) -> np.ndarray:
        assert self.booster is not None
        return np.asarray(self.booster.predict(x, num_iteration=self.booster.best_iteration))

    def importance(self) -> pl.DataFrame:
        assert self.booster is not None
        gain = self.booster.feature_importance("gain", iteration=self.booster.best_iteration)
        return (
            pl.DataFrame({"feature": self.features, "gain": gain})
            .with_columns((pl.col("gain") / pl.col("gain").sum() * 100).alias("pct"))
            .sort("gain", descending=True)
        )
