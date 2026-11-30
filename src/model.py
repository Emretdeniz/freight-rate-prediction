"""Two-stage freight rate model.

log(rate / distance) = linear(trend, market, distance, equipment, geography, ...)
                     + gradient_boosting(residual structure)

Why two stages: tree models predict a constant outside the range they were
trained on, so they cannot carry the upward price trend into Nov-Dec or price a
city further south than any training city. A linear model can. The trees then
only learn what is left (non-linear effects and interactions), which does not
depend on the date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.features import LINEAR_FEATURES, TREE_FEATURES, build_features, target


DEFAULT_TREE_PARAMS = {
    "loss": "absolute_error",     # robust to any remaining bad labels
    "learning_rate": 0.05,
    "max_iter": 400,
    "min_samples_leaf": 40,
}


class TwoStageRateModel:
    def __init__(self, use_trees: bool = True, use_trend: bool = True,
                 trend_damping: float = 1.0, random_state: int = 0,
                 tree_params: dict | None = None):
        """
        use_trees:     add the gradient-boosting stage (False = linear model only).
        use_trend:     include the linear time trend (False = ablation).
        trend_damping: share of the trend applied beyond the last training date
                       (1.0 = full trend, 0.0 = freeze the price level at the end).
        tree_params:   overrides for the gradient-boosting settings (tuning check).
        """
        self.use_trees = use_trees
        self.use_trend = use_trend
        self.trend_damping = trend_damping
        self.random_state = random_state
        self.tree_params = {**DEFAULT_TREE_PARAMS, **(tree_params or {})}

    def _linear_columns(self) -> list[str]:
        return [c for c in LINEAR_FEATURES if self.use_trend or c != "months"]

    def _linear_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self._linear_columns()].copy()
        if self.use_trend:
            # Beyond the training window, only apply part of the trend if asked.
            extra = (X["months"] - self.last_month_).clip(lower=0)
            X["months"] = X["months"] - (1 - self.trend_damping) * extra
        return X

    def fit(self, df: pd.DataFrame) -> "TwoStageRateModel":
        """Fit on cleaned, non-corrupted training rows."""
        X = build_features(df)
        y = target(df)
        self.last_month_ = X["months"].max()

        self.linear_ = LinearRegression().fit(self._linear_inputs(X), y)
        residual = y - self.linear_.predict(self._linear_inputs(X))

        if self.use_trees:
            self.trees_ = HistGradientBoostingRegressor(
                **self.tree_params,
                categorical_features=["equipment_code"],
                random_state=self.random_state,
            ).fit(X[TREE_FEATURES], residual)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted posted_rate in dollars."""
        X = build_features(df)
        log_rpm = self.linear_.predict(self._linear_inputs(X))
        if self.use_trees:
            log_rpm = log_rpm + self.trees_.predict(X[TREE_FEATURES])
        return np.exp(log_rpm) * df["distance"].to_numpy()

    def linear_effects(self) -> pd.Series:
        """Coefficients of the linear stage, for reporting."""
        return pd.Series(self.linear_.coef_, index=self._linear_columns())
