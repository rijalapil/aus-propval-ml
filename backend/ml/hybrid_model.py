"""Hybrid two-stage real-estate valuation estimator: Ridge macro extrapolator + GBDT residual learner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.features import STATES


class HybridMacroResidualRegressor(BaseEstimator, RegressorMixin):
    """Two-stage hybrid AVM: Ridge macro-temporal extrapolator + GBDT non-linear residual learner."""

    def __init__(self, tree_estimator: Any, alpha: float = 2.0) -> None:
        self.tree_estimator = tree_estimator
        self.alpha = alpha
        self.trend_model_: Pipeline | None = None
        self.feature_cols_: list[str] = []

    @staticmethod
    def _build_macro_matrix(X: pd.DataFrame) -> np.ndarray:
        """Build state-interacted time trend & RBA rate matrix for smooth temporal extrapolation."""
        t = (X["sale_year"].to_numpy(dtype=np.float64) - 2021.0).reshape(-1, 1)
        base_med = X["log_suburb_median"].to_numpy(dtype=np.float64).reshape(-1, 1)
        cols = [base_med, t]
        for s in STATES:
            st_ind = X[f"state_{s}"].to_numpy(dtype=np.float64).reshape(-1, 1)
            cols.append(st_ind * t)
        if "rba_cash_rate_lag6m" in X.columns:
            rba = X["rba_cash_rate_lag6m"].to_numpy(dtype=np.float64).reshape(-1, 1)
            cols.append(rba)
            for s in STATES:
                st_ind = X[f"state_{s}"].to_numpy(dtype=np.float64).reshape(-1, 1)
                cols.append(st_ind * rba)
        if "housing_credit_yoy" in X.columns:
            cols.append(X["housing_credit_yoy"].to_numpy(dtype=np.float64).reshape(-1, 1))
        return np.hstack(cols)

    MACRO_ONLY_COLS = ("sale_year", "rba_cash_rate", "rba_cash_rate_lag6m", "mortgage_rate", "cpi_yoy", "housing_credit_yoy")

    def _tree_view(self, X: pd.DataFrame) -> pd.DataFrame:
        # Zero out macro-temporal columns in the residual tree so Ridge cleanly owns time/RBA extrapolation
        # without double-counting rate shocks or overfitting historical year buckets.
        Xt = X.copy()
        for col in self.MACRO_ONLY_COLS:
            if col in Xt.columns:
                Xt[col] = 0.0
        return Xt

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HybridMacroResidualRegressor":
        self.feature_cols_ = list(X.columns)
        M = self._build_macro_matrix(X)
        self.trend_model_ = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=self.alpha))])
        self.trend_model_.fit(M, y)
        residuals = y - self.trend_model_.predict(M)
        self.tree_estimator.fit(self._tree_view(X), residuals)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.trend_model_ is not None
        M = self._build_macro_matrix(X)
        return self.trend_model_.predict(M) + self.tree_estimator.predict(self._tree_view(X))
