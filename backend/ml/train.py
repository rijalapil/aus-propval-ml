"""Step 3: Hybrid Linear-Macro + GBDT Residual Multimodal Training, Benchmark & Conformal Calibration.

Solves the classic real-estate tree extrapolation trap on out-of-time splits (2016–2023 -> 2025–2026):
A regularized linear macro-temporal stage models smooth state-specific appreciation & RBA interest-rate
elasticity, while gradient-boosted trees (LightGBM / XGBoost / HistGB) model non-linear property,
suburb buyer/seller behaviour, and 16-D house-photo vision interactions on the residuals.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.data.generate_dataset import load_or_build_dataset
from backend.ml.features import (
    ALL_MODEL_FEATURES,
    PLUS_RBA_MACRO_FEATURES,
    PLUS_SUBURB_BEHAVIOUR_FEATURES,
    PROPERTY_ONLY_FEATURES,
    engineer_features,
)
from backend.ml.hybrid_model import HybridMacroResidualRegressor

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def _eval_dollar_metrics(y_true_dollars: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_pred = np.exp(y_pred_log)
    return {
        "r2": round(float(r2_score(y_true_dollars, y_pred)), 4),
        "r2_log": round(float(r2_score(np.log(y_true_dollars), y_pred_log)), 4),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true_dollars, y_pred) * 100.0), 2),
        "mae_aud": round(float(mean_absolute_error(y_true_dollars, y_pred)), 0),
        "median_ae_aud": round(float(np.median(np.abs(y_true_dollars - y_pred))), 0),
        "rmse_aud": round(float(root_mean_squared_error(y_true_dollars, y_pred)), 0),
    }


def _candidate_models(seed: int = 42) -> dict[str, Any]:
    return {
        "Hybrid LightGBM": HybridMacroResidualRegressor(
            lgb.LGBMRegressor(
                n_estimators=420,
                learning_rate=0.045,
                num_leaves=39,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=1.5,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        ),
        "Hybrid XGBoost": HybridMacroResidualRegressor(
            xgb.XGBRegressor(
                n_estimators=420,
                learning_rate=0.045,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=1.5,
                random_state=seed,
                n_jobs=1,
                tree_method="hist",
            )
        ),
        "Hybrid HistGB": HybridMacroResidualRegressor(
            HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.05,
                max_depth=7,
                l2_regularization=1.5,
                random_state=seed,
            )
        ),
        "Pure RandomForest": RandomForestRegressor(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        ),
        "Ridge Baseline": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=5.0)),
            ]
        ),
    }


def train_pipeline(n_sales: int = 18000, force_rebuild_data: bool = False) -> dict[str, Any]:
    """Train, benchmark, run ablation study, calibrate 90% conformal intervals & save artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_or_build_dataset(n_sales=n_sales, force_rebuild=force_rebuild_data)

    X_all = engineer_features(df)
    y_dollars = df["sold_price"].to_numpy(dtype=np.float64)
    y_log = np.log(y_dollars)

    # Strict Out-of-Time Temporal Split (zero future leakage!)
    train_mask = df["sale_year"] <= 2023
    cal_mask = df["sale_year"] == 2024
    test_mask = df["sale_year"] >= 2025

    X_train, y_train = X_all[train_mask], y_log[train_mask]
    X_cal, y_cal = X_all[cal_mask], y_log[cal_mask]
    X_test, y_test_aud = X_all[test_mask], y_dollars[test_mask]

    # 1. Benchmark 5 Supervised Model Families
    benchmark_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, est in _candidate_models().items():
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        pred_test_log = est.predict(X_test)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        m = _eval_dollar_metrics(y_test_aud, pred_test_log)
        benchmark_rows.append({"model": name, **m, "train_time_ms": elapsed_ms})
        fitted_models[name] = est

    benchmark_rows.sort(key=lambda r: (r["mape_pct"], r["rmse_aud"]))
    best_name = benchmark_rows[0]["model"]
    best_model = fitted_models[best_name]

    # 2. Split Conformal Prediction 90% Interval Calibration on 2024 hold-back year
    cal_preds = best_model.predict(X_cal)
    cal_abs_res = np.abs(y_cal - cal_preds)
    alpha = 0.10
    q_level = min(1.0, np.ceil((len(cal_abs_res) + 1) * (1.0 - alpha)) / len(cal_abs_res))
    conformal_q_log = float(np.quantile(cal_abs_res, q_level))

    test_preds_log = best_model.predict(X_test)
    low_aud = np.exp(test_preds_log - conformal_q_log)
    high_aud = np.exp(test_preds_log + conformal_q_log)
    empirical_coverage = round(float(np.mean((y_test_aud >= low_aud) & (y_test_aud <= high_aud)) * 100.0), 1)

    # 3. Quantitative Ablation Study (Property -> +Suburb Behaviour -> +RBA Macro -> +House Photo Vision)
    ablation_specs = [
        ("Property Only", PROPERTY_ONLY_FEATURES),
        ("+ Suburb Buyer/Seller Behaviour", PLUS_SUBURB_BEHAVIOUR_FEATURES),
        ("+ RBA Cash Rate & Macro", PLUS_RBA_MACRO_FEATURES),
        ("+ House Photo Vision (Full Multimodal)", ALL_MODEL_FEATURES),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for stage_label, feat_cols in ablation_specs:
        ab_model = HybridMacroResidualRegressor(
            lgb.LGBMRegressor(
                n_estimators=320, learning_rate=0.045, num_leaves=39, random_state=42, n_jobs=1, verbose=-1
            )
        )
        ab_model.fit(X_train[feat_cols], y_train)
        ab_pred = ab_model.predict(X_test[feat_cols])
        ab_m = _eval_dollar_metrics(y_test_aud, ab_pred)
        ablation_rows.append({"stage": stage_label, "n_features": len(feat_cols), **ab_m})

    # 4. Per-State Holdout Accuracy across ALL 8 Australian States & Territories
    test_df = df[test_mask].copy()
    test_df["pred_aud"] = np.exp(test_preds_log)
    state_metrics: list[dict[str, Any]] = []
    for state, grp in test_df.groupby("state"):
        sm = _eval_dollar_metrics(grp["sold_price"].to_numpy(), np.log(grp["pred_aud"].to_numpy()))
        state_metrics.append(
            {"state": state, "test_sales": int(len(grp)), "median_sold_aud": int(grp["sold_price"].median()), **sm}
        )
    state_metrics.sort(key=lambda r: r["state"])

    # 5. Fit production winning model on full 2016–2026 national dataset
    prod_model = _candidate_models()[best_name]
    prod_model.fit(X_all, y_log)

    metrics = {
        "best_model": best_name,
        "dataset": {
            "total_sales": int(len(df)),
            "states_covered": int(df["state"].nunique()),
            "suburbs_covered": int(df["suburb"].nunique()),
            "train_sales_2016_2023": int(train_mask.sum()),
            "calibration_sales_2024": int(cal_mask.sum()),
            "holdout_test_sales_2025_2026": int(test_mask.sum()),
            "n_features": len(ALL_MODEL_FEATURES),
        },
        "holdout_winner": benchmark_rows[0],
        "conformal_90": {
            "target_coverage_pct": 90.0,
            "empirical_holdout_coverage_pct": empirical_coverage,
            "log_half_width": round(conformal_q_log, 4),
            "approx_pct_band": round((np.exp(conformal_q_log) - 1.0) * 100.0, 1),
        },
        "model_benchmark": benchmark_rows,
        "ablation_study": ablation_rows,
        "per_state_holdout": state_metrics,
    }

    bundle = {
        "model": prod_model,
        "best_model_name": best_name,
        "feature_names": ALL_MODEL_FEATURES,
        "conformal_q_log": conformal_q_log,
        "metrics": metrics,
        "base_log_price": float(np.mean(y_log)),
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = train_pipeline()
    print(f"Best Model: {summary['best_model']}")
    print("Holdout Benchmark (2025–2026):")
    for row in summary["model_benchmark"]:
        print(f"  {row['model']:22s} | MAPE={row['mape_pct']:5.2f}% | R²={row['r2']:.4f} | MedianAE=${row['median_ae_aud']:,.0f}")
    print("\nAblation Study:")
    for row in summary["ablation_study"]:
        print(f"  {row['stage']:40s} | MAPE={row['mape_pct']:5.2f}% | R²={row['r2']:.4f}")
    print(f"\n90% Conformal Coverage on 2025–2026 holdout: {summary['conformal_90']['empirical_holdout_coverage_pct']}%")
