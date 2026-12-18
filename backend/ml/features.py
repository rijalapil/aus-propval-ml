"""Feature engineering & SHAP grouping for AusPropVal AI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.ml.vision import VISION_FEATURE_NAMES

STATES: tuple[str, ...] = ("NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT")
PROP_TYPES: tuple[str, ...] = ("House", "Townhouse", "Apartment")

BASE_NUMERIC_FEATURES: list[str] = [
    "sale_year",
    "bedrooms",
    "bathrooms",
    "car_spaces",
    "land_sqm",
    "log_land_sqm",
    "frontage_m",
    "floor_sqm",
    "log_floor_sqm",
    "building_age_yrs",
    "built_year",
    "has_pool",
    "has_solar",
    "renovated",
    "cbd_km",
    "coast_km",
    "station_km",
    "school_km",
    "park_km",
    "amenity_km",
    "walkability_score",
    "school_rating",
    "seifa_score",
    "log_suburb_median",
    # RBA & Macroeconomic features
    "rba_cash_rate",
    "rba_cash_rate_lag6m",
    "mortgage_rate",
    "borrowing_power_idx",
    "cpi_yoy",
    "housing_credit_yoy",
    # Suburb Buyer / Seller Behaviour features
    "buyer_demand_idx",
    "seller_supply_idx",
    "demand_supply_ratio",
    "days_on_market",
    "clearance_rate",
    "vendor_discount_pct",
    # Multimodal Vision summary + 16-D image embedding
    "visual_condition_score",
    *VISION_FEATURE_NAMES,
]

CATEGORICAL_ONEHOT_FEATURES: list[str] = [
    *[f"state_{s}" for s in STATES],
    *[f"ptype_{p}" for p in PROP_TYPES],
]

ALL_MODEL_FEATURES: list[str] = BASE_NUMERIC_FEATURES + CATEGORICAL_ONEHOT_FEATURES

# Feature subsets for quantitative ablation study
PROPERTY_ONLY_FEATURES: list[str] = [
    "sale_year", "bedrooms", "bathrooms", "car_spaces", "land_sqm", "log_land_sqm", "frontage_m",
    "floor_sqm", "log_floor_sqm", "building_age_yrs", "built_year", "has_pool", "has_solar",
    "renovated", "cbd_km", "coast_km", "station_km", "school_km", "park_km", "amenity_km",
    "walkability_score", "school_rating", "seifa_score",
    "log_suburb_median", *CATEGORICAL_ONEHOT_FEATURES,
]
PLUS_SUBURB_BEHAVIOUR_FEATURES: list[str] = PROPERTY_ONLY_FEATURES + [
    "buyer_demand_idx", "seller_supply_idx", "demand_supply_ratio",
    "days_on_market", "clearance_rate", "vendor_discount_pct",
]
PLUS_RBA_MACRO_FEATURES: list[str] = PLUS_SUBURB_BEHAVIOUR_FEATURES + [
    "rba_cash_rate", "rba_cash_rate_lag6m", "mortgage_rate",
    "borrowing_power_idx", "cpi_yoy", "housing_credit_yoy",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived log/affordability/one-hot features matching ALL_MODEL_FEATURES."""
    out = df.copy()
    out["log_land_sqm"] = np.log1p(np.maximum(out["land_sqm"].astype(float), 0.0))
    out["log_floor_sqm"] = np.log1p(np.maximum(out["floor_sqm"].astype(float), 20.0))
    out["log_suburb_median"] = np.log(np.maximum(out["suburb_median_ref"].astype(float), 100_000.0))

    # Borrowing power index: 30-yr annuity factor normalized to 6.5% mortgage rate
    r_m = np.maximum(out["mortgage_rate"].astype(float), 1.5) / 100.0 / 12.0
    n_pmt = 360.0
    annuity = (1.0 - np.power(1.0 + r_m, -n_pmt)) / r_m
    r_ref = 0.065 / 12.0
    annuity_ref = (1.0 - np.power(1.0 + r_ref, -n_pmt)) / r_ref
    out["borrowing_power_idx"] = np.round(annuity / annuity_ref, 4)

    for s in STATES:
        out[f"state_{s}"] = (out["state"] == s).astype(np.float32)
    for p in PROP_TYPES:
        out[f"ptype_{p}"] = (out["property_type"] == p).astype(np.float32)

    return out[ALL_MODEL_FEATURES].astype(np.float32)


def feature_to_shap_group(feature_name: str) -> str:
    """Map individual model features to clean business-readable SHAP waterfall buckets."""
    if feature_name in ("log_suburb_median", "seifa_score", "cbd_km", "coast_km") or feature_name.startswith("state_"):
        return "Suburb & Location Tier"
    if feature_name in ("bedrooms", "bathrooms", "car_spaces", "land_sqm", "log_land_sqm", "frontage_m", "floor_sqm", "log_floor_sqm") or feature_name.startswith("ptype_"):
        return "Property Size, Land & Frontage"
    if feature_name in ("rba_cash_rate", "rba_cash_rate_lag6m", "mortgage_rate", "borrowing_power_idx", "cpi_yoy", "housing_credit_yoy", "sale_year"):
        return "RBA Interest Rate & Macro"
    if feature_name in ("buyer_demand_idx", "seller_supply_idx", "demand_supply_ratio", "days_on_market", "clearance_rate", "vendor_discount_pct"):
        return "Buyer & Seller Market Behaviour"
    if feature_name == "visual_condition_score" or feature_name.startswith("vis_emb_"):
        return "House Photo / Visual Condition"
    if feature_name in ("has_pool", "has_solar", "school_rating", "station_km", "school_km", "park_km", "amenity_km", "walkability_score"):
        return "Schools, Transit & Amenities"
    return "Built Year & Renovation"
