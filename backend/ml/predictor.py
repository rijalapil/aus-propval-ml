"""Production multimodal inference, TreeSHAP dollar waterfall & RBA what-if simulator."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from backend.data.generate_dataset import (
    DATASET_CSV_PATH,
    load_or_build_dataset,
    load_rba_history,
    load_suburbs,
)
from backend.ml.address_intel import state_from_postcode_or_coords, synthesize_suburb_profile
from backend.ml.features import ALL_MODEL_FEATURES, engineer_features, feature_to_shap_group
from backend.ml.train import BUNDLE_PATH, METRICS_PATH, train_pipeline
from backend.ml.vision import DEFAULT_ENCODER, VISION_FEATURE_NAMES, VisualAssessment, embedding_from_condition_score


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _monthly_mortgage_aud(price_aud: float, mortgage_rate_pct: float, lvr: float = 0.80, years: int = 30) -> int:
    principal = price_aud * lvr
    r = max(mortgage_rate_pct, 0.5) / 100.0 / 12.0
    n = years * 12
    pmt = principal * (r * (1 + r) ** n) / (((1 + r) ** n) - 1)
    return int(round(pmt))


def _market_regime(buyer_demand: float, seller_supply: float, dom: float) -> dict[str, Any]:
    pressure = buyer_demand - seller_supply
    if pressure >= 35 or dom <= 22:
        label = "Strong Seller's Market"
        tone = "hot"
        summary = "High buyer competition and tight listing supply driving rapid clearances and minimal vendor discounting."
    elif pressure >= 15:
        label = "Seller-Leaning Market"
        tone = "warm"
        summary = "Healthy buyer enquiry outpacing new stock; well-presented homes clear reliably near guide."
    elif pressure >= -5:
        label = "Balanced Market"
        tone = "neutral"
        summary = "Buyer demand and listing volume are broadly matched, giving buyers time to negotiate."
    else:
        label = "Buyer-Leaning Market"
        tone = "cool"
        summary = "Elevated stock levels and longer days on market create stronger negotiation leverage for buyers."
    return {"label": label, "tone": tone, "pressure_score": round(pressure, 1), "summary": summary}


class ValuationEngine:
    """Singleton production inference engine for AusPropVal AI."""

    def __init__(self) -> None:
        if not BUNDLE_PATH.exists():
            train_pipeline()
        self.bundle: dict[str, Any] = joblib.load(BUNDLE_PATH)
        self.model = self.bundle["model"]
        self.best_model_name: str = self.bundle["best_model_name"]
        self.conformal_q_log: float = float(self.bundle["conformal_q_log"])
        self.metrics: dict[str, Any] = self.bundle["metrics"]

        self.suburbs: list[dict[str, Any]] = load_suburbs()
        self.rba_df: pd.DataFrame = load_rba_history()
        self.latest_rba: dict[str, Any] = self.rba_df.iloc[-1].to_dict()
        self.sales_df: pd.DataFrame = load_or_build_dataset() if DATASET_CSV_PATH.exists() else pd.DataFrame()

        try:
            tree_target = getattr(self.model, "tree_estimator", self.model)
            self.explainer = shap.TreeExplainer(tree_target)
        except Exception:
            self.explainer = None

    def resolve_suburb(
        self,
        suburb: str | None = None,
        postcode: str | None = None,
        state: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """Resolve ANY Australian address/postcode/lat-lon using curated index + nationwide IDW interpolation."""
        if postcode:
            p_clean = str(postcode).strip()
            for s in self.suburbs:
                if s["postcode"] == p_clean:
                    return s
        if suburb:
            s_low = suburb.strip().lower()
            for s in self.suburbs:
                if s["suburb"].lower() == s_low:
                    return s
        if lat is not None and lon is not None:
            st = state.strip().upper() if state else state_from_postcode_or_coords(postcode, lat, lon)
            return synthesize_suburb_profile(
                lat=lat,
                lon=lon,
                suburb=suburb or "",
                postcode=postcode or "",
                state=st,
                known_suburbs=self.suburbs,
            )
        if suburb:
            s_low = suburb.strip().lower()
            for s in self.suburbs:
                if s_low in s["suburb"].lower() or s_low in s["city"].lower():
                    return s
        if state:
            st_up = state.strip().upper()
            for s in self.suburbs:
                if s["state"] == st_up:
                    return s
        return self.suburbs[0]

    def _build_feature_row(
        self,
        sub: dict[str, Any],
        payload: dict[str, Any],
        visual: VisualAssessment | None,
        rba_cash_rate_override: float | None = None,
    ) -> pd.DataFrame:
        ptype = payload.get("property_type", "House")
        base_med = (
            float(sub["median_house"])
            if ptype == "House"
            else (float(sub["median_unit"]) if ptype == "Apartment" else float(sub["median_house"] * 0.72 + sub["median_unit"] * 0.28))
        )

        cash_rate = float(rba_cash_rate_override if rba_cash_rate_override is not None else payload.get("rba_cash_rate", self.latest_rba["cash_rate"]))
        mortgage_rate = round(cash_rate + 4.10, 2)
        cash_rate_lag6m = float(payload.get("rba_cash_rate_lag6m", cash_rate))

        # Dynamic suburb market behaviour adjusts smoothly if user simulates an RBA rate cut/hike!
        base_rba = float(self.latest_rba["cash_rate"])
        rate_delta = cash_rate - base_rba
        buyer_demand = float(np.clip(payload.get("buyer_demand_idx", sub["buyer_demand_idx"]) - rate_delta * 3.0, 25, 99))
        seller_supply = float(np.clip(payload.get("seller_supply_idx", sub["seller_supply_idx"]) + rate_delta * 2.2, 18, 95))
        dom = float(np.clip(payload.get("days_on_market", sub["days_on_market"]) + rate_delta * 4.2, 9, 95))
        clearance = float(np.clip(payload.get("clearance_rate", sub["clearance_rate"]) - rate_delta * 0.03, 0.38, 0.92))
        vendor_disc = float(np.clip(sub["vendor_discount_pct"] - rate_delta * 0.4, -11.0, 1.5))

        sale_year = int(payload.get("sale_year", 2026))
        if payload.get("built_year") is not None:
            built_year = int(payload["built_year"])
            building_age = max(0, sale_year - built_year)
        else:
            building_age = int(payload.get("building_age_yrs", 18))
            built_year = max(1900, sale_year - building_age)

        if visual is not None:
            v_score = visual.overall_visual_score
            v_emb = np.array(visual.embedding, dtype=np.float32)
        else:
            default_vis = 72.0 if (payload.get("renovated") or building_age <= 10) else 60.0
            v_score = float(payload.get("visual_condition_score", default_vis))
            v_emb = embedding_from_condition_score(v_score)

        land_sqm = float(0.0 if ptype == "Apartment" else payload.get("land_sqm", 520.0))
        frontage_m = float(
            0.0
            if ptype == "Apartment"
            else payload.get("frontage_m", round(math.sqrt(max(land_sqm, 120.0)) * 0.68, 1))
        )
        station_km = float(payload.get("station_km", max(0.8, round(sub["cbd_km"] * 0.14, 2))))
        school_km = float(payload.get("school_km", round(min(2.8, max(0.35, 0.55 + sub["cbd_km"] * 0.025)), 2)))
        park_km = float(payload.get("park_km", round(min(1.8, max(0.20, 0.35 + sub["cbd_km"] * 0.015)), 2)))
        amenity_km = float(payload.get("amenity_km", round(min(2.4, max(0.20, 0.45 + sub["cbd_km"] * 0.022)), 2)))
        walkability = int(
            payload.get(
                "walkability_score",
                int(np.clip(100.0 - station_km * 8.0 - amenity_km * 14.0 - school_km * 8.0 - park_km * 10.0, 20, 98)),
            )
        )

        row: dict[str, Any] = {
            "sale_year": sale_year,
            "state": sub["state"],
            "property_type": ptype,
            "bedrooms": int(payload.get("bedrooms", 3)),
            "bathrooms": int(payload.get("bathrooms", 2)),
            "car_spaces": int(payload.get("car_spaces", 2)),
            "land_sqm": land_sqm,
            "frontage_m": frontage_m,
            "floor_sqm": float(payload.get("floor_sqm", 190.0 if ptype == "House" else 95.0)),
            "building_age_yrs": building_age,
            "built_year": built_year,
            "has_pool": int(bool(payload.get("has_pool", False))),
            "has_solar": int(bool(payload.get("has_solar", False))),
            "renovated": int(bool(payload.get("renovated", False))),
            "cbd_km": float(payload.get("cbd_km", sub["cbd_km"])),
            "coast_km": float(payload.get("coast_km", sub["coast_km"])),
            "station_km": station_km,
            "school_km": school_km,
            "park_km": park_km,
            "amenity_km": amenity_km,
            "walkability_score": walkability,
            "school_rating": float(payload.get("school_rating", round(min(9.6, 6.2 + (sub["seifa_score"] - 1000) / 48.0), 1))),
            "seifa_score": float(sub["seifa_score"]),
            "suburb_median_ref": base_med,
            "rba_cash_rate": cash_rate,
            "rba_cash_rate_lag6m": cash_rate_lag6m,
            "mortgage_rate": mortgage_rate,
            "cpi_yoy": float(self.latest_rba["cpi_yoy"]),
            "housing_credit_yoy": float(self.latest_rba["housing_credit_yoy"]),
            "buyer_demand_idx": round(buyer_demand, 1),
            "seller_supply_idx": round(seller_supply, 1),
            "demand_supply_ratio": round(buyer_demand / max(seller_supply, 10.0), 3),
            "days_on_market": round(dom, 1),
            "clearance_rate": round(clearance, 3),
            "vendor_discount_pct": round(vendor_disc, 2),
            "visual_condition_score": round(v_score, 1),
        }
        for i, vname in enumerate(VISION_FEATURE_NAMES):
            row[vname] = float(v_emb[i])
        return engineer_features(pd.DataFrame([row]))

    def _compute_shap_waterfall(self, X_row: pd.DataFrame, pred_log: float) -> list[dict[str, Any]]:
        """Combine Ridge macro-trend attribution + TreeSHAP residual attributions into AUD impacts."""
        pred_aud = float(np.exp(pred_log))
        if self.explainer is None:
            return []

        sv = np.asarray(self.explainer.shap_values(X_row)).reshape(-1)
        grouped_log: dict[str, float] = {}
        for fname, val in zip(ALL_MODEL_FEATURES, sv):
            grp = feature_to_shap_group(fname)
            grouped_log[grp] = grouped_log.get(grp, 0.0) + float(val)

        # Include macro-temporal base model contribution cleanly (suburb location tier + RBA macro trend)
        base_log = float(self.bundle.get("base_log_price", pred_log))
        if hasattr(self.model, "trend_model_") and self.model.trend_model_ is not None:
            trend_pred = float(self.model.trend_model_.predict(self.model._build_macro_matrix(X_row))[0])
            # Split macro trend deviation from national mean between Suburb Tier & RBA/Time Macro
            sub_delta = float(X_row["log_suburb_median"].iloc[0]) - base_log
            macro_delta = (trend_pred - base_log) - sub_delta
            grouped_log["Suburb & Location Tier"] = grouped_log.get("Suburb & Location Tier", 0.0) + sub_delta
            grouped_log["RBA Interest Rate & Macro"] = grouped_log.get("RBA Interest Rate & Macro", 0.0) + macro_delta
            expected_val = base_log
        else:
            expected_val = float(np.asarray(self.explainer.expected_value).reshape(-1)[0])

        base_aud = float(np.exp(expected_val))
        total_log_delta = sum(grouped_log.values())
        total_aud_delta = pred_aud - base_aud
        scale = (total_aud_delta / total_log_delta) if abs(total_log_delta) > 1e-6 else pred_aud

        items = [
            {
                "group": grp,
                "impact_aud": int(round(log_val * scale / 500.0) * 500),
                "impact_pct": round((np.exp(log_val) - 1.0) * 100.0, 1),
            }
            for grp, log_val in grouped_log.items()
        ]
        items.sort(key=lambda d: abs(d["impact_aud"]), reverse=True)
        return [{"group": "National Baseline", "impact_aud": int(round(base_aud / 1000.0) * 1000), "impact_pct": 0.0}] + items

    def _find_comparables(self, sub: dict[str, Any], payload: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
        if self.sales_df.empty:
            return []
        ptype = payload.get("property_type", "House")
        beds = int(payload.get("bedrooms", 3))
        cand = self.sales_df[(self.sales_df["suburb"] == sub["suburb"]) & (self.sales_df["property_type"] == ptype)].copy()
        if cand.empty:
            cand = self.sales_df[self.sales_df["state"] == sub["state"]].copy()
        cand["bed_diff"] = (cand["bedrooms"] - beds).abs()
        cand = cand.sort_values(["sale_year", "sale_month", "bed_diff"], ascending=[False, False, True]).head(limit)
        return [
            {
                "sale_date": str(r["sale_date"]),
                "suburb": str(r["suburb"]),
                "state": str(r["state"]),
                "postcode": str(r["postcode"]),
                "property_type": str(r["property_type"]),
                "bedrooms": int(r["bedrooms"]),
                "bathrooms": int(r["bathrooms"]),
                "car_spaces": int(r["car_spaces"]),
                "land_sqm": float(r["land_sqm"]),
                "sold_price": int(r["sold_price"]),
                "rba_cash_rate": float(r["rba_cash_rate"]),
            }
            for _, r in cand.iterrows()
        ]

    def predict(
        self,
        payload: dict[str, Any],
        image_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Run full multimodal property valuation, SHAP breakdown & RBA rate sensitivity curve."""
        sub = self.resolve_suburb(
            suburb=payload.get("suburb"),
            postcode=payload.get("postcode"),
            state=payload.get("state"),
            lat=payload.get("lat"),
            lon=payload.get("lon"),
        )
        visual: VisualAssessment | None = DEFAULT_ENCODER.encode_bytes(image_bytes) if image_bytes else None

        X_row = self._build_feature_row(sub, payload, visual)
        pred_log = float(self.model.predict(X_row)[0])
        pred_aud = int(round(np.exp(pred_log) / 1000.0) * 1000)
        low_aud = int(round(np.exp(pred_log - self.conformal_q_log) / 1000.0) * 1000)
        high_aud = int(round(np.exp(pred_log + self.conformal_q_log) / 1000.0) * 1000)

        # Compute explicit visual dollar adjustment by comparing against neutral condition (score=62)
        visual_delta_aud = 0
        if visual is not None:
            neutral_row = self._build_feature_row(sub, {**payload, "visual_condition_score": 62.0}, visual=None)
            neutral_aud = float(np.exp(self.model.predict(neutral_row)[0]))
            visual_delta_aud = int(round((pred_aud - neutral_aud) / 1000.0) * 1000)

        # RBA What-If Sensitivity Curve (1.50% to 5.75% cash rate)
        rba_curve = []
        active_cash = float(payload.get("rba_cash_rate", self.latest_rba["cash_rate"]))
        for rate in (1.50, 2.25, 2.75, 3.35, 3.85, 4.35, 5.00, 5.75):
            X_sim = self._build_feature_row(sub, {**payload, "rba_cash_rate_lag6m": rate}, visual, rba_cash_rate_override=rate)
            sim_aud = int(round(np.exp(self.model.predict(X_sim)[0]) / 1000.0) * 1000)
            rba_curve.append(
                {
                    "rba_cash_rate": rate,
                    "mortgage_rate": round(rate + 4.10, 2),
                    "predicted_price_aud": sim_aud,
                    "monthly_repayment_aud": _monthly_mortgage_aud(sim_aud, rate + 4.10),
                }
            )

        floor_sqm = max(float(payload.get("floor_sqm", 180.0)), 35.0)
        est_yield_pct = round(3.2 + (0.9 if sub["state"] in ("WA", "QLD", "SA", "NT") else 0.0) + (0.6 if payload.get("property_type") == "Apartment" else 0.0), 2)
        est_weekly_rent = int(round((pred_aud * (est_yield_pct / 100.0)) / 52.0 / 10.0) * 10)

        active_mortgage = round(active_cash + 4.10, 2)
        regime = _market_regime(sub["buyer_demand_idx"], sub["seller_supply_idx"], sub["days_on_market"])

        return {
            "address": payload.get("address") or (sub["sample_addresses"][0] if sub.get("sample_addresses") else f"{sub['suburb']} {sub['state']} {sub['postcode']}"),
            "location": {
                "suburb": sub["suburb"],
                "postcode": sub["postcode"],
                "state": sub["state"],
                "city": sub["city"],
                "lat": float(payload.get("lat") or sub["lat"]),
                "lon": float(payload.get("lon") or sub["lon"]),
                "cbd_km": sub["cbd_km"],
                "coast_km": sub["coast_km"],
                "seifa_score": sub["seifa_score"],
            },
            "valuation": {
                "predicted_price_aud": pred_aud,
                "interval_90_low_aud": low_aud,
                "interval_90_high_aud": high_aud,
                "price_per_sqm_aud": int(round(pred_aud / floor_sqm)),
                "est_weekly_rent_aud": est_weekly_rent,
                "est_gross_yield_pct": est_yield_pct,
                "est_monthly_mortgage_aud": _monthly_mortgage_aud(pred_aud, active_mortgage),
                "active_rba_cash_rate": active_cash,
                "active_mortgage_rate": active_mortgage,
                "model_used": self.best_model_name,
                "holdout_mape_pct": self.metrics["holdout_winner"]["mape_pct"],
            },
            "visual_analysis": (
                {**visual.to_dict(), "visual_value_impact_aud": visual_delta_aud}
                if visual is not None
                else None
            ),
            "suburb_behaviour": {
                "buyer_demand_idx": sub["buyer_demand_idx"],
                "seller_supply_idx": sub["seller_supply_idx"],
                "demand_supply_ratio": round(sub["buyer_demand_idx"] / max(sub["seller_supply_idx"], 1), 2),
                "days_on_market": sub["days_on_market"],
                "clearance_rate_pct": round(sub["clearance_rate"] * 100.0, 1),
                "vendor_discount_pct": sub["vendor_discount_pct"],
                "annual_growth_pct": sub["annual_growth_pct"],
                "market_regime": regime,
            },
            "shap_waterfall": self._compute_shap_waterfall(X_row, pred_log),
            "rba_sensitivity_curve": rba_curve,
            "comparable_sales": self._find_comparables(sub, payload),
        }


@lru_cache(maxsize=1)
def get_engine() -> ValuationEngine:
    return ValuationEngine()
