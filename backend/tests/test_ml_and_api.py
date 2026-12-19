"""Automated tests for AusPropVal AI ML pipeline, vision encoder, conformal bands & FastAPI."""

from __future__ import annotations

import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from backend.api.main import app
from backend.ml.address_intel import (
    _extract_hint_state_and_postcode,
    _extract_hint_suburb,
    extract_suburb_fallback_query,
    normalize_au_address_query,
    state_from_postcode_or_coords,
)
from backend.ml.predictor import get_engine
from backend.ml.vision import DEFAULT_ENCODER

client = TestClient(app)


def _sample_house_png_bytes(bright: bool = True) -> bytes:
    """Create a deterministic RGB house-like test image."""
    img = Image.new("RGB", (256, 256), color=(225, 232, 240) if bright else (68, 60, 56))
    px = img.load()
    # Add green garden strip + crisp white architectural facade
    for y in range(180, 256):
        for x in range(256):
            px[x, y] = (72, 148, 82) if bright else (55, 65, 50)
    for y in range(90, 180):
        for x in range(50, 206):
            px[x, y] = (238, 240, 242) if bright else (95, 82, 74)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_vision_encoder_scores_and_embedding() -> None:
    bright_res = DEFAULT_ENCODER.encode_bytes(_sample_house_png_bytes(bright=True))
    dim_res = DEFAULT_ENCODER.encode_bytes(_sample_house_png_bytes(bright=False))

    assert len(bright_res.embedding) == 16
    assert 20.0 <= bright_res.overall_visual_score <= 100.0
    assert bright_res.overall_visual_score > dim_res.overall_visual_score


def test_ml_model_metrics_and_all_eight_states() -> None:
    eng = get_engine()
    m = eng.metrics
    assert m["dataset"]["states_covered"] == 8
    assert len(m["model_benchmark"]) == 5
    assert len(m["ablation_study"]) == 4
    assert m["holdout_winner"]["mape_pct"] < 12.0
    assert m["holdout_winner"]["r2"] > 0.90
    assert 80.0 <= m["conformal_90"]["empirical_holdout_coverage_pct"] <= 97.0


def test_api_health_suburbs_and_rba() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["states_covered"] == 8

    s = client.get("/api/suburbs")
    assert s.status_code == 200
    states = {item["state"] for item in s.json()["suburbs"]}
    assert states == {"NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"}

    rba = client.get("/api/rba-history")
    assert rba.status_code == 200
    assert len(rba.json()["history"]) >= 40


def test_api_predict_json_and_rba_elasticity() -> None:
    base_payload = {
        "address": "24 Elara Blvd, Marsden Park NSW 2765",
        "suburb": "Marsden Park",
        "postcode": "2765",
        "state": "NSW",
        "property_type": "House",
        "bedrooms": 4,
        "bathrooms": 2,
        "car_spaces": 2,
        "land_sqm": 450,
        "floor_sqm": 225,
        "rba_cash_rate": 3.35,
    }
    res = client.post("/api/predict", json=base_payload)
    assert res.status_code == 200
    body = res.json()

    val = body["valuation"]
    assert val["interval_90_low_aud"] < val["predicted_price_aud"] < val["interval_90_high_aud"]
    assert len(body["shap_waterfall"]) >= 5
    assert len(body["rba_sensitivity_curve"]) == 8
    assert len(body["comparable_sales"]) >= 3

    # Lower RBA rate must predict a higher valuation than a high RBA rate on the sensitivity curve
    low_rate_price = body["rba_sensitivity_curve"][0]["predicted_price_aud"]
    high_rate_price = body["rba_sensitivity_curve"][-1]["predicted_price_aud"]
    assert low_rate_price > high_rate_price


def test_api_multimodal_predict_with_house_image() -> None:
    payload = {
        "address": "62 Domain Rd, South Yarra VIC 3141",
        "suburb": "South Yarra",
        "postcode": "3141",
        "state": "VIC",
        "property_type": "House",
        "bedrooms": 4,
        "bathrooms": 3,
        "car_spaces": 2,
        "land_sqm": 420,
        "floor_sqm": 240,
        "renovated": True,
    }
    res = client.post(
        "/api/predict-with-image",
        data={"payload": json.dumps(payload)},
        files={"image": ("house.png", _sample_house_png_bytes(bright=True), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["visual_analysis"] is not None
    assert body["visual_analysis"]["overall_visual_score"] > 50.0
    assert "visual_value_impact_aud" in body["visual_analysis"]


def test_any_australian_address_interpolation_and_enrichment() -> None:
    # 1. Realistic check on small Wollert VIC 3750 house (must stay ~$560k-$790k, never $1.4M!)
    wollert = client.post(
        "/api/predict",
        json={
            "address": "36 Simmental St, Wollert VIC 3750",
            "suburb": "Wollert",
            "postcode": "3750",
            "state": "VIC",
            "lat": -37.5945,
            "lon": 145.0345,
            "property_type": "House",
            "bedrooms": 3,
            "bathrooms": 2,
            "car_spaces": 1,
            "land_sqm": 350,
            "frontage_m": 12.0,
            "floor_sqm": 160,
            "built_year": 2020,
            "renovated": False,
            "has_pool": False,
            "rba_cash_rate": 4.35,
        },
    )
    assert wollert.status_code == 200
    w_price = wollert.json()["valuation"]["predicted_price_aud"]
    assert 550_000 <= w_price <= 795_000, f"Wollert small house price unrealistic: ${w_price:,}"

    # 2. Truly unlisted regional town (Bendigo VIC 3550) must interpolate realistically via urban-ring IDW!
    enrich = client.get(
        "/api/address/enrich",
        params={"lat": -36.7570, "lon": 144.2794, "suburb": "Bendigo", "postcode": "3550", "state": "VIC"},
    )
    assert enrich.status_code == 200
    edata = enrich.json()
    assert edata["suburb_profile"]["state"] == "VIC"
    assert edata["suburb_profile"]["median_house"] < 850_000
    assert edata["suggested_property"]["frontage_m"] > 0
    assert 1900 <= edata["suggested_property"]["built_year"] <= 2026
    assert 10 <= edata["walkability_score"] <= 100

    val = client.post(
        "/api/predict",
        json={
            "address": "15 Pall Mall, Bendigo VIC 3550",
            "suburb": "Bendigo",
            "postcode": "3550",
            "state": "VIC",
            "lat": -36.7570,
            "lon": 144.2794,
            "property_type": "House",
            "bedrooms": 3,
            "bathrooms": 2,
            "car_spaces": 2,
            "land_sqm": 550,
            "frontage_m": 16.0,
            "floor_sqm": 180,
            "built_year": 2012,
        },
    )
    assert val.status_code == 200
    b_price = val.json()["valuation"]["predicted_price_aud"]
    assert 420_000 <= b_price <= 820_000, f"Bendigo regional house price unrealistic: ${b_price:,}"


def test_unit_address_normalization_suburb_hints_and_unit_enrichment() -> None:
    cleaned, is_unit = normalize_au_address_query("12/45 Queen St, Brisbane QLD")
    assert is_unit is True
    assert cleaned == "45 Queen St, Brisbane QLD"

    cleaned2, is_unit2 = normalize_au_address_query("Unit 4, 22 High St, Fremantle WA")
    assert is_unit2 is True
    assert cleaned2 == "22 High St, Fremantle WA"

    cleaned3, is_unit3 = normalize_au_address_query("36 Simmental St, Wollert VIC")
    assert is_unit3 is False
    assert cleaned3 == "36 Simmental St, Wollert VIC"

    assert extract_suburb_fallback_query("36 simmantal street, wollert vic") == "wollert vic"
    assert extract_suburb_fallback_query("15 Dean St Albury NSW") == "Albury NSW"
    assert _extract_hint_suburb("wollert vic 3750") == "Wollert"
    assert _extract_hint_suburb("Albury NSW") == "Albury"
    assert _extract_hint_state_and_postcode("22 Victoria St, Bunbury WA") == ("WA", None)
    assert _extract_hint_state_and_postcode("36 Simmental St, Wollert 3750") == ("VIC", "3750")

    # All 8 Australian postcode state bands
    assert state_from_postcode_or_coords("2000", None, None) == "NSW"
    assert state_from_postcode_or_coords("3750", None, None) == "VIC"
    assert state_from_postcode_or_coords("4000", None, None) == "QLD"
    assert state_from_postcode_or_coords("5000", None, None) == "SA"
    assert state_from_postcode_or_coords("6000", None, None) == "WA"
    assert state_from_postcode_or_coords("7000", None, None) == "TAS"
    assert state_from_postcode_or_coords("2601", None, None) == "ACT"
    assert state_from_postcode_or_coords("0800", None, None) == "NT"

    # Unit/apartment enrichment auto-sets Apartment + 0 land/frontage
    unit_enrich = client.get(
        "/api/address/enrich",
        params={
            "lat": -27.4698,
            "lon": 153.0251,
            "suburb": "Brisbane City",
            "postcode": "4000",
            "state": "QLD",
            "is_unit": "true",
        },
    )
    assert unit_enrich.status_code == 200
    sp = unit_enrich.json()["suggested_property"]
    assert sp["property_type"] == "Apartment"
    assert sp["land_sqm"] == 0.0
    assert sp["frontage_m"] == 0.0


