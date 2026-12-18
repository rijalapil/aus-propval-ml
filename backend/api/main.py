"""FastAPI production server for AusPropVal AI (Multimodal Australian Real Estate ML)."""

from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.api.schemas import PredictRequest
from backend.ml.address_intel import (
    STATE_NAME_TO_CODE,
    enrich_address_live,
    estimate_cbd_and_coast_km,
    state_from_postcode_or_coords,
)
from backend.ml.predictor import get_engine

app = FastAPI(
    title="AusPropVal AI — Australian Multimodal Property Valuation API",
    version="1.0.0",
    description=(
        "Supervised multimodal ML valuation engine covering all 8 Australian states & territories, "
        "official RBA interest-rate elasticity, suburb buyer/seller behaviour, house-photo vision "
        "scoring, 90% Split Conformal prediction bands, and exact TreeSHAP dollar explanations."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "model": eng.best_model_name,
        "states_covered": 8,
        "suburbs_indexed": len(eng.suburbs),
        "latest_rba_cash_rate": float(eng.latest_rba["cash_rate"]),
    }


@app.get("/api/suburbs")
def list_suburbs(state: str | None = Query(default=None)) -> dict[str, Any]:
    eng = get_engine()
    items = eng.suburbs
    if state:
        st = state.strip().upper()
        items = [s for s in items if s["state"] == st]
    return {"count": len(items), "suburbs": items}


@app.get("/api/address/search")
async def search_australian_address(q: str = Query(..., min_length=2)) -> dict[str, Any]:
    """Autocomplete ANY real Australian street address via live OpenStreetMap Nominatim + curated index."""
    eng = get_engine()
    ql = q.strip().lower()
    matches: list[dict[str, Any]] = []

    # 1. Live OpenStreetMap Nominatim search across ALL addresses in Australia first!
    try:
        async with httpx.AsyncClient(timeout=4.5) as client:
            resp = await client.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": f"{q}, Australia",
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "countrycodes": "au",
                    "limit": 6,
                },
                headers={"User-Agent": "AusPropValAI/2.0"},
            )
            if resp.status_code == 200:
                for item in resp.json():
                    addr = item.get("address", {})
                    lat_v, lon_v = float(item["lat"]), float(item["lon"])
                    pc = str(addr.get("postcode", ""))
                    st_code = STATE_NAME_TO_CODE.get(
                        addr.get("state", ""), state_from_postcode_or_coords(pc, lat_v, lon_v)
                    )
                    sub_name = (
                        addr.get("suburb")
                        or addr.get("town")
                        or addr.get("village")
                        or addr.get("city_district")
                        or addr.get("city")
                        or q
                    )
                    matches.append(
                        {
                            "label": item.get("display_name", q).replace(", Australia", ""),
                            "suburb": sub_name,
                            "postcode": pc,
                            "state": st_code,
                            "city": addr.get("city") or sub_name,
                            "lat": lat_v,
                            "lon": lon_v,
                            "source": "nominatim_au",
                        }
                    )
    except Exception:
        pass

    # 2. Supplement with instant curated real addresses across all 8 states
    for sub in eng.suburbs:
        if (
            ql in sub["suburb"].lower()
            or ql in sub["postcode"]
            or ql in sub["city"].lower()
            or ql in sub["state"].lower()
            or any(ql in a.lower() for a in sub.get("sample_addresses", []))
        ):
            for addr in sub.get("sample_addresses", [])[:2]:
                if not any(m["label"].lower() == addr.lower() for m in matches):
                    matches.append(
                        {
                            "label": addr,
                            "suburb": sub["suburb"],
                            "postcode": sub["postcode"],
                            "state": sub["state"],
                            "city": sub["city"],
                            "lat": sub["lat"],
                            "lon": sub["lon"],
                            "source": "curated",
                        }
                    )
        if len(matches) >= 8:
            break

    return {"query": q, "results": matches[:8]}


@app.get("/api/address/enrich")
async def enrich_australian_address(
    lat: float = Query(...),
    lon: float = Query(...),
    suburb: str = Query(default=""),
    postcode: str = Query(default=""),
    state: str = Query(default=""),
) -> dict[str, Any]:
    """Auto-discover nearest schools, public transport, parks, shops & smart lot profile for ANY AU address."""
    eng = get_engine()
    st_code = state.strip().upper() if state else state_from_postcode_or_coords(postcode, lat, lon)
    sub_profile = eng.resolve_suburb(suburb=suburb or None, postcode=postcode or None, state=st_code, lat=lat, lon=lon)
    cbd_km, coast_km = estimate_cbd_and_coast_km(lat, lon, st_code)
    enriched = await enrich_address_live(
        lat=lat,
        lon=lon,
        state=st_code,
        cbd_km=cbd_km,
        coast_km=coast_km,
        seifa_score=int(sub_profile["seifa_score"]),
    )
    return {
        "suburb_profile": sub_profile,
        **enriched,
    }


@app.get("/api/rba-history")
def rba_history() -> dict[str, Any]:
    eng = get_engine()
    records = eng.rba_df[["date", "cash_rate", "mortgage_rate", "cpi_yoy", "housing_credit_yoy"]].to_dict(
        orient="records"
    )
    return {"latest": records[-1], "history": records}


@app.get("/api/model-metrics")
def model_metrics() -> dict[str, Any]:
    eng = get_engine()
    return eng.metrics


@app.post("/api/predict")
def predict_json(req: PredictRequest) -> dict[str, Any]:
    """Predict Australian property value from tabular + RBA + suburb features (JSON)."""
    eng = get_engine()
    return eng.predict(req.model_dump(exclude_none=True), image_bytes=None)


@app.post("/api/predict-with-image")
async def predict_multimodal(
    payload: str = Form(..., description="JSON-encoded PredictRequest"),
    image: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    """Multimodal valuation endpoint accepting property JSON + uploaded house photo (JPG/PNG/WebP)."""
    try:
        parsed = PredictRequest(**json.loads(payload))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid property payload: {exc}") from exc

    img_bytes: bytes | None = None
    if image is not None:
        img_bytes = await image.read()
        if len(img_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 10MB limit.")

    eng = get_engine()
    try:
        return eng.predict(parsed.model_dump(exclude_none=True), image_bytes=img_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image or valuation error: {exc}") from exc
