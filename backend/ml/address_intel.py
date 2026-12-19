"""All-Australia Address Intelligence: fuzzy multi-provider geocoding, urban-ring IDW pricing & live OSM amenities."""

from __future__ import annotations

import math
import re
from typing import Any

import httpx
import numpy as np

# All 8 Australian State & Territory Capital CBDs + realistic 2026 metro median house baselines
AU_CAPITALS: dict[str, tuple[float, float, str, float]] = {
    "NSW": (-33.8688, 151.2093, "Sydney", 1420000.0),
    "VIC": (-37.8136, 144.9631, "Melbourne", 910000.0),
    "QLD": (-27.4698, 153.0251, "Brisbane", 930000.0),
    "WA": (-31.9505, 115.8605, "Perth", 815000.0),
    "SA": (-34.9285, 138.6007, "Adelaide", 825000.0),
    "TAS": (-42.8821, 147.3272, "Hobart", 695000.0),
    "ACT": (-35.2809, 149.1300, "Canberra", 950000.0),
    "NT": (-12.4634, 130.8456, "Darwin", 590000.0),
}

STATE_OUTER_RING_MEDIAN: dict[str, float] = {
    "NSW": 1050000.0,
    "VIC": 710000.0,
    "QLD": 780000.0,
    "WA": 690000.0,
    "SA": 695000.0,
    "TAS": 585000.0,
    "ACT": 860000.0,
    "NT": 530000.0,
}

AU_COAST_ANCHORS: tuple[tuple[float, float], ...] = (
    (-33.89, 151.28), (-32.93, 151.78), (-34.43, 150.90), (-28.64, 153.61),
    (-28.02, 153.43), (-27.40, 153.16), (-26.65, 153.10), (-21.14, 149.20),
    (-19.25, 146.82), (-16.92, 145.78), (-37.90, 144.99), (-38.15, 144.36),
    (-38.34, 144.75), (-37.85, 144.90), (-34.98, 138.51), (-34.84, 138.48),
    (-31.99, 115.75), (-32.06, 115.74), (-31.75, 115.72), (-32.53, 115.72),
    (-33.33, 115.63), (-42.89, 147.34), (-41.18, 146.36), (-12.43, 130.83),
    (-35.72, 150.18), (-36.89, 149.90), (-38.38, 142.48), (-23.13, 150.74),
)

STATE_NAME_TO_CODE: dict[str, str] = {
    "New South Wales": "NSW",
    "Victoria": "VIC",
    "Queensland": "QLD",
    "Western Australia": "WA",
    "South Australia": "SA",
    "Tasmania": "TAS",
    "Australian Capital Territory": "ACT",
    "Northern Territory": "NT",
}

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

# Bounding box covering all of mainland Australia & Tasmania
AU_BBOX = (112.0, -44.2, 154.5, -10.0)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def is_in_australia(lat: float, lon: float) -> bool:
    return AU_BBOX[1] <= lat <= AU_BBOX[3] and AU_BBOX[0] <= lon <= AU_BBOX[2]


def state_from_postcode_or_coords(postcode: str | None, lat: float | None, lon: float | None) -> str:
    if postcode:
        p = str(postcode).strip()
        if p.isdigit() and len(p) == 4:
            n = int(p)
            if 800 <= n <= 999:
                return "NT"
            if (2600 <= n <= 2618) or (2900 <= n <= 2920):
                return "ACT"
            if 1000 <= n <= 2999:
                return "NSW"
            if 3000 <= n <= 3999:
                return "VIC"
            if 4000 <= n <= 4999:
                return "QLD"
            if 5000 <= n <= 5999:
                return "SA"
            if 6000 <= n <= 6999:
                return "WA"
            if 7000 <= n <= 7999:
                return "TAS"
    if lat is not None and lon is not None:
        return min(
            AU_CAPITALS.keys(),
            key=lambda st: haversine_km(lat, lon, AU_CAPITALS[st][0], AU_CAPITALS[st][1]),
        )
    return "NSW"


def normalize_au_address_query(raw_query: str) -> tuple[str, bool]:
    """Strip unit/apartment prefixes (e.g. '12/45 Queen St' or 'Unit 3, 20 High St') for clean geocoding.

    Returns (cleaned_query, is_unit_address).
    """
    q = raw_query.strip()
    is_unit = False

    # Match "Unit 4, 22 High St..." or "Apt 12 45 Queen St..."
    m_unit = re.match(r"^(?:unit|apt|apartment|flat|suite|lot)\s+[a-z0-9\-]+[,\s]+(.+)$", q, flags=re.IGNORECASE)
    if m_unit:
        is_unit = True
        q = m_unit.group(1).strip()

    # Match "12/45 Queen St..." -> "45 Queen St..."
    m_slash = re.match(r"^[a-z0-9]+\s*/\s*(\d+[a-z]?\s+.+)$", q, flags=re.IGNORECASE)
    if m_slash:
        is_unit = True
        q = m_slash.group(1).strip()

    return q, is_unit


def extract_suburb_fallback_query(raw_query: str) -> str | None:
    """Extract suburb/state/postcode tail from any free-text Australian street address."""
    q = raw_query.strip()
    if "," in q:
        tail = q.split(",", 1)[1].strip()
        if len(tail) >= 3:
            return tail
    m = re.search(
        r"\b(?:st|street|rd|road|ave|avenue|dr|drive|ct|court|cl|close|pl|place|ln|lane|tce|terrace|blvd|boulevard|pde|parade|cres|crescent|way|hwy|highway|cir|circuit|gr|grove|cct)\b[\s,]+(.+)$",
        q,
        flags=re.IGNORECASE,
    )
    if m and len(m.group(1).strip()) >= 3:
        return m.group(1).strip()
    tokens = q.split()
    if len(tokens) >= 3:
        return " ".join(tokens[-2:])
    return None


def _extract_hint_suburb(tail: str) -> str | None:
    """Extract clean suburb words from a tail like 'wollert vic 3750' -> 'Wollert'."""
    cleaned = re.sub(r"\b(nsw|vic|qld|wa|sa|tas|act|nt|australia|\d{4})\b", "", tail, flags=re.IGNORECASE)
    cleaned = re.sub(r"[,]+", " ", cleaned).strip()
    return cleaned.title() if len(cleaned) >= 2 else None


def _extract_hint_state_and_postcode(raw_query: str) -> tuple[str | None, str | None]:
    """Extract explicit Australian state code (taking last match) and 4-digit postcode if present."""
    state_matches = re.findall(r"\b(nsw|vic|qld|wa|sa|tas|act|nt)\b", raw_query, flags=re.IGNORECASE)
    hint_state = state_matches[-1].upper() if state_matches else None

    pc_matches = re.findall(r"\b(\d{4})\b", raw_query)
    hint_pc = pc_matches[-1] if pc_matches else None
    if not hint_state and hint_pc:
        hint_state = state_from_postcode_or_coords(hint_pc, None, None)
    return hint_state, hint_pc


async def geocode_australian_query(q: str) -> list[dict[str, Any]]:
    """Multi-provider, typo-tolerant geocoder covering ALL real addresses in Australia.

    Stage 1: Live OpenStreetMap Nominatim exact address search (with unit-prefix stripping).
    Stage 2: Live Photon OSM fuzzy search (handles street spelling typos like 'simmantal' -> 'Simmental').
    Stage 3: Suburb/postcode tail lookup (handles brand-new housing estate streets not yet mapped in OSM).
    """
    cleaned_q, is_unit = normalize_au_address_query(q)
    hint_state, hint_pc = _extract_hint_state_and_postcode(cleaned_q)
    tail_for_hint = extract_suburb_fallback_query(cleaned_q)
    hint_suburb = _extract_hint_suburb(tail_for_hint) if tail_for_hint else None
    results: list[dict[str, Any]] = []

    async def _query_nominatim(search_text: str, limit: int = 6) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=4.5) as client:
                resp = await client.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={
                        "q": f"{search_text}, Australia",
                        "format": "jsonv2",
                        "addressdetails": 1,
                        "countrycodes": "au",
                        "limit": limit,
                    },
                    headers={"User-Agent": "AusPropValAI/2.2"},
                )
                if resp.status_code == 200:
                    return resp.json()
        except Exception:
            pass
        return []

    async def _query_photon_fuzzy(search_text: str, limit: int = 6) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=4.5) as client:
                resp = await client.get(
                    "https://photon.komoot.io/api/",
                    params={
                        "q": f"{search_text} Australia",
                        "limit": limit,
                        "bbox": f"{AU_BBOX[0]},{AU_BBOX[1]},{AU_BBOX[2]},{AU_BBOX[3]}",
                    },
                    headers={"User-Agent": "AusPropValAI/2.2"},
                )
                if resp.status_code == 200:
                    return resp.json().get("features", [])
        except Exception:
            pass
        return []

    def _parse_nominatim(item: dict[str, Any], src: str = "nominatim_au") -> dict[str, Any] | None:
        lat_v, lon_v = float(item["lat"]), float(item["lon"])
        if not is_in_australia(lat_v, lon_v):
            return None
        addr = item.get("address", {})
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
            or cleaned_q
        )
        return {
            "label": item.get("display_name", q).replace(", Australia", ""),
            "suburb": sub_name,
            "postcode": pc,
            "state": st_code,
            "city": addr.get("city") or sub_name,
            "lat": lat_v,
            "lon": lon_v,
            "is_unit": is_unit,
            "source": src,
        }

    def _parse_photon(feat: dict[str, Any]) -> dict[str, Any] | None:
        coords = feat.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            return None
        lon_v, lat_v = float(coords[0]), float(coords[1])
        if not is_in_australia(lat_v, lon_v):
            return None
        props = feat.get("properties", {})
        if props.get("countrycode") and str(props["countrycode"]).upper() != "AU":
            return None
        pc = str(props.get("postcode", ""))
        st_code = STATE_NAME_TO_CODE.get(
            props.get("state", ""), state_from_postcode_or_coords(pc, lat_v, lon_v)
        )
        sub_name = props.get("district") or props.get("locality") or props.get("city") or props.get("name") or cleaned_q
        parts = [
            f"{props.get('housenumber', '')} {props.get('street', '')}".strip() or props.get("name", ""),
            sub_name,
            f"{st_code} {pc}".strip(),
        ]
        label = ", ".join(p for p in parts if p)
        return {
            "label": label,
            "suburb": sub_name,
            "postcode": pc,
            "state": st_code,
            "city": props.get("city") or sub_name,
            "lat": lat_v,
            "lon": lon_v,
            "is_unit": is_unit,
            "source": "photon_fuzzy_au",
        }

    def _matches_hints(parsed: dict[str, Any], require_suburb: bool = False) -> bool:
        if hint_state and parsed["state"] != hint_state:
            return False
        if require_suburb and hint_suburb:
            h_low = hint_suburb.lower()
            haystack = f"{parsed['suburb']} {parsed['city']} {parsed['label']}".lower()
            if h_low not in haystack:
                return False
        return True

    # Stage 1: Exact Nominatim lookup
    for item in await _query_nominatim(cleaned_q, limit=6):
        parsed = _parse_nominatim(item, src="nominatim_au")
        if parsed and _matches_hints(parsed, require_suburb=False):
            results.append(parsed)

    # Stage 2: Fuzzy Photon lookup (catches street typos like 'simmantal' or rate-limited Nominatim!)
    if len(results) < 3:
        for feat in await _query_photon_fuzzy(cleaned_q, limit=6):
            parsed = _parse_photon(feat)
            if (
                parsed
                and _matches_hints(parsed, require_suburb=bool(hint_suburb))
                and not any(
                    abs(r["lat"] - parsed["lat"]) < 0.0005 and abs(r["lon"] - parsed["lon"]) < 0.0005
                    for r in results
                )
            ):
                results.append(parsed)

    # Stage 3: Suburb/postcode tail fallback (preserves user's street + explicit suburb name!)
    if not results:
        tail = tail_for_hint
        if tail and tail.lower() != cleaned_q.lower():
            tail_hits = await _query_nominatim(tail, limit=5)
            for item in tail_hits:
                parsed = _parse_nominatim(item, src="suburb_fallback_au")
                if parsed and _matches_hints(parsed, require_suburb=False):
                    if hint_suburb:
                        parsed["suburb"] = hint_suburb
                    street_part = q.split(",")[0].strip().title()
                    pc_suffix = f" {parsed['postcode']}" if parsed["postcode"] else ""
                    parsed["label"] = f"{street_part}, {parsed['suburb']} {parsed['state']}{pc_suffix}"
                    results.append(parsed)
            if not results:
                for feat in await _query_photon_fuzzy(tail, limit=5):
                    parsed = _parse_photon(feat)
                    if parsed and _matches_hints(parsed, require_suburb=False):
                        if hint_suburb:
                            parsed["suburb"] = hint_suburb
                        street_part = q.split(",")[0].strip().title()
                        pc_suffix = f" {parsed['postcode']}" if parsed["postcode"] else ""
                        parsed["label"] = f"{street_part}, {parsed['suburb']} {parsed['state']}{pc_suffix}"
                        parsed["source"] = "suburb_fallback_au"
                        results.append(parsed)

    # Rank candidates so exact suburb/postcode matches always float to #1
    if results and (hint_suburb or hint_pc):
        def _rank_key(r: dict[str, Any]) -> tuple[int, int, int]:
            pc_match = 1 if (hint_pc and r.get("postcode") == hint_pc) else 0
            sub_match = 0
            if hint_suburb:
                h = hint_suburb.lower()
                if r.get("suburb", "").lower() == h:
                    sub_match = 2
                elif h in f"{r.get('suburb', '')} {r.get('city', '')}".lower():
                    sub_match = 1
            src_prio = 2 if r.get("source") == "nominatim_au" else (1 if r.get("source") == "photon_fuzzy_au" else 0)
            return (pc_match, sub_match, src_prio)

        results.sort(key=_rank_key, reverse=True)

    return results[:8]


def estimate_cbd_and_coast_km(lat: float, lon: float, state: str) -> tuple[float, float]:
    cap_lat, cap_lon, _, _ = AU_CAPITALS.get(state, AU_CAPITALS["NSW"])
    cbd_km = round(haversine_km(lat, lon, cap_lat, cap_lon), 1)
    coast_km = round(min(haversine_km(lat, lon, clat, clon) for clat, clon in AU_COAST_ANCHORS), 1)
    return cbd_km, coast_km


def synthesize_suburb_profile(
    lat: float,
    lon: float,
    suburb: str,
    postcode: str,
    state: str,
    known_suburbs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Interpolate realistic Australian suburb market profile for ANY address nationwide."""
    for s in known_suburbs:
        if suburb and s["suburb"].lower() == suburb.lower() and s["state"] == state:
            return s
    for s in known_suburbs:
        if postcode and s["postcode"] == postcode:
            return s

    cbd_km, coast_km = estimate_cbd_and_coast_km(lat, lon, state)
    same_state = [s for s in known_suburbs if s["state"] == state] or known_suburbs

    ring_matches = [s for s in same_state if abs(float(s["cbd_km"]) - cbd_km) <= 14.0]
    pool = ring_matches if ring_matches else same_state

    ranked = sorted(pool, key=lambda s: haversine_km(lat, lon, s["lat"], s["lon"]))[:3]
    dists = np.array([max(haversine_km(lat, lon, s["lat"], s["lon"]), 0.5) for s in ranked], dtype=np.float64)
    nearest_km = float(dists[0])
    weights = 1.0 / np.power(dists, 3.5)
    weights /= weights.sum()

    def _wavg(key: str) -> float:
        return float(np.sum([w * float(s[key]) for w, s in zip(weights, ranked)]))

    raw_house = _wavg("median_house")
    raw_unit = _wavg("median_unit")

    if nearest_km > 20.0:
        outer_base = STATE_OUTER_RING_MEDIAN.get(state, 720_000.0)
        dist_factor = float(
            np.clip(1.05 * np.exp(-0.005 * max(cbd_km - 25.0, 0.0)) + (0.12 if coast_km < 3.0 else 0.0), 0.58, 1.20)
        )
        med_house = round((0.40 * raw_house + 0.60 * outer_base * dist_factor) / 5000.0) * 5000.0
        med_unit = round((0.40 * raw_unit + 0.60 * outer_base * 0.64 * dist_factor) / 5000.0) * 5000.0
    else:
        med_house = round(raw_house / 5000.0) * 5000.0
        med_unit = round(raw_unit / 5000.0) * 5000.0

    return {
        "suburb": suburb or f"Postcode {postcode}",
        "postcode": postcode or "3000",
        "state": state,
        "city": AU_CAPITALS.get(state, AU_CAPITALS["NSW"])[2],
        "lat": lat,
        "lon": lon,
        "cbd_km": cbd_km,
        "coast_km": coast_km,
        "seifa_score": int(round(_wavg("seifa_score"))),
        "median_house": int(max(340_000, med_house)),
        "median_unit": int(max(240_000, med_unit)),
        "buyer_demand_idx": int(round(_wavg("buyer_demand_idx"))),
        "seller_supply_idx": int(round(_wavg("seller_supply_idx"))),
        "days_on_market": int(round(_wavg("days_on_market"))),
        "clearance_rate": round(_wavg("clearance_rate"), 2),
        "vendor_discount_pct": round(_wavg("vendor_discount_pct"), 1),
        "annual_growth_pct": round(_wavg("annual_growth_pct"), 1),
        "sample_addresses": [f"{suburb} {state} {postcode}".strip()],
        "interpolated": True,
    }


async def enrich_address_live(
    lat: float,
    lon: float,
    state: str,
    cbd_km: float,
    coast_km: float,
    seifa_score: int,
    is_unit: bool = False,
) -> dict[str, Any]:
    """Query live OpenStreetMap Overpass around ANY Australian address for real nearby amenities."""
    nearest: dict[str, dict[str, Any]] = {}
    source = "geospatial_model"

    query = f"""
    [out:json][timeout:6];
    (
      nwr(around:2500,{lat},{lon})["amenity"="school"];
      node(around:2500,{lat},{lon})["railway"="station"];
      node(around:1800,{lat},{lon})["highway"="bus_stop"];
      nwr(around:2000,{lat},{lon})["leisure"="park"];
      nwr(around:2500,{lat},{lon})["shop"~"^(supermarket|convenience|bakery|cafe)$"];
      nwr(around:2500,{lat},{lon})["amenity"="cafe"];
    );
    out center 120;
    """

    for url in OVERPASS_URLS:
        try:
            async with httpx.AsyncClient(timeout=5.5) as client:
                resp = await client.post(
                    url,
                    data={"data": query},
                    headers={"User-Agent": "AusPropValAI/2.2"},
                )
                if resp.status_code != 200:
                    continue
                elements = resp.json().get("elements", [])
                source = "openstreetmap_live"
                for el in elements:
                    tags = el.get("tags", {})
                    elat = el.get("lat") or el.get("center", {}).get("lat")
                    elon = el.get("lon") or el.get("center", {}).get("lon")
                    if elat is None or elon is None:
                        continue
                    dist = round(haversine_km(lat, lon, float(elat), float(elon)), 2)

                    cat = None
                    default_name = "Local Amenity"
                    if tags.get("amenity") == "school":
                        cat = "school"
                        default_name = f"Local {state} School"
                    elif tags.get("railway") == "station":
                        cat = "transit"
                        default_name = "Local Train Station"
                    elif tags.get("highway") == "bus_stop":
                        cat = "transit"
                        default_name = "Local Bus Stop"
                    elif tags.get("leisure") == "park":
                        cat = "park"
                        default_name = "Neighbourhood Park"
                    elif tags.get("shop") or tags.get("amenity") == "cafe":
                        cat = "amenity"
                        default_name = (tags.get("shop") or "Local Cafe").replace("_", " ").title()

                    name = tags.get("name") or default_name
                    if cat and (cat not in nearest or dist < nearest[cat]["distance_km"]):
                        nearest[cat] = {"name": name, "distance_km": dist}
                break
        except Exception:
            continue

    school_km = nearest.get("school", {}).get("distance_km", round(min(2.8, max(0.35, 0.55 + cbd_km * 0.025)), 2))
    transit_km = nearest.get("transit", {}).get("distance_km", round(min(3.5, max(0.25, 0.40 + cbd_km * 0.035)), 2))
    park_km = nearest.get("park", {}).get("distance_km", round(min(1.8, max(0.20, 0.35 + cbd_km * 0.015)), 2))
    amenity_km = nearest.get("amenity", {}).get("distance_km", round(min(2.4, max(0.20, 0.45 + cbd_km * 0.022)), 2))

    walkability = int(
        np.clip(
            100.0 - transit_km * 14.0 - amenity_km * 16.0 - school_km * 8.0 - park_km * 10.0,
            24,
            98,
        )
    )

    if is_unit:
        prop_type, beds, baths, cars, land_sqm, floor_sqm, frontage_m, built_year = (
            "Apartment", 2, 2, 1, 0.0, 88.0, 0.0, 2016
        )
    elif cbd_km < 3.5:
        prop_type, beds, baths, cars, land_sqm, floor_sqm, frontage_m, built_year = (
            "Townhouse", 3, 2, 1, 210.0, 155.0, 7.5, 1998
        )
    elif cbd_km < 16.0:
        prop_type, beds, baths, cars, land_sqm, floor_sqm, frontage_m, built_year = (
            "House", 3, 2, 2, 480.0, 185.0, 14.5, 1996
        )
    else:
        prop_type, beds, baths, cars, land_sqm, floor_sqm, frontage_m, built_year = (
            "House", 4, 2, 2, 400.0, 195.0, 12.5, 2018
        )

    school_rating = round(float(np.clip(6.2 + (seifa_score - 1000) / 48.0, 4.5, 9.6)), 1)

    return {
        "source": source,
        "suggested_property": {
            "property_type": prop_type,
            "bedrooms": beds,
            "bathrooms": baths,
            "car_spaces": cars,
            "land_sqm": land_sqm,
            "floor_sqm": floor_sqm,
            "frontage_m": frontage_m,
            "built_year": built_year,
            "school_rating": school_rating,
            "station_km": transit_km,
            "school_km": school_km,
            "park_km": park_km,
            "amenity_km": amenity_km,
            "walkability_score": walkability,
        },
        "nearby_highlights": {
            "nearest_school": nearest.get("school", {"name": f"Local {state} State School", "distance_km": school_km}),
            "nearest_transit": nearest.get("transit", {"name": "Nearest Bus / Train Stop", "distance_km": transit_km}),
            "nearest_park": nearest.get("park", {"name": "Local Neighbourhood Reserve", "distance_km": park_km}),
            "nearest_amenity": nearest.get("amenity", {"name": "Local Village Shops & Cafes", "distance_km": amenity_km}),
        },
        "cbd_km": cbd_km,
        "coast_km": coast_km,
        "walkability_score": walkability,
    }
