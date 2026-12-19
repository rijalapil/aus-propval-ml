export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export interface SuburbItem {
  suburb: string;
  postcode: string;
  state: "NSW" | "VIC" | "QLD" | "WA" | "SA" | "TAS" | "ACT" | "NT";
  city: string;
  lat: number;
  lon: number;
  cbd_km: number;
  coast_km: number;
  seifa_score: number;
  median_house: number;
  median_unit: number;
  buyer_demand_idx: number;
  seller_supply_idx: number;
  days_on_market: number;
  clearance_rate: number;
  vendor_discount_pct: number;
  annual_growth_pct: number;
  sample_addresses: string[];
}

export interface AddressSuggestion {
  label: string;
  suburb: string;
  postcode: string;
  state: SuburbItem["state"];
  city: string;
  lat: number;
  lon: number;
  is_unit?: boolean;
  source: string;
}

export interface AddressEnrichment {
  source: string;
  cbd_km: number;
  coast_km: number;
  walkability_score: number;
  suburb_profile: SuburbItem;
  suggested_property: {
    property_type: "House" | "Townhouse" | "Apartment";
    bedrooms: number;
    bathrooms: number;
    car_spaces: number;
    land_sqm: number;
    floor_sqm: number;
    frontage_m: number;
    built_year: number;
    school_rating: number;
    station_km: number;
    school_km: number;
    park_km: number;
    amenity_km: number;
    walkability_score: number;
  };
  nearby_highlights: {
    nearest_school: { name: string; distance_km: number };
    nearest_transit: { name: string; distance_km: number };
    nearest_park: { name: string; distance_km: number };
    nearest_amenity: { name: string; distance_km: number };
  };
}

export interface PredictPayload {
  address?: string;
  suburb: string;
  postcode: string;
  state: SuburbItem["state"];
  lat?: number;
  lon?: number;
  property_type: "House" | "Townhouse" | "Apartment";
  bedrooms: number;
  bathrooms: number;
  car_spaces: number;
  land_sqm: number;
  frontage_m: number;
  floor_sqm: number;
  built_year: number;
  has_pool: boolean;
  has_solar: boolean;
  renovated: boolean;
  station_km: number;
  school_km: number;
  park_km: number;
  amenity_km: number;
  walkability_score: number;
  school_rating: number;
  rba_cash_rate: number;
}

export interface VisualAnalysis {
  overall_visual_score: number;
  curb_appeal_score: number;
  natural_light_score: number;
  landscaping_score: number;
  modern_finish_score: number;
  visual_tier: string;
  encoder_name: string;
  visual_value_impact_aud: number;
}

export interface PredictionResponse {
  address: string;
  location: {
    suburb: string;
    postcode: string;
    state: string;
    city: string;
    lat: number;
    lon: number;
    cbd_km: number;
    coast_km: number;
    seifa_score: number;
  };
  valuation: {
    predicted_price_aud: number;
    interval_90_low_aud: number;
    interval_90_high_aud: number;
    price_per_sqm_aud: number;
    est_weekly_rent_aud: number;
    est_gross_yield_pct: number;
    est_monthly_mortgage_aud: number;
    active_rba_cash_rate: number;
    active_mortgage_rate: number;
    model_used: string;
    holdout_mape_pct: number;
  };
  visual_analysis: VisualAnalysis | null;
  suburb_behaviour: {
    buyer_demand_idx: number;
    seller_supply_idx: number;
    demand_supply_ratio: number;
    days_on_market: number;
    clearance_rate_pct: number;
    vendor_discount_pct: number;
    annual_growth_pct: number;
    market_regime: {
      label: string;
      tone: "hot" | "warm" | "neutral" | "cool";
      pressure_score: number;
      summary: string;
    };
  };
  shap_waterfall: Array<{ group: string; impact_aud: number; impact_pct: number }>;
  rba_sensitivity_curve: Array<{
    rba_cash_rate: number;
    mortgage_rate: number;
    predicted_price_aud: number;
    monthly_repayment_aud: number;
  }>;
  comparable_sales: Array<{
    sale_date: string;
    suburb: string;
    state: string;
    postcode: string;
    property_type: string;
    bedrooms: number;
    bathrooms: number;
    car_spaces: number;
    land_sqm: number;
    sold_price: number;
    rba_cash_rate: number;
  }>;
}

export interface ModelMetricsResponse {
  best_model: string;
  dataset: {
    total_sales: number;
    states_covered: number;
    suburbs_covered: number;
    train_sales_2016_2023: number;
    calibration_sales_2024: number;
    holdout_test_sales_2025_2026: number;
    n_features: number;
  };
  holdout_winner: {
    model: string;
    r2: number;
    mape_pct: number;
    mae_aud: number;
    median_ae_aud: number;
    rmse_aud: number;
  };
  conformal_90: {
    target_coverage_pct: number;
    empirical_holdout_coverage_pct: number;
    approx_pct_band: number;
  };
  model_benchmark: Array<{
    model: string;
    r2: number;
    mape_pct: number;
    mae_aud: number;
    median_ae_aud: number;
    rmse_aud: number;
    train_time_ms: number;
  }>;
  ablation_study: Array<{
    stage: string;
    n_features: number;
    r2: number;
    mape_pct: number;
    median_ae_aud: number;
  }>;
  per_state_holdout: Array<{
    state: string;
    test_sales: number;
    median_sold_aud: number;
    r2: number;
    mape_pct: number;
    median_ae_aud: number;
  }>;
}

export async function fetchSuburbs(state?: string): Promise<SuburbItem[]> {
  const url = state && state !== "ALL" ? `${API_BASE}/api/suburbs?state=${state}` : `${API_BASE}/api/suburbs`;
  const res = await fetch(url);
  if (!res.ok) throw new Error("Failed to load suburbs");
  return (await res.json()).suburbs;
}

export async function searchAddresses(q: string): Promise<AddressSuggestion[]> {
  const res = await fetch(`${API_BASE}/api/address/search?q=${encodeURIComponent(q)}`);
  if (!res.ok) return [];
  return (await res.json()).results || [];
}

export async function enrichAddress(params: {
  lat: number;
  lon: number;
  suburb: string;
  postcode: string;
  state: string;
  is_unit?: boolean;
}): Promise<AddressEnrichment> {
  const qs = new URLSearchParams({
    lat: String(params.lat),
    lon: String(params.lon),
    suburb: params.suburb,
    postcode: params.postcode,
    state: params.state,
    is_unit: String(Boolean(params.is_unit)),
  });
  const res = await fetch(`${API_BASE}/api/address/enrich?${qs.toString()}`);
  if (!res.ok) throw new Error("Address enrichment unavailable");
  return res.json();
}

export async function fetchModelMetrics(): Promise<ModelMetricsResponse> {
  const res = await fetch(`${API_BASE}/api/model-metrics`);
  if (!res.ok) throw new Error("Failed to load model metrics");
  return res.json();
}

export async function runValuation(
  payload: PredictPayload,
  imageFile: File | null
): Promise<PredictionResponse> {
  if (imageFile) {
    const form = new FormData();
    form.append("payload", JSON.stringify(payload));
    form.append("image", imageFile);
    const res = await fetch(`${API_BASE}/api/predict-with-image`, { method: "POST", body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export function formatAud(value: number): string {
  return new Intl.NumberFormat("en-AU", {
    style: "currency",
    currency: "AUD",
    maximumFractionDigits: 0,
  }).format(value);
}

export function formatCompactAud(value: number): string {
  const sign = value < 0 ? "-" : "";
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}$${Math.round(abs / 1_000)}k`;
  return `${sign}$${abs}`;
}
