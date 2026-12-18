"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  BedDouble,
  Bath,
  Car,
  Camera,
  CheckCircle2,
  Flame,
  Home,
  Landmark,
  MapPin,
  Search,
  Sparkles,
  TrendingUp,
  Upload,
  X,
} from "lucide-react";
import {
  AddressSuggestion,
  fetchModelMetrics,
  fetchSuburbs,
  formatAud,
  ModelMetricsResponse,
  PredictionResponse,
  PredictPayload,
  runValuation,
  searchAddresses,
  SuburbItem,
} from "@/lib/api";
import { ModelMetricsModal } from "@/components/ModelDrawer";
import { RbaSensitivityChart, ShapWaterfallChart } from "@/components/ValuationCharts";

const STATES = ["ALL", "NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"] as const;

export default function HomePage() {
  const [suburbs, setSuburbs] = useState<SuburbItem[]>([]);
  const [stateFilter, setStateFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("24 Elara Blvd, Marsden Park NSW 2765");
  const [suggestions, setSuggestions] = useState<AddressSuggestion[]>([]);
  const [showDropdown, setShowDropdown] = useState<boolean>(false);

  const [payload, setPayload] = useState<PredictPayload>({
    address: "24 Elara Blvd, Marsden Park NSW 2765",
    suburb: "Marsden Park",
    postcode: "2765",
    state: "NSW",
    lat: -33.689,
    lon: 150.838,
    property_type: "House",
    bedrooms: 4,
    bathrooms: 2,
    car_spaces: 2,
    land_sqm: 450,
    floor_sqm: 225,
    building_age_yrs: 8,
    has_pool: false,
    has_solar: true,
    renovated: true,
    rba_cash_rate: 3.35,
  });

  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [metricsOpen, setMetricsOpen] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const executeValuation = useCallback(
    async (nextPayload: PredictPayload, nextFile: File | null) => {
      setLoading(true);
      setError(null);
      try {
        const res = await runValuation(nextPayload, nextFile);
        setResult(res);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not reach FastAPI backend. Ensure uvicorn is running on port 8000."
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    fetchSuburbs().then(setSuburbs).catch(() => {});
    fetchModelMetrics().then(setMetrics).catch(() => {});
    executeValuation(payload, null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Debounced live Australian address autocomplete
  useEffect(() => {
    if (!showDropdown || searchQuery.trim().length < 2) {
      setSuggestions([]);
      return;
    }
    const timer = setTimeout(() => {
      searchAddresses(searchQuery).then(setSuggestions).catch(() => setSuggestions([]));
    }, 220);
    return () => clearTimeout(timer);
  }, [searchQuery, showDropdown]);

  const handleSelectSuburb = (s: SuburbItem) => {
    const addr = s.sample_addresses[0] || `${s.suburb} ${s.state} ${s.postcode}`;
    const updated: PredictPayload = {
      ...payload,
      address: addr,
      suburb: s.suburb,
      postcode: s.postcode,
      state: s.state,
      lat: s.lat,
      lon: s.lon,
    };
    setSearchQuery(addr);
    setShowDropdown(false);
    setPayload(updated);
    executeValuation(updated, imageFile);
  };

  const handleSelectAddress = (a: AddressSuggestion) => {
    const updated: PredictPayload = {
      ...payload,
      address: a.label,
      suburb: a.suburb,
      postcode: a.postcode || payload.postcode,
      state: a.state,
      lat: a.lat,
      lon: a.lon,
    };
    setSearchQuery(a.label);
    setShowDropdown(false);
    setPayload(updated);
    executeValuation(updated, imageFile);
  };

  const handleImageChange = (file: File | null) => {
    setImageFile(file);
    if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
    if (file) {
      setImagePreviewUrl(URL.createObjectURL(file));
    } else {
      setImagePreviewUrl(null);
    }
    executeValuation(payload, file);
  };

  const filteredSuburbs =
    stateFilter === "ALL" ? suburbs : suburbs.filter((s) => s.state === stateFilter);

  const loc = result?.location;
  const osmEmbedUrl = loc
    ? `https://www.openstreetmap.org/export/embed.html?bbox=${loc.lon - 0.025}%2C${
        loc.lat - 0.018
      }%2C${loc.lon + 0.025}%2C${loc.lat + 0.018}&layer=mapnik&marker=${loc.lat}%2C${loc.lon}`
    : null;

  return (
    <div className="min-h-screen pb-16">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070b14]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-400 to-sky-500 text-slate-950 shadow-lg shadow-emerald-500/20">
              <Home className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">AusPropVal AI</h1>
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                  ALL 8 AU STATES
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Multimodal Property Valuation · RBA Interest Rate Engine · Suburb Behaviour ML
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {metrics && (
              <button
                onClick={() => setMetricsOpen(true)}
                className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-emerald-500/50 hover:text-emerald-300"
              >
                <BarChart3 className="h-3.5 w-3.5 text-emerald-400" />
                ML Benchmarks ({metrics.best_model} · {metrics.holdout_winner.mape_pct}% MAPE)
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
        {/* Address Search & 8-State Quick Bar */}
        <section className="glass-card mb-6 rounded-2xl p-4 sm:p-5">
          <div className="relative">
            <div className="flex flex-col gap-3 sm:flex-row">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3.5 top-3.5 h-4 w-4 text-slate-400" />
                <input
                  type="text"
                  value={searchQuery}
                  onFocus={() => setShowDropdown(true)}
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setShowDropdown(true);
                  }}
                  placeholder="Enter any real Australian address, suburb, or postcode (e.g., 42 Curlewis St Bondi Beach NSW 2026)"
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 py-2.5 pl-10 pr-4 text-sm text-white placeholder-slate-500 outline-none transition focus:border-emerald-500"
                />
                {showDropdown && suggestions.length > 0 && (
                  <div className="absolute left-0 right-0 top-12 z-30 max-h-64 overflow-y-auto rounded-xl border border-slate-700 bg-slate-900 shadow-2xl">
                    {suggestions.map((sug, idx) => (
                      <button
                        key={`${sug.label}-${idx}`}
                        onClick={() => handleSelectAddress(sug)}
                        className="flex w-full items-center justify-between border-b border-slate-800/80 px-3.5 py-2.5 text-left text-xs hover:bg-slate-800"
                      >
                        <span className="flex items-center gap-2 text-slate-100">
                          <MapPin className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                          {sug.label}
                        </span>
                        <span className="ml-2 shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                          {sug.state} {sug.postcode}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <button
                onClick={() => executeValuation({ ...payload, address: searchQuery }, imageFile)}
                disabled={loading}
                className="flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-sky-500 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:brightness-110 disabled:opacity-60"
              >
                <Sparkles className="h-4 w-4" />
                {loading ? "Valuing..." : "Run ML Valuation"}
              </button>
            </div>
          </div>

          {/* State Tabs & Quick Suburb Pills */}
          <div className="mt-4 flex flex-wrap items-center gap-1.5">
            {STATES.map((st) => (
              <button
                key={st}
                onClick={() => setStateFilter(st)}
                className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  stateFilter === st
                    ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                    : "bg-slate-900/70 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                {st}
              </button>
            ))}
          </div>

          <div className="mt-2.5 flex gap-2 overflow-x-auto pb-1">
            {filteredSuburbs.slice(0, 12).map((s) => (
              <button
                key={`${s.suburb}-${s.postcode}`}
                onClick={() => handleSelectSuburb(s)}
                className={`shrink-0 rounded-xl border px-3 py-1.5 text-xs transition ${
                  payload.postcode === s.postcode
                    ? "border-sky-400/60 bg-sky-500/15 text-sky-200"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-600"
                }`}
              >
                <span className="font-semibold">{s.suburb}</span>{" "}
                <span className="text-slate-400">
                  {s.state} {s.postcode}
                </span>
              </button>
            ))}
          </div>
        </section>

        {error && (
          <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-200">
            {error}
          </div>
        )}

        {/* Main 2-Column Valuation Studio */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT: Property Features + House Image Vision + RBA Rate Simulator */}
          <div className="space-y-5 lg:col-span-4">
            {/* Property Spec Card */}
            <div className="glass-card rounded-2xl p-5">
              <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
                <Home className="h-4 w-4 text-emerald-400" /> Property Features
              </h2>

              <div className="mb-4 grid grid-cols-3 gap-1.5 rounded-xl bg-slate-950/80 p-1">
                {(["House", "Townhouse", "Apartment"] as const).map((pt) => (
                  <button
                    key={pt}
                    onClick={() => {
                      const next = {
                        ...payload,
                        property_type: pt,
                        land_sqm: pt === "Apartment" ? 0 : Math.max(payload.land_sqm, 280),
                      };
                      setPayload(next);
                      executeValuation(next, imageFile);
                    }}
                    className={`rounded-lg py-1.5 text-xs font-semibold transition ${
                      payload.property_type === pt
                        ? "bg-slate-800 text-white shadow"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {pt}
                  </button>
                ))}
              </div>

              {/* Beds / Baths / Cars */}
              <div className="mb-4 grid grid-cols-3 gap-2.5">
                {[
                  { key: "bedrooms" as const, label: "Beds", icon: BedDouble, min: 1, max: 7 },
                  { key: "bathrooms" as const, label: "Baths", icon: Bath, min: 1, max: 5 },
                  { key: "car_spaces" as const, label: "Cars", icon: Car, min: 0, max: 5 },
                ].map(({ key, label, icon: Icon, min, max }) => (
                  <div key={key} className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5 text-center">
                    <div className="mb-1 flex items-center justify-center gap-1 text-[11px] text-slate-400">
                      <Icon className="h-3.5 w-3.5 text-sky-400" /> {label}
                    </div>
                    <div className="flex items-center justify-between">
                      <button
                        onClick={() =>
                          setPayload((p) => ({ ...p, [key]: Math.max(min, p[key] - 1) }))
                        }
                        className="h-6 w-6 rounded bg-slate-800 text-xs text-slate-200 hover:bg-slate-700"
                      >
                        -
                      </button>
                      <span className="font-mono text-sm font-bold text-white">{payload[key]}</span>
                      <button
                        onClick={() =>
                          setPayload((p) => ({ ...p, [key]: Math.min(max, p[key] + 1) }))
                        }
                        className="h-6 w-6 rounded bg-slate-800 text-xs text-slate-200 hover:bg-slate-700"
                      >
                        +
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {/* Sliders */}
              <div className="space-y-3.5 text-xs">
                {payload.property_type !== "Apartment" && (
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span className="text-slate-400">Land Area</span>
                      <span className="font-mono font-semibold text-white">{payload.land_sqm} m²</span>
                    </div>
                    <input
                      type="range"
                      min={150}
                      max={1500}
                      step={10}
                      value={payload.land_sqm}
                      onChange={(e) => setPayload({ ...payload, land_sqm: Number(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                )}

                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="text-slate-400">Internal Floor Area</span>
                    <span className="font-mono font-semibold text-white">{payload.floor_sqm} m²</span>
                  </div>
                  <input
                    type="range"
                    min={45}
                    max={480}
                    step={5}
                    value={payload.floor_sqm}
                    onChange={(e) => setPayload({ ...payload, floor_sqm: Number(e.target.value) })}
                    className="w-full"
                  />
                </div>

                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="text-slate-400">Building Age</span>
                    <span className="font-mono font-semibold text-white">{payload.building_age_yrs} yrs</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={1}
                    value={payload.building_age_yrs}
                    onChange={(e) => setPayload({ ...payload, building_age_yrs: Number(e.target.value) })}
                    className="w-full"
                  />
                </div>
              </div>

              {/* Lifestyle Toggles */}
              <div className="mt-4 grid grid-cols-3 gap-2">
                {[
                  { key: "renovated" as const, label: "Renovated" },
                  { key: "has_pool" as const, label: "Pool" },
                  { key: "has_solar" as const, label: "Solar" },
                ].map(({ key, label }) => (
                  <button
                    key={key}
                    onClick={() => setPayload((p) => ({ ...p, [key]: !p[key] }))}
                    className={`rounded-xl border py-2 text-xs font-medium transition ${
                      payload[key]
                        ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                        : "border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Multimodal House Photo Vision Card */}
            <div className="glass-card rounded-2xl p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <Camera className="h-4 w-4 text-sky-400" /> House Photo Vision AI
                </h2>
                {imageFile && (
                  <button
                    onClick={() => handleImageChange(null)}
                    className="flex items-center gap-1 text-[11px] text-rose-300 hover:text-rose-200"
                  >
                    <X className="h-3 w-3" /> Clear
                  </button>
                )}
              </div>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => handleImageChange(e.target.files?.[0] || null)}
              />

              {imagePreviewUrl ? (
                <div className="space-y-3">
                  <img
                    src={imagePreviewUrl}
                    alt="Uploaded house preview"
                    className="h-40 w-full rounded-xl border border-slate-700 object-cover"
                  />
                  {result?.visual_analysis && (
                    <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-sky-200">
                          {result.visual_analysis.visual_tier}
                        </span>
                        <span className="font-mono font-bold text-white">
                          {result.visual_analysis.overall_visual_score}/100
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] text-emerald-300">
                        Visual Value Impact:{" "}
                        <span className="font-mono font-bold">
                          {result.visual_analysis.visual_value_impact_aud >= 0 ? "+" : ""}
                          {formatAud(result.visual_analysis.visual_value_impact_aud)}
                        </span>
                      </div>
                      <div className="mt-2.5 grid grid-cols-2 gap-1.5 text-[11px] text-slate-300">
                        <div>Curb Appeal: {result.visual_analysis.curb_appeal_score}</div>
                        <div>Modern Finish: {result.visual_analysis.modern_finish_score}</div>
                        <div>Natural Light: {result.visual_analysis.natural_light_score}</div>
                        <div>Landscaping: {result.visual_analysis.landscaping_score}</div>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="flex w-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 px-4 py-6 text-center transition hover:border-sky-400/60 hover:bg-slate-900/60"
                >
                  <Upload className="mb-2 h-6 w-6 text-sky-400" />
                  <span className="text-xs font-medium text-slate-200">
                    Upload House Exterior / Interior Photo
                  </span>
                  <span className="mt-1 text-[11px] text-slate-500">
                    Extracts 16-D architectural embedding & adjusts price live
                  </span>
                </button>
              )}
            </div>

            {/* RBA Cash Rate What-If Control */}
            <div className="glass-card rounded-2xl p-5">
              <div className="mb-2 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <Landmark className="h-4 w-4 text-amber-400" /> RBA Cash Rate Simulator
                </h2>
                <span className="rounded-lg bg-amber-500/15 px-2 py-0.5 font-mono text-xs font-bold text-amber-300">
                  {payload.rba_cash_rate.toFixed(2)}%
                </span>
              </div>
              <p className="mb-3 text-[11px] text-slate-400">
                Simulate RBA rate cuts or hikes to test property price & borrowing elasticity.
              </p>
              <input
                type="range"
                min={1.5}
                max={5.75}
                step={0.25}
                value={payload.rba_cash_rate}
                onChange={(e) => {
                  const rate = Number(e.target.value);
                  const next = { ...payload, rba_cash_rate: rate };
                  setPayload(next);
                  executeValuation(next, imageFile);
                }}
                className="w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                <span>1.50% (Easing)</span>
                <span>3.35% (Current)</span>
                <span>5.75% (Tight)</span>
              </div>

              <button
                onClick={() => executeValuation(payload, imageFile)}
                className="mt-4 w-full rounded-xl border border-emerald-500/40 bg-emerald-500/15 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
              >
                Update Valuation with Current Inputs
              </button>
            </div>
          </div>

          {/* RIGHT: Valuation Output, SHAP, Suburb Behaviour, RBA Curve & Map */}
          <div className="space-y-6 lg:col-span-8">
            {result ? (
              <>
                {/* Hero Valuation Card */}
                <div className="glass-card relative overflow-hidden rounded-2xl p-6">
                  <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
                    <div>
                      <div className="flex items-center gap-2 text-xs text-slate-400">
                        <MapPin className="h-3.5 w-3.5 text-emerald-400" />
                        <span>{result.address}</span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                          {result.location.state} {result.location.postcode}
                        </span>
                      </div>
                      <div className="mt-2 bg-gradient-to-r from-white via-emerald-200 to-sky-300 bg-clip-text text-4xl font-extrabold tracking-tight text-transparent sm:text-5xl">
                        {formatAud(result.valuation.predicted_price_aud)}
                      </div>
                      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-300">
                        <span className="flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-emerald-300">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          90% Conformal Range: {formatAud(result.valuation.interval_90_low_aud)} –{" "}
                          {formatAud(result.valuation.interval_90_high_aud)}
                        </span>
                        <span className="text-slate-500">
                          Model: {result.valuation.model_used} ({result.valuation.holdout_mape_pct}% Holdout MAPE)
                        </span>
                      </div>
                    </div>

                    {/* Market Regime Pill */}
                    <div className="shrink-0 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-right">
                      <div className="flex items-center justify-end gap-1.5 text-xs font-bold text-amber-300">
                        <Flame className="h-3.5 w-3.5" />
                        {result.suburb_behaviour.market_regime.label}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-300">
                        {result.suburb_behaviour.days_on_market} Days on Market ·{" "}
                        {result.suburb_behaviour.clearance_rate_pct}% Clearance
                      </div>
                    </div>
                  </div>

                  {/* 4 Key Financial KPIs */}
                  <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-3">
                      <div className="text-[11px] text-slate-400">Price / Internal m²</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-white">
                        {formatAud(result.valuation.price_per_sqm_aud)}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-3">
                      <div className="text-[11px] text-slate-400">Est. Rent / Gross Yield</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-emerald-300">
                        ${result.valuation.est_weekly_rent_aud}/wk ({result.valuation.est_gross_yield_pct}%)
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-3">
                      <div className="text-[11px] text-slate-400">
                        Est. Mortgage ({result.valuation.active_mortgage_rate}%)
                      </div>
                      <div className="mt-0.5 font-mono text-base font-bold text-sky-300">
                        {formatAud(result.valuation.est_monthly_mortgage_aud)}/mo
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-3">
                      <div className="text-[11px] text-slate-400">Suburb 12m Growth</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-amber-300">
                        +{result.suburb_behaviour.annual_growth_pct}% p.a.
                      </div>
                    </div>
                  </div>
                </div>

                {/* SHAP Waterfall + RBA Rate Sensitivity */}
                <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                  <div className="glass-card rounded-2xl p-5">
                    <h3 className="mb-1 text-sm font-semibold text-white">
                      TreeSHAP Dollar Valuation Drivers
                    </h3>
                    <p className="mb-3 text-[11px] text-slate-400">
                      Exact dollar contribution of each feature group vs. national baseline.
                    </p>
                    <ShapWaterfallChart items={result.shap_waterfall} />
                  </div>

                  <div className="glass-card rounded-2xl p-5">
                    <div className="mb-1 flex items-center justify-between">
                      <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                        <TrendingUp className="h-4 w-4 text-sky-400" />
                        RBA Cash Rate Sensitivity Curve
                      </h3>
                      <span className="font-mono text-[11px] text-emerald-300">
                        Active: {result.valuation.active_rba_cash_rate.toFixed(2)}%
                      </span>
                    </div>
                    <p className="mb-3 text-[11px] text-slate-400">
                      How predicted value shifts across RBA interest-rate scenarios (1.50% – 5.75%).
                    </p>
                    <RbaSensitivityChart
                      curve={result.rba_sensitivity_curve}
                      activeRate={result.valuation.active_rba_cash_rate}
                    />
                  </div>
                </div>

                {/* Buyer/Seller Behaviour + Live Location Map */}
                <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                  <div className="glass-card rounded-2xl p-5">
                    <h3 className="mb-1 text-sm font-semibold text-white">
                      Suburb Buyer & Seller Behaviour ({result.location.suburb})
                    </h3>
                    <p className="mb-4 text-xs text-slate-400">
                      {result.suburb_behaviour.market_regime.summary}
                    </p>

                    <div className="space-y-3.5 text-xs">
                      <div>
                        <div className="mb-1 flex justify-between">
                          <span className="text-slate-300">Buyer Demand Intensity</span>
                          <span className="font-mono font-bold text-emerald-300">
                            {result.suburb_behaviour.buyer_demand_idx} / 100
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-300"
                            style={{ width: `${result.suburb_behaviour.buyer_demand_idx}%` }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="mb-1 flex justify-between">
                          <span className="text-slate-300">Seller Listing Supply</span>
                          <span className="font-mono font-bold text-sky-300">
                            {result.suburb_behaviour.seller_supply_idx} / 100
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-sky-500 to-indigo-400"
                            style={{ width: `${result.suburb_behaviour.seller_supply_idx}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    <div className="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
                      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
                        <div className="text-[10px] text-slate-400">Vendor Discount</div>
                        <div className="mt-0.5 font-mono font-bold text-white">
                          {result.suburb_behaviour.vendor_discount_pct}%
                        </div>
                      </div>
                      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
                        <div className="text-[10px] text-slate-400">ABS SEIFA</div>
                        <div className="mt-0.5 font-mono font-bold text-white">
                          {result.location.seifa_score}
                        </div>
                      </div>
                      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
                        <div className="text-[10px] text-slate-400">CBD / Coast</div>
                        <div className="mt-0.5 font-mono font-bold text-white">
                          {result.location.cbd_km}k / {result.location.coast_km}k
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Interactive Location Map */}
                  <div className="glass-card overflow-hidden rounded-2xl p-3">
                    <div className="mb-2 flex items-center justify-between px-2 pt-1 text-xs">
                      <span className="font-semibold text-white">
                        Geospatial Pin — {result.location.suburb}, {result.location.state}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        {result.location.lat.toFixed(4)}, {result.location.lon.toFixed(4)}
                      </span>
                    </div>
                    {osmEmbedUrl && (
                      <iframe
                        title="Property Location Map"
                        src={osmEmbedUrl}
                        className="h-56 w-full rounded-xl border border-slate-800"
                      />
                    )}
                  </div>
                </div>

                {/* Comparable Sales Table */}
                <div className="glass-card rounded-2xl p-5">
                  <h3 className="mb-3 text-sm font-semibold text-white">
                    Recent Comparable Sales in {result.location.suburb} ({result.location.state})
                  </h3>
                  <div className="overflow-x-auto rounded-xl border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-900/90 text-slate-400">
                        <tr>
                          <th className="px-3 py-2">Date</th>
                          <th className="px-3 py-2">Suburb</th>
                          <th className="px-3 py-2">Type</th>
                          <th className="px-3 py-2">Spec</th>
                          <th className="px-3 py-2 text-right">Land</th>
                          <th className="px-3 py-2 text-right">RBA Rate</th>
                          <th className="px-3 py-2 text-right">Sold Price</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80 text-slate-300">
                        {result.comparable_sales.map((c, idx) => (
                          <tr key={idx} className="hover:bg-slate-800/40">
                            <td className="px-3 py-2 font-mono">{c.sale_date}</td>
                            <td className="px-3 py-2 font-medium text-white">
                              {c.suburb} {c.state}
                            </td>
                            <td className="px-3 py-2">{c.property_type}</td>
                            <td className="px-3 py-2 font-mono">
                              {c.bedrooms}bd · {c.bathrooms}ba · {c.car_spaces}car
                            </td>
                            <td className="px-3 py-2 text-right font-mono">
                              {c.land_sqm > 0 ? `${Math.round(c.land_sqm)} m²` : "Strata"}
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-amber-300">
                              {c.rba_cash_rate.toFixed(2)}%
                            </td>
                            <td className="px-3 py-2 text-right font-mono font-bold text-emerald-300">
                              {formatAud(c.sold_price)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="glass-card flex h-96 items-center justify-center rounded-2xl text-sm text-slate-400">
                Loading multimodal valuation engine...
              </div>
            )}
          </div>
        </div>
      </main>

      <ModelMetricsModal open={metricsOpen} onClose={() => setMetricsOpen(false)} metrics={metrics} />
    </div>
  );
}
