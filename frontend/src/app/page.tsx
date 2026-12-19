"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Bath,
  BedDouble,
  Building2,
  Camera,
  Car,
  CheckCircle2,
  Compass,
  Flame,
  GraduationCap,
  Home,
  Landmark,
  MapPin,
  Ruler,
  Search,
  ShoppingBag,
  Sparkles,
  Train,
  Trees,
  TrendingUp,
  Upload,
  X,
} from "lucide-react";
import {
  AddressEnrichment,
  AddressSuggestion,
  enrichAddress,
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

const HERO_SLIDES = [
  {
    src: "/images/hero-home.jpg",
    badge: "All-Australia Real Estate ML",
    headline: "Instant Valuation for Any Street Address in Australia",
    sub: "Combining property specs, frontage, nearby schools & transit, RBA cash rates, suburb demand, and Vision AI.",
  },
  {
    src: "/images/aus-family.jpg",
    badge: "Built for Australian Homebuyers & Sellers",
    headline: "Understand True Suburb Demand Before You Buy or List",
    sub: "Live buyer vs. seller pressure, auction clearance trends, days on market, and calibrated 90% valuation ranges.",
  },
  {
    src: "/images/aus-cities.jpg",
    badge: "NSW · VIC · QLD · WA · SA · TAS · ACT · NT",
    headline: "Every Capital City & Regional Town — Powered by RBA Macro Data",
    sub: "Simulate RBA interest-rate cuts or hikes and watch valuations and mortgage repayments adjust in real time.",
  },
  {
    src: "/images/home-interior.jpg",
    badge: "Multimodal House Photo Vision AI",
    headline: "Upload Any Exterior or Interior Photo to Refine Value",
    sub: "16-D architectural vision scoring captures renovation quality, natural light, landscaping, and curb appeal.",
  },
];

export default function HomePage() {
  const [heroIdx, setHeroIdx] = useState<number>(0);
  const [suburbs, setSuburbs] = useState<SuburbItem[]>([]);
  const [stateFilter, setStateFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("24 Elara Blvd, Marsden Park NSW 2765");
  const [suggestions, setSuggestions] = useState<AddressSuggestion[]>([]);
  const [showDropdown, setShowDropdown] = useState<boolean>(false);
  const [enriching, setEnriching] = useState<boolean>(false);
  const [enrichment, setEnrichment] = useState<AddressEnrichment | null>(null);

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
    frontage_m: 15.0,
    floor_sqm: 230,
    built_year: 2019,
    has_pool: false,
    has_solar: true,
    renovated: true,
    station_km: 2.1,
    school_km: 0.7,
    park_km: 0.35,
    amenity_km: 0.9,
    walkability_score: 74,
    school_rating: 7.4,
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
  const studioRef = useRef<HTMLDivElement | null>(null);

  // Smooth auto-rotating hero showcase
  useEffect(() => {
    const id = setInterval(() => {
      setHeroIdx((prev) => (prev + 1) % HERO_SLIDES.length);
    }, 6500);
    return () => clearInterval(id);
  }, []);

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
            : "Could not reach FastAPI ML backend on port 8000."
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const enrichAndValuate = useCallback(
    async (
      addrLabel: string,
      suburb: string,
      postcode: string,
      state: SuburbItem["state"],
      lat: number,
      lon: number,
      activeImg: File | null,
      isUnit: boolean = false
    ) => {
      setEnriching(true);
      try {
        const en = await enrichAddress({ lat, lon, suburb, postcode, state, is_unit: isUnit });
        setEnrichment(en);
        const sp = en.suggested_property;
        const nextPayload: PredictPayload = {
          ...payload,
          address: addrLabel,
          suburb: en.suburb_profile.suburb || suburb,
          postcode: en.suburb_profile.postcode || postcode,
          state: en.suburb_profile.state || state,
          lat,
          lon,
          property_type: sp.property_type,
          bedrooms: sp.bedrooms,
          bathrooms: sp.bathrooms,
          car_spaces: sp.car_spaces,
          land_sqm: sp.land_sqm,
          floor_sqm: sp.floor_sqm,
          frontage_m: sp.frontage_m,
          built_year: sp.built_year,
          school_rating: sp.school_rating,
          station_km: sp.station_km,
          school_km: sp.school_km,
          park_km: sp.park_km,
          amenity_km: sp.amenity_km,
          walkability_score: sp.walkability_score,
        };
        setPayload(nextPayload);
        await executeValuation(nextPayload, activeImg);
      } catch {
        const fallback: PredictPayload = {
          ...payload,
          address: addrLabel,
          suburb,
          postcode,
          state,
          lat,
          lon,
        };
        setPayload(fallback);
        await executeValuation(fallback, activeImg);
      } finally {
        setEnriching(false);
      }
    },
    [executeValuation, payload]
  );

  useEffect(() => {
    fetchSuburbs().then(setSuburbs).catch(() => {});
    fetchModelMetrics().then(setMetrics).catch(() => {});
    enrichAndValuate(
      "24 Elara Blvd, Marsden Park NSW 2765",
      "Marsden Park",
      "2765",
      "NSW",
      -33.689,
      150.838,
      null
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!showDropdown || searchQuery.trim().length < 2) {
      setSuggestions([]);
      return;
    }
    const timer = setTimeout(() => {
      searchAddresses(searchQuery).then(setSuggestions).catch(() => setSuggestions([]));
    }, 240);
    return () => clearTimeout(timer);
  }, [searchQuery, showDropdown]);

  const handleSelectSuburb = (s: SuburbItem) => {
    const addr = s.sample_addresses[0] || `${s.suburb} ${s.state} ${s.postcode}`;
    setSearchQuery(addr);
    setShowDropdown(false);
    enrichAndValuate(addr, s.suburb, s.postcode, s.state, s.lat, s.lon, imageFile);
  };

  const handleSelectAddress = (a: AddressSuggestion) => {
    setSearchQuery(a.label);
    setShowDropdown(false);
    enrichAndValuate(a.label, a.suburb, a.postcode, a.state, a.lat, a.lon, imageFile, Boolean(a.is_unit));
  };

  const handleSearchSubmit = async () => {
    setShowDropdown(false);
    setError(null);
    setEnriching(true);
    try {
      const hits = await searchAddresses(searchQuery);
      if (hits.length > 0) {
        await handleSelectAddress(hits[0]);
      } else {
        setError(
          `Could not locate "${searchQuery}" in Australia. Try including the suburb and state (e.g., "36 Simmental St, Wollert VIC 3750").`
        );
      }
    } finally {
      setEnriching(false);
    }
  };

  const handleImageChange = (file: File | null) => {
    setImageFile(file);
    if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
    setImagePreviewUrl(file ? URL.createObjectURL(file) : null);
    executeValuation(payload, file);
  };

  const filteredSuburbs =
    stateFilter === "ALL" ? suburbs : suburbs.filter((s) => s.state === stateFilter);

  const loc = result?.location;
  const osmEmbedUrl = loc
    ? `https://www.openstreetmap.org/export/embed.html?bbox=${loc.lon - 0.022}%2C${
        loc.lat - 0.015
      }%2C${loc.lon + 0.022}%2C${loc.lat + 0.015}&layer=mapnik&marker=${loc.lat}%2C${loc.lon}`
    : null;

  const activeSlide = HERO_SLIDES[heroIdx];

  return (
    <div className="min-h-screen pb-20 text-slate-900">
      {/* Clean Light Sticky Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-600 to-teal-500 text-white shadow-md shadow-emerald-600/20">
              <Home className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold tracking-tight text-slate-900">
                  AusPropVal AI
                </span>
                <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[10px] font-bold text-emerald-700 ring-1 ring-emerald-200">
                  ALL AUSTRALIA
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Nationwide Property Valuation · RBA Macro Engine · Vision AI
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {metrics && (
              <button
                onClick={() => setMetricsOpen(true)}
                className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm transition hover:border-emerald-300 hover:bg-emerald-50/50 hover:text-emerald-800"
              >
                <BarChart3 className="h-3.5 w-3.5 text-emerald-600" />
                ML Benchmarks ({metrics.holdout_winner.mape_pct}% MAPE · R² {metrics.holdout_winner.r2})
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Animated Sunlit Australian Hero Carousel with Floating Search */}
      <section className="relative mx-auto mt-5 max-w-7xl px-4 sm:px-6">
        <div className="relative h-[370px] overflow-hidden rounded-3xl border border-slate-200 shadow-xl sm:h-[420px]">
          {HERO_SLIDES.map((slide, i) => (
            <div
              key={slide.src}
              className={`absolute inset-0 transition-opacity duration-1000 ${
                i === heroIdx ? "opacity-100" : "pointer-events-none opacity-0"
              }`}
            >
              <img
                src={slide.src}
                alt={slide.headline}
                className="animate-ken-burns h-full w-full object-cover"
              />
              <div className="absolute inset-0 bg-gradient-to-r from-slate-950/75 via-slate-900/45 to-slate-900/15" />
            </div>
          ))}

          {/* Hero Copy & Floating Live Pill */}
          <div className="relative z-10 flex h-full flex-col justify-between p-6 sm:p-10">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white/95 px-3.5 py-1 text-xs font-bold text-emerald-800 shadow-sm">
                <Sparkles className="h-3.5 w-3.5 text-emerald-600" />
                {activeSlide.badge}
              </span>
              <div className="hidden items-center gap-2 rounded-full bg-white/90 px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-sm sm:flex animate-float-slow">
                <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                Live RBA Cash Rate: {payload.rba_cash_rate.toFixed(2)}%
              </div>
            </div>

            <div className="max-w-2xl">
              <h1 className="text-2xl font-extrabold leading-tight tracking-tight text-white drop-shadow sm:text-4xl">
                {activeSlide.headline}
              </h1>
              <p className="mt-2.5 text-sm text-slate-100/95 sm:text-base">{activeSlide.sub}</p>

              {/* Slide Dots */}
              <div className="mt-5 flex items-center gap-2">
                {HERO_SLIDES.map((_, i) => (
                  <button
                    key={i}
                    onClick={() => setHeroIdx(i)}
                    aria-label={`Slide ${i + 1}`}
                    className={`h-2 rounded-full transition-all ${
                      i === heroIdx ? "w-8 bg-emerald-400" : "w-2 bg-white/60 hover:bg-white"
                    }`}
                  />
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Floating White Glass All-Australia Street Address Search Card */}
        <div className="hero-glass relative z-30 mx-auto -mt-12 max-w-6xl rounded-3xl p-4 sm:p-5">
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-4 top-3.5 h-4 w-4 text-emerald-600" />
              <input
                type="text"
                value={searchQuery}
                onFocus={() => setShowDropdown(true)}
                onKeyDown={(e) => e.key === "Enter" && handleSearchSubmit()}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setShowDropdown(true);
                }}
                placeholder="Search ANY real Australian street address (e.g. 15 Sturt St Ballarat VIC, 42 Curlewis St Bondi Beach NSW, 76 Rokeby Rd Subiaco WA)..."
                className="w-full rounded-2xl border border-slate-200 bg-white py-3 pl-11 pr-4 text-sm font-medium text-slate-900 placeholder-slate-400 shadow-inner outline-none transition focus:border-emerald-500 focus:ring-2 focus:ring-emerald-100"
              />
              {showDropdown && suggestions.length > 0 && (
                <div className="absolute left-0 right-0 top-14 z-40 max-h-72 overflow-y-auto rounded-2xl border border-slate-200 bg-white shadow-2xl">
                  {suggestions.map((sug, idx) => (
                    <button
                      key={`${sug.label}-${idx}`}
                      onClick={() => handleSelectAddress(sug)}
                      className="flex w-full items-center justify-between border-b border-slate-100 px-4 py-3 text-left text-xs transition hover:bg-emerald-50/70"
                    >
                      <span className="flex items-center gap-2 font-medium text-slate-800">
                        <MapPin className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                        {sug.label}
                      </span>
                      <span className="ml-2 shrink-0 rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-600">
                        {sug.state} {sug.postcode} · {sug.source === "nominatim_au" ? "Live AU" : "Preset"}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
            <button
              onClick={handleSearchSubmit}
              disabled={loading || enriching}
              className="flex items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-emerald-600 to-teal-600 px-6 py-3 text-sm font-bold text-white shadow-lg shadow-emerald-600/25 transition hover:brightness-105 disabled:opacity-60"
            >
              <Sparkles className="h-4 w-4" />
              {enriching ? "Discovering Address..." : loading ? "Valuing..." : "Valuate Address"}
            </button>
          </div>

          {/* 8-State Quick Explorer */}
          <div className="mt-3.5 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-semibold text-slate-500">Explore States:</span>
            {STATES.map((st) => (
              <button
                key={st}
                onClick={() => setStateFilter(st)}
                className={`rounded-lg px-2.5 py-1 text-xs font-bold transition ${
                  stateFilter === st
                    ? "bg-emerald-600 text-white shadow-sm"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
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
                    ? "border-emerald-500 bg-emerald-50 font-semibold text-emerald-900"
                    : "border-slate-200 bg-white text-slate-700 hover:border-emerald-300 hover:bg-slate-50"
                }`}
              >
                <span>{s.suburb}</span>{" "}
                <span className="text-slate-400">
                  {s.state} {s.postcode}
                </span>
              </button>
            ))}
          </div>
        </div>
      </section>

      <main ref={studioRef} className="mx-auto mt-6 max-w-7xl px-4 sm:px-6">
        {error && (
          <div className="mb-5 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs font-medium text-rose-700">
            {error}
          </div>
        )}

        {/* Auto-Discovered Address Amenities Strip (Nearest School, Transit, Park, Shops, Walk Score) */}
        {enrichment && (
          <div className="animate-fade-up mb-6 grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="lux-card rounded-2xl p-3.5">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700">
                <GraduationCap className="h-4 w-4" /> Nearest School
              </div>
              <div className="mt-1 truncate text-xs font-bold text-slate-900">
                {enrichment.nearby_highlights.nearest_school.name}
              </div>
              <div className="font-mono text-[11px] text-slate-500">
                {payload.school_km.toFixed(2)} km away
              </div>
            </div>

            <div className="lux-card rounded-2xl p-3.5">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-sky-700">
                <Train className="h-4 w-4" /> Public Transport
              </div>
              <div className="mt-1 truncate text-xs font-bold text-slate-900">
                {enrichment.nearby_highlights.nearest_transit.name}
              </div>
              <div className="font-mono text-[11px] text-slate-500">
                {payload.station_km.toFixed(2)} km away
              </div>
            </div>

            <div className="lux-card rounded-2xl p-3.5">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-teal-700">
                <Trees className="h-4 w-4" /> Nearest Park
              </div>
              <div className="mt-1 truncate text-xs font-bold text-slate-900">
                {enrichment.nearby_highlights.nearest_park.name}
              </div>
              <div className="font-mono text-[11px] text-slate-500">
                {payload.park_km.toFixed(2)} km away
              </div>
            </div>

            <div className="lux-card rounded-2xl p-3.5">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-amber-700">
                <ShoppingBag className="h-4 w-4" /> Local Amenities
              </div>
              <div className="mt-1 truncate text-xs font-bold text-slate-900">
                {enrichment.nearby_highlights.nearest_amenity.name}
              </div>
              <div className="font-mono text-[11px] text-slate-500">
                {payload.amenity_km.toFixed(2)} km away
              </div>
            </div>

            <div className="lux-card rounded-2xl border-emerald-200 bg-gradient-to-br from-emerald-50 to-white p-3.5">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700">
                <Compass className="h-4 w-4" /> Walkability Score
              </div>
              <div className="mt-1 font-mono text-lg font-extrabold text-emerald-800">
                {payload.walkability_score} / 100
              </div>
              <div className="text-[11px] text-slate-500">
                {enrichment.source === "openstreetmap_live" ? "Live OSM verified" : "Geospatial model"}
              </div>
            </div>
          </div>
        )}

        {/* Main 2-Column Valuation Studio */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT: Rich Property Features, Frontage, Built Year, Distances, Photo AI & RBA */}
          <div className="space-y-5 lg:col-span-4">
            <div className="lux-card rounded-3xl p-5">
              <h2 className="mb-4 flex items-center gap-2 text-sm font-bold text-slate-900">
                <Building2 className="h-4 w-4 text-emerald-600" /> Property Specifications
              </h2>

              <div className="mb-4 grid grid-cols-3 gap-1.5 rounded-2xl bg-slate-100 p-1">
                {(["House", "Townhouse", "Apartment"] as const).map((pt) => (
                  <button
                    key={pt}
                    onClick={() => {
                      const next = {
                        ...payload,
                        property_type: pt,
                        land_sqm: pt === "Apartment" ? 0 : Math.max(payload.land_sqm, 280),
                        frontage_m: pt === "Apartment" ? 0 : Math.max(payload.frontage_m, 10.0),
                      };
                      setPayload(next);
                      executeValuation(next, imageFile);
                    }}
                    className={`rounded-xl py-1.5 text-xs font-bold transition ${
                      payload.property_type === pt
                        ? "bg-white text-emerald-700 shadow-sm"
                        : "text-slate-500 hover:text-slate-800"
                    }`}
                  >
                    {pt}
                  </button>
                ))}
              </div>

              <div className="mb-4 grid grid-cols-3 gap-2">
                {[
                  { key: "bedrooms" as const, label: "Beds", icon: BedDouble, min: 1, max: 7 },
                  { key: "bathrooms" as const, label: "Baths", icon: Bath, min: 1, max: 5 },
                  { key: "car_spaces" as const, label: "Cars", icon: Car, min: 0, max: 5 },
                ].map(({ key, label, icon: Icon, min, max }) => (
                  <div key={key} className="rounded-2xl border border-slate-200 bg-slate-50/70 p-2.5 text-center">
                    <div className="mb-1 flex items-center justify-center gap-1 text-[11px] font-medium text-slate-500">
                      <Icon className="h-3.5 w-3.5 text-emerald-600" /> {label}
                    </div>
                    <div className="flex items-center justify-between">
                      <button
                        onClick={() => setPayload((p) => ({ ...p, [key]: Math.max(min, p[key] - 1) }))}
                        className="h-6 w-6 rounded-lg bg-white text-xs font-bold text-slate-700 shadow-sm hover:bg-slate-100"
                      >
                        -
                      </button>
                      <span className="font-mono text-sm font-extrabold text-slate-900">{payload[key]}</span>
                      <button
                        onClick={() => setPayload((p) => ({ ...p, [key]: Math.min(max, p[key] + 1) }))}
                        className="h-6 w-6 rounded-lg bg-white text-xs font-bold text-slate-700 shadow-sm hover:bg-slate-100"
                      >
                        +
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-3 text-xs">
                {payload.property_type !== "Apartment" && (
                  <>
                    <div>
                      <div className="mb-1 flex justify-between">
                        <span className="text-slate-500">Land Size</span>
                        <span className="font-mono font-bold text-slate-900">{payload.land_sqm} m²</span>
                      </div>
                      <input
                        type="range"
                        min={140}
                        max={1600}
                        step={10}
                        value={payload.land_sqm}
                        onChange={(e) => setPayload({ ...payload, land_sqm: Number(e.target.value) })}
                        className="w-full"
                      />
                    </div>

                    <div>
                      <div className="mb-1 flex justify-between">
                        <span className="flex items-center gap-1 text-slate-500">
                          <Ruler className="h-3 w-3 text-emerald-600" /> Street Frontage
                        </span>
                        <span className="font-mono font-bold text-slate-900">{payload.frontage_m.toFixed(1)} m</span>
                      </div>
                      <input
                        type="range"
                        min={5}
                        max={40}
                        step={0.5}
                        value={payload.frontage_m}
                        onChange={(e) => setPayload({ ...payload, frontage_m: Number(e.target.value) })}
                        className="w-full"
                      />
                    </div>
                  </>
                )}

                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="text-slate-500">Internal Floor Area</span>
                    <span className="font-mono font-bold text-slate-900">{payload.floor_sqm} m²</span>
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
                    <span className="text-slate-500">Year Built</span>
                    <span className="font-mono font-bold text-slate-900">{payload.built_year}</span>
                  </div>
                  <input
                    type="range"
                    min={1920}
                    max={2026}
                    step={1}
                    value={payload.built_year}
                    onChange={(e) => setPayload({ ...payload, built_year: Number(e.target.value) })}
                    className="w-full"
                  />
                </div>

                {/* Distance to School / Public Transport / Amenities */}
                <div className="grid grid-cols-2 gap-3 pt-1">
                  <div>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="text-slate-500">Transit (km)</span>
                      <span className="font-mono font-bold">{payload.station_km.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={10}
                      step={0.1}
                      value={payload.station_km}
                      onChange={(e) => setPayload({ ...payload, station_km: Number(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="text-slate-500">School (km)</span>
                      <span className="font-mono font-bold">{payload.school_km.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={6}
                      step={0.1}
                      value={payload.school_km}
                      onChange={(e) => setPayload({ ...payload, school_km: Number(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                </div>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2">
                {[
                  { key: "renovated" as const, label: "Renovated" },
                  { key: "has_pool" as const, label: "Pool" },
                  { key: "has_solar" as const, label: "Solar" },
                ].map(({ key, label }) => (
                  <button
                    key={key}
                    onClick={() => setPayload((p) => ({ ...p, [key]: !p[key] }))}
                    className={`rounded-xl border py-2 text-xs font-semibold transition ${
                      payload[key]
                        ? "border-emerald-500 bg-emerald-50 text-emerald-800"
                        : "border-slate-200 bg-white text-slate-500 hover:bg-slate-50"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* House Photo Vision Uploader */}
            <div className="lux-card rounded-3xl p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900">
                  <Camera className="h-4 w-4 text-sky-600" /> House Photo Vision AI
                </h2>
                {imageFile && (
                  <button
                    onClick={() => handleImageChange(null)}
                    className="flex items-center gap-1 text-xs font-medium text-rose-600 hover:text-rose-700"
                  >
                    <X className="h-3.5 w-3.5" /> Remove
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
                    alt="Uploaded property"
                    className="h-40 w-full rounded-2xl border border-slate-200 object-cover"
                  />
                  {result?.visual_analysis && (
                    <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-3.5 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-sky-900">{result.visual_analysis.visual_tier}</span>
                        <span className="font-mono font-extrabold text-sky-700">
                          {result.visual_analysis.overall_visual_score}/100
                        </span>
                      </div>
                      <div className="mt-1 font-semibold text-emerald-700">
                        Visual Adjustment:{" "}
                        <span className="font-mono">
                          {result.visual_analysis.visual_value_impact_aud >= 0 ? "+" : ""}
                          {formatAud(result.visual_analysis.visual_value_impact_aud)}
                        </span>
                      </div>
                      <div className="mt-2 grid grid-cols-2 gap-1.5 text-[11px] text-slate-600">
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
                  className="flex w-full flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-200 bg-slate-50/60 px-4 py-6 text-center transition hover:border-emerald-400 hover:bg-emerald-50/40"
                >
                  <Upload className="mb-2 h-6 w-6 text-emerald-600" />
                  <span className="text-xs font-bold text-slate-800">Upload House Photo</span>
                  <span className="mt-1 text-[11px] text-slate-500">
                    Scores curb appeal, lighting & modern finish live
                  </span>
                </button>
              )}
            </div>

            {/* RBA Cash Rate Simulator */}
            <div className="lux-card rounded-3xl p-5">
              <div className="mb-2 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900">
                  <Landmark className="h-4 w-4 text-amber-600" /> RBA Cash Rate Simulator
                </h2>
                <span className="rounded-lg bg-amber-100 px-2.5 py-0.5 font-mono text-xs font-extrabold text-amber-800">
                  {payload.rba_cash_rate.toFixed(2)}%
                </span>
              </div>
              <p className="mb-3 text-[11px] text-slate-500">
                Test how RBA rate cuts or hikes shift property value & borrowing power.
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
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
                <span>1.50%</span>
                <span>3.35% (Current)</span>
                <span>5.75%</span>
              </div>

              <button
                onClick={() => executeValuation(payload, imageFile)}
                className="mt-4 w-full rounded-2xl bg-slate-900 py-2.5 text-xs font-bold text-white transition hover:bg-emerald-700"
              >
                Recalculate ML Valuation
              </button>
            </div>
          </div>

          {/* RIGHT: Executive Light-Theme Valuation Intelligence */}
          <div className="space-y-6 lg:col-span-8">
            {result ? (
              <>
                {/* Sunlit Valuation Hero Card */}
                <div className="lux-card animate-fade-up rounded-3xl p-6">
                  <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
                    <div>
                      <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-slate-500">
                        <MapPin className="h-3.5 w-3.5 text-emerald-600" />
                        <span className="text-slate-700">{result.address}</span>
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] font-bold text-slate-700">
                          {result.location.state} {result.location.postcode}
                        </span>
                      </div>
                      <div className="mt-2 bg-gradient-to-r from-slate-950 via-emerald-800 to-teal-700 bg-clip-text text-4xl font-black tracking-tight text-transparent sm:text-5xl">
                        {formatAud(result.valuation.predicted_price_aud)}
                      </div>
                      <div className="mt-2.5 flex flex-wrap items-center gap-2 text-xs">
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-3 py-1 font-semibold text-emerald-800 ring-1 ring-emerald-200">
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                          90% Conformal Range: {formatAud(result.valuation.interval_90_low_aud)} –{" "}
                          {formatAud(result.valuation.interval_90_high_aud)}
                        </span>
                        <span className="text-slate-500">
                          {result.valuation.model_used} · {result.valuation.holdout_mape_pct}% Holdout MAPE
                        </span>
                      </div>
                    </div>

                    <div className="shrink-0 rounded-2xl border border-amber-200 bg-amber-50/80 px-4 py-3 text-right">
                      <div className="flex items-center justify-end gap-1.5 text-xs font-bold text-amber-800">
                        <Flame className="h-3.5 w-3.5 text-amber-600" />
                        {result.suburb_behaviour.market_regime.label}
                      </div>
                      <div className="mt-0.5 text-[11px] font-medium text-amber-900/75">
                        {result.suburb_behaviour.days_on_market} DOM · {result.suburb_behaviour.clearance_rate_pct}% Clearance
                      </div>
                    </div>
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="rounded-2xl border border-slate-100 bg-slate-50/80 p-3.5">
                      <div className="text-[11px] font-medium text-slate-500">Price / Internal m²</div>
                      <div className="mt-0.5 font-mono text-base font-extrabold text-slate-900">
                        {formatAud(result.valuation.price_per_sqm_aud)}
                      </div>
                    </div>
                    <div className="rounded-2xl border border-slate-100 bg-emerald-50/50 p-3.5">
                      <div className="text-[11px] font-medium text-slate-500">Est. Rent & Yield</div>
                      <div className="mt-0.5 font-mono text-base font-extrabold text-emerald-800">
                        ${result.valuation.est_weekly_rent_aud}/wk ({result.valuation.est_gross_yield_pct}%)
                      </div>
                    </div>
                    <div className="rounded-2xl border border-slate-100 bg-sky-50/60 p-3.5">
                      <div className="text-[11px] font-medium text-slate-500">
                        Mortgage ({result.valuation.active_mortgage_rate}%)
                      </div>
                      <div className="mt-0.5 font-mono text-base font-extrabold text-sky-800">
                        {formatAud(result.valuation.est_monthly_mortgage_aud)}/mo
                      </div>
                    </div>
                    <div className="rounded-2xl border border-slate-100 bg-amber-50/60 p-3.5">
                      <div className="text-[11px] font-medium text-slate-500">Suburb 12m Growth</div>
                      <div className="mt-0.5 font-mono text-base font-extrabold text-amber-800">
                        +{result.suburb_behaviour.annual_growth_pct}% p.a.
                      </div>
                    </div>
                  </div>
                </div>

                {/* SHAP Waterfall + RBA Sensitivity */}
                <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                  <div className="lux-card rounded-3xl p-5">
                    <h3 className="text-sm font-bold text-slate-900">TreeSHAP Dollar Valuation Breakdown</h3>
                    <p className="mb-3 text-xs text-slate-500">
                      Exact AUD impact of frontage, schools, transit, RBA rate, suburb demand & photo score.
                    </p>
                    <ShapWaterfallChart items={result.shap_waterfall} />
                  </div>

                  <div className="lux-card rounded-3xl p-5">
                    <div className="flex items-center justify-between">
                      <h3 className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
                        <TrendingUp className="h-4 w-4 text-sky-600" /> RBA Cash Rate Elasticity
                      </h3>
                      <span className="font-mono text-xs font-bold text-emerald-700">
                        {result.valuation.active_rba_cash_rate.toFixed(2)}%
                      </span>
                    </div>
                    <p className="mb-3 text-xs text-slate-500">
                      Predicted valuation across 1.50% – 5.75% RBA cash-rate scenarios.
                    </p>
                    <RbaSensitivityChart
                      curve={result.rba_sensitivity_curve}
                      activeRate={result.valuation.active_rba_cash_rate}
                    />
                  </div>
                </div>

                {/* Suburb Buyer/Seller Behaviour + Live Location Map */}
                <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                  <div className="lux-card rounded-3xl p-5">
                    <h3 className="text-sm font-bold text-slate-900">
                      Buyer & Seller Behaviour — {result.location.suburb}
                    </h3>
                    <p className="mb-4 mt-1 text-xs text-slate-500">
                      {result.suburb_behaviour.market_regime.summary}
                    </p>

                    <div className="space-y-3.5 text-xs">
                      <div>
                        <div className="mb-1 flex justify-between">
                          <span className="font-semibold text-slate-700">Buyer Demand Intensity</span>
                          <span className="font-mono font-bold text-emerald-700">
                            {result.suburb_behaviour.buyer_demand_idx} / 100
                          </span>
                        </div>
                        <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-400 transition-all duration-700"
                            style={{ width: `${result.suburb_behaviour.buyer_demand_idx}%` }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="mb-1 flex justify-between">
                          <span className="font-semibold text-slate-700">Seller Listing Supply</span>
                          <span className="font-mono font-bold text-sky-700">
                            {result.suburb_behaviour.seller_supply_idx} / 100
                          </span>
                        </div>
                        <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-sky-500 to-indigo-400 transition-all duration-700"
                            style={{ width: `${result.suburb_behaviour.seller_supply_idx}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    <div className="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
                      <div className="rounded-2xl border border-slate-100 bg-slate-50 p-2.5">
                        <div className="text-[10px] font-medium text-slate-500">Vendor Discount</div>
                        <div className="mt-0.5 font-mono font-bold text-slate-900">
                          {result.suburb_behaviour.vendor_discount_pct}%
                        </div>
                      </div>
                      <div className="rounded-2xl border border-slate-100 bg-slate-50 p-2.5">
                        <div className="text-[10px] font-medium text-slate-500">ABS SEIFA</div>
                        <div className="mt-0.5 font-mono font-bold text-slate-900">
                          {result.location.seifa_score}
                        </div>
                      </div>
                      <div className="rounded-2xl border border-slate-100 bg-slate-50 p-2.5">
                        <div className="text-[10px] font-medium text-slate-500">CBD / Coast</div>
                        <div className="mt-0.5 font-mono font-bold text-slate-900">
                          {result.location.cbd_km}k / {result.location.coast_km}k
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="lux-card overflow-hidden rounded-3xl p-3">
                    <div className="mb-2 flex items-center justify-between px-2 pt-1 text-xs">
                      <span className="font-bold text-slate-900">
                        Live Address Pin — {result.location.suburb}, {result.location.state}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        {result.location.lat.toFixed(4)}, {result.location.lon.toFixed(4)}
                      </span>
                    </div>
                    {osmEmbedUrl && (
                      <iframe
                        title="Australian Property Map"
                        src={osmEmbedUrl}
                        className="h-56 w-full rounded-2xl border border-slate-200"
                      />
                    )}
                  </div>
                </div>

                {/* Comparable Sales Table */}
                <div className="lux-card rounded-3xl p-5">
                  <h3 className="mb-3 text-sm font-bold text-slate-900">
                    Recent Comparable Sales — {result.location.suburb} ({result.location.state})
                  </h3>
                  <div className="overflow-x-auto rounded-2xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-3.5 py-2.5">Date</th>
                          <th className="px-3.5 py-2.5">Suburb</th>
                          <th className="px-3.5 py-2.5">Type</th>
                          <th className="px-3.5 py-2.5">Spec</th>
                          <th className="px-3.5 py-2.5 text-right">Land</th>
                          <th className="px-3.5 py-2.5 text-right">RBA Rate</th>
                          <th className="px-3.5 py-2.5 text-right">Sold Price</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 text-slate-700">
                        {result.comparable_sales.map((c, idx) => (
                          <tr key={idx} className="hover:bg-emerald-50/40">
                            <td className="px-3.5 py-2.5 font-mono">{c.sale_date}</td>
                            <td className="px-3.5 py-2.5 font-semibold text-slate-900">
                              {c.suburb} {c.state}
                            </td>
                            <td className="px-3.5 py-2.5">{c.property_type}</td>
                            <td className="px-3.5 py-2.5 font-mono">
                              {c.bedrooms}bd · {c.bathrooms}ba · {c.car_spaces}car
                            </td>
                            <td className="px-3.5 py-2.5 text-right font-mono">
                              {c.land_sqm > 0 ? `${Math.round(c.land_sqm)} m²` : "Strata"}
                            </td>
                            <td className="px-3.5 py-2.5 text-right font-mono text-amber-700">
                              {c.rba_cash_rate.toFixed(2)}%
                            </td>
                            <td className="px-3.5 py-2.5 text-right font-mono font-bold text-emerald-700">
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
              <div className="lux-card flex h-96 items-center justify-center rounded-3xl text-sm text-slate-500">
                Loading multimodal valuation intelligence...
              </div>
            )}
          </div>
        </div>

        {/* Animated Editorial Showcase: Australian Families, Modern Homes & Cities */}
        <section className="mt-12">
          <div className="mb-5 flex items-end justify-between">
            <div>
              <span className="text-xs font-bold uppercase tracking-wider text-emerald-700">
                Built for Real Australian Living
              </span>
              <h2 className="mt-1 text-2xl font-extrabold tracking-tight text-slate-900">
                Homes, Families & Cities Across Every State
              </h2>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
            {[
              {
                img: "/images/aus-family.jpg",
                tag: "Family Affordability & Schools",
                title: "Buyer & Seller Pulse by Suburb",
                desc: "Matches nearest schools, parks, and walkability with suburb demand pressure and 80% LVR monthly repayments.",
              },
              {
                img: "/images/home-interior.jpg",
                tag: "Multimodal Vision AI",
                title: "See Beyond Bedrooms & Land Size",
                desc: "Upload exterior or interior photos to quantify natural light, renovation finishes, landscaping, and curb appeal in dollars.",
              },
              {
                img: "/images/aus-cities.jpg",
                tag: "All 8 States & Territories",
                title: "From Capital CBDs to Regional Towns",
                desc: "Live OpenStreetMap geocoding and spatial interpolation deliver RBA-sensitive valuations for any Australian street address.",
              },
            ].map((card) => (
              <div
                key={card.title}
                className="lux-card group overflow-hidden rounded-3xl"
              >
                <div className="h-48 overflow-hidden">
                  <img
                    src={card.img}
                    alt={card.title}
                    className="h-full w-full object-cover transition-transform duration-700 group-hover:scale-105"
                  />
                </div>
                <div className="p-5">
                  <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-bold text-emerald-700">
                    {card.tag}
                  </span>
                  <h3 className="mt-2.5 text-base font-bold text-slate-900">{card.title}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-500">{card.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </section>
      </main>

      <ModelMetricsModal open={metricsOpen} onClose={() => setMetricsOpen(false)} metrics={metrics} />
    </div>
  );
}
