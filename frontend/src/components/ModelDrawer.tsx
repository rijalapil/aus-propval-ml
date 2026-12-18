"use client";

import React from "react";
import { X, Award, Layers, ShieldCheck, Globe2 } from "lucide-react";
import { formatAud, ModelMetricsResponse } from "@/lib/api";

export function ModelMetricsModal({
  open,
  onClose,
  metrics,
}: {
  open: boolean;
  onClose: () => void;
  metrics: ModelMetricsResponse | null;
}) {
  if (!open || !metrics) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm">
      <div className="relative max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-3xl border border-slate-200 bg-white p-6 shadow-2xl">
        <div className="mb-5 flex items-center justify-between border-b border-slate-200 pb-4">
          <div>
            <h2 className="text-xl font-bold text-slate-900">
              Supervised ML Benchmark, Ablation & 8-State Holdout Validation
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Out-of-Time Split: Train 2016–2023 ({metrics.dataset.train_sales_2016_2023.toLocaleString()}) ·
              Conformal Cal 2024 ({metrics.dataset.calibration_sales_2024.toLocaleString()}) ·
              Holdout Test 2025–2026 ({metrics.dataset.holdout_test_sales_2025_2026.toLocaleString()})
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-xl border border-slate-200 p-2 text-slate-500 transition hover:bg-slate-100 hover:text-slate-900"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-3.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-700">
              <Award className="h-3.5 w-3.5" /> Winning Model
            </div>
            <div className="mt-1 text-lg font-bold text-slate-900">{metrics.best_model}</div>
            <div className="text-xs text-emerald-700">
              MAPE {metrics.holdout_winner.mape_pct}% · R² {metrics.holdout_winner.r2}
            </div>
          </div>

          <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-3.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-sky-700">
              <ShieldCheck className="h-3.5 w-3.5" /> 90% Conformal Band
            </div>
            <div className="mt-1 text-lg font-bold text-slate-900">
              {metrics.conformal_90.empirical_holdout_coverage_pct}% Covered
            </div>
            <div className="text-xs text-sky-700">±{metrics.conformal_90.approx_pct_band}% calibrated band</div>
          </div>

          <div className="rounded-2xl border border-violet-200 bg-violet-50/70 p-3.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-violet-700">
              <Layers className="h-3.5 w-3.5" /> Multimodal Features
            </div>
            <div className="mt-1 text-lg font-bold text-slate-900">{metrics.dataset.n_features} Features</div>
            <div className="text-xs text-violet-700">Property + Amenities + RBA + Vision</div>
          </div>

          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-3.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-amber-700">
              <Globe2 className="h-3.5 w-3.5" /> National Coverage
            </div>
            <div className="mt-1 text-lg font-bold text-slate-900">All {metrics.dataset.states_covered} States</div>
            <div className="text-xs text-amber-700">Any Australian address + IDW pricing</div>
          </div>
        </div>

        <h3 className="mb-2 text-sm font-semibold text-slate-800">
          1. Five-Model Out-of-Time Holdout Benchmark (2025–2026)
        </h3>
        <div className="mb-6 overflow-x-auto rounded-2xl border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500">
              <tr>
                <th className="px-3.5 py-2.5">Model</th>
                <th className="px-3.5 py-2.5 text-right">MAPE</th>
                <th className="px-3.5 py-2.5 text-right">R²</th>
                <th className="px-3.5 py-2.5 text-right">Median AE</th>
                <th className="px-3.5 py-2.5 text-right">RMSE</th>
                <th className="px-3.5 py-2.5 text-right">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {metrics.model_benchmark.map((row) => (
                <tr
                  key={row.model}
                  className={row.model === metrics.best_model ? "bg-emerald-50/70 text-slate-900" : "text-slate-700"}
                >
                  <td className="px-3.5 py-2.5 font-semibold">
                    {row.model}
                    {row.model === metrics.best_model && (
                      <span className="ml-2 rounded-full bg-emerald-600 px-2 py-0.5 text-[10px] font-bold text-white">
                        WINNER
                      </span>
                    )}
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{row.mape_pct.toFixed(2)}%</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{row.r2.toFixed(4)}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{formatAud(row.median_ae_aud)}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{formatAud(row.rmse_aud)}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{row.train_time_ms.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="mb-2 text-sm font-semibold text-slate-800">
          2. Feature Group Ablation Study
        </h3>
        <div className="mb-6 overflow-x-auto rounded-2xl border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500">
              <tr>
                <th className="px-3.5 py-2.5">Feature Stage</th>
                <th className="px-3.5 py-2.5 text-right">Features</th>
                <th className="px-3.5 py-2.5 text-right">Holdout MAPE</th>
                <th className="px-3.5 py-2.5 text-right">Holdout R²</th>
                <th className="px-3.5 py-2.5 text-right">Median AE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {metrics.ablation_study.map((s) => (
                <tr key={s.stage}>
                  <td className="px-3.5 py-2.5 font-semibold text-slate-900">{s.stage}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{s.n_features}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono font-bold text-emerald-700">{s.mape_pct.toFixed(2)}%</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{s.r2.toFixed(4)}</td>
                  <td className="px-3.5 py-2.5 text-right font-mono">{formatAud(s.median_ae_aud)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="mb-2 text-sm font-semibold text-slate-800">
          3. Per-State Holdout Accuracy Across All 8 Australian States & Territories
        </h3>
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          {metrics.per_state_holdout.map((st) => (
            <div key={st.state} className="rounded-2xl border border-slate-200 bg-slate-50/70 p-3">
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold text-slate-900">{st.state}</span>
                <span className="rounded-full bg-emerald-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-800">
                  {st.mape_pct.toFixed(1)}% MAPE
                </span>
              </div>
              <div className="mt-1.5 text-xs text-slate-500">
                R² <span className="font-mono font-semibold text-slate-800">{st.r2.toFixed(3)}</span> · Med{" "}
                <span className="font-mono font-semibold text-slate-800">{formatAud(st.median_sold_aud)}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
