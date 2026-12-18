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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="glass-card relative max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-2xl p-6">
        <div className="mb-5 flex items-center justify-between border-b border-slate-800 pb-4">
          <div>
            <h2 className="text-xl font-bold text-white">
              Supervised ML Benchmark, Ablation & 8-State Holdout Validation
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Strict Out-of-Time Split: Train 2016–2023 ({metrics.dataset.train_sales_2016_2023.toLocaleString()}) ·
              Conformal Cal 2024 ({metrics.dataset.calibration_sales_2024.toLocaleString()}) ·
              Holdout Test 2025–2026 ({metrics.dataset.holdout_test_sales_2025_2026.toLocaleString()})
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-700 p-2 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Highlight KPIs */}
        <div className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3">
            <div className="flex items-center gap-1.5 text-xs text-emerald-300">
              <Award className="h-3.5 w-3.5" /> Winning Model
            </div>
            <div className="mt-1 text-lg font-bold text-white">{metrics.best_model}</div>
            <div className="text-xs text-emerald-200/80">
              MAPE {metrics.holdout_winner.mape_pct}% · R² {metrics.holdout_winner.r2}
            </div>
          </div>

          <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 p-3">
            <div className="flex items-center gap-1.5 text-xs text-sky-300">
              <ShieldCheck className="h-3.5 w-3.5" /> 90% Conformal Band
            </div>
            <div className="mt-1 text-lg font-bold text-white">
              {metrics.conformal_90.empirical_holdout_coverage_pct}% Covered
            </div>
            <div className="text-xs text-sky-200/80">
              ±{metrics.conformal_90.approx_pct_band}% calibrated band
            </div>
          </div>

          <div className="rounded-xl border border-violet-500/25 bg-violet-500/10 p-3">
            <div className="flex items-center gap-1.5 text-xs text-violet-300">
              <Layers className="h-3.5 w-3.5" /> Multimodal Features
            </div>
            <div className="mt-1 text-lg font-bold text-white">
              {metrics.dataset.n_features} Features
            </div>
            <div className="text-xs text-violet-200/80">
              Property + RBA + Suburb + 16-D Vision
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-3">
            <div className="flex items-center gap-1.5 text-xs text-amber-300">
              <Globe2 className="h-3.5 w-3.5" /> National Coverage
            </div>
            <div className="mt-1 text-lg font-bold text-white">
              All {metrics.dataset.states_covered} States
            </div>
            <div className="text-xs text-amber-200/80">
              {metrics.dataset.suburbs_covered} benchmark suburbs
            </div>
          </div>
        </div>

        {/* 5-Model Benchmark */}
        <h3 className="mb-2 text-sm font-semibold text-slate-200">
          1. Five-Model Out-of-Time Holdout Benchmark (2025–2026)
        </h3>
        <div className="mb-6 overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/90 text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Model</th>
                <th className="px-3 py-2.5 text-right">MAPE</th>
                <th className="px-3 py-2.5 text-right">R²</th>
                <th className="px-3 py-2.5 text-right">Median AE</th>
                <th className="px-3 py-2.5 text-right">RMSE</th>
                <th className="px-3 py-2.5 text-right">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {metrics.model_benchmark.map((row) => (
                <tr
                  key={row.model}
                  className={row.model === metrics.best_model ? "bg-emerald-500/10 text-white" : "text-slate-300"}
                >
                  <td className="px-3 py-2 font-medium">
                    {row.model}
                    {row.model === metrics.best_model && (
                      <span className="ml-2 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                        WINNER
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{row.mape_pct.toFixed(2)}%</td>
                  <td className="px-3 py-2 text-right font-mono">{row.r2.toFixed(4)}</td>
                  <td className="px-3 py-2 text-right font-mono">{formatAud(row.median_ae_aud)}</td>
                  <td className="px-3 py-2 text-right font-mono">{formatAud(row.rmse_aud)}</td>
                  <td className="px-3 py-2 text-right font-mono">{row.train_time_ms.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* 4-Stage Multimodal Ablation Study */}
        <h3 className="mb-2 text-sm font-semibold text-slate-200">
          2. Feature Group Ablation Study (Value Added by Suburb Behaviour, RBA Rates & House Photos)
        </h3>
        <div className="mb-6 overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/90 text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Feature Stage</th>
                <th className="px-3 py-2.5 text-right">Features</th>
                <th className="px-3 py-2.5 text-right">Holdout MAPE</th>
                <th className="px-3 py-2.5 text-right">Holdout R²</th>
                <th className="px-3 py-2.5 text-right">Median AE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {metrics.ablation_study.map((s) => (
                <tr key={s.stage} className="text-slate-300">
                  <td className="px-3 py-2 font-medium text-white">{s.stage}</td>
                  <td className="px-3 py-2 text-right font-mono">{s.n_features}</td>
                  <td className="px-3 py-2 text-right font-mono text-emerald-300">{s.mape_pct.toFixed(2)}%</td>
                  <td className="px-3 py-2 text-right font-mono">{s.r2.toFixed(4)}</td>
                  <td className="px-3 py-2 text-right font-mono">{formatAud(s.median_ae_aud)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Per-State Accuracy */}
        <h3 className="mb-2 text-sm font-semibold text-slate-200">
          3. Per-State Holdout Accuracy Across All 8 Australian States & Territories
        </h3>
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          {metrics.per_state_holdout.map((st) => (
            <div key={st.state} className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold text-white">{st.state}</span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300">
                  {st.mape_pct.toFixed(1)}% MAPE
                </span>
              </div>
              <div className="mt-1.5 text-xs text-slate-400">
                R² <span className="font-mono text-slate-200">{st.r2.toFixed(3)}</span> · Med{" "}
                <span className="font-mono text-slate-200">{formatAud(st.median_sold_aud)}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
