"use client";

import React from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatAud, formatCompactAud, PredictionResponse } from "@/lib/api";

export function ShapWaterfallChart({
  items,
}: {
  items: PredictionResponse["shap_waterfall"];
}) {
  const drivers = items.filter((i) => i.group !== "National Baseline");

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={drivers}
          layout="vertical"
          margin={{ top: 6, right: 26, left: 10, bottom: 6 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" horizontal={false} />
          <XAxis
            type="number"
            tickFormatter={(v) => formatCompactAud(Number(v))}
            stroke="#94a3b8"
            fontSize={11}
          />
          <YAxis
            type="category"
            dataKey="group"
            width={165}
            stroke="#cbd5e1"
            fontSize={11}
          />
          <Tooltip
            cursor={{ fill: "rgba(148,163,184,0.08)" }}
            contentStyle={{
              backgroundColor: "#0f172a",
              borderColor: "rgba(148,163,184,0.25)",
              borderRadius: "10px",
              fontSize: "12px",
            }}
            formatter={(val: number) => [
              `${val >= 0 ? "+" : ""}${formatAud(val)}`,
              "SHAP Dollar Impact",
            ]}
          />
          <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.2} />
          <Bar dataKey="impact_aud" radius={[4, 4, 4, 4]}>
            {drivers.map((entry, index) => (
              <Cell
                key={`cell-${index}`}
                fill={entry.impact_aud >= 0 ? "#10b981" : "#f43f5e"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RbaSensitivityChart({
  curve,
  activeRate,
}: {
  curve: PredictionResponse["rba_sensitivity_curve"];
  activeRate: number;
}) {
  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={curve} margin={{ top: 10, right: 18, left: 8, bottom: 6 }}>
          <defs>
            <linearGradient id="priceGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.42} />
              <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis
            dataKey="rba_cash_rate"
            tickFormatter={(v) => `${v}%`}
            stroke="#94a3b8"
            fontSize={11}
          />
          <YAxis
            domain={["auto", "auto"]}
            tickFormatter={(v) => formatCompactAud(Number(v))}
            stroke="#94a3b8"
            fontSize={11}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0f172a",
              borderColor: "rgba(148,163,184,0.25)",
              borderRadius: "10px",
              fontSize: "12px",
            }}
            labelFormatter={(v) => `RBA Cash Rate: ${v}% (Mortgage ~${(Number(v) + 4.1).toFixed(2)}%)`}
            formatter={(val: number, name: string) => [
              formatAud(val),
              name === "predicted_price_aud" ? "Predicted Value" : "Monthly Mortgage (80% LVR)",
            ]}
          />
          <ReferenceLine
            x={activeRate}
            stroke="#10b981"
            strokeDasharray="4 4"
            strokeWidth={2}
          />
          <Area
            type="monotone"
            dataKey="predicted_price_aud"
            stroke="#38bdf8"
            strokeWidth={2.5}
            fill="url(#priceGrad)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
