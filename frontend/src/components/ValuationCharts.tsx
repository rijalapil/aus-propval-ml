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
        <BarChart data={drivers} layout="vertical" margin={{ top: 6, right: 24, left: 8, bottom: 6 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
          <XAxis
            type="number"
            tickFormatter={(v) => formatCompactAud(Number(v))}
            stroke="#64748b"
            fontSize={11}
          />
          <YAxis type="category" dataKey="group" width={170} stroke="#334155" fontSize={11} />
          <Tooltip
            cursor={{ fill: "rgba(15,23,42,0.04)" }}
            contentStyle={{
              backgroundColor: "#ffffff",
              borderColor: "#cbd5e1",
              borderRadius: "12px",
              boxShadow: "0 10px 25px rgba(15,23,42,0.12)",
              fontSize: "12px",
              color: "#0f172a",
            }}
            formatter={(val: number) => [
              `${val >= 0 ? "+" : ""}${formatAud(val)}`,
              "SHAP Dollar Impact",
            ]}
          />
          <ReferenceLine x={0} stroke="#94a3b8" strokeWidth={1.2} />
          <Bar dataKey="impact_aud" radius={[6, 6, 6, 6]}>
            {drivers.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.impact_aud >= 0 ? "#059669" : "#e11d48"} />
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
            <linearGradient id="priceGradLight" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#0284c7" stopOpacity={0.28} />
              <stop offset="95%" stopColor="#0284c7" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="rba_cash_rate" tickFormatter={(v) => `${v}%`} stroke="#64748b" fontSize={11} />
          <YAxis
            domain={["auto", "auto"]}
            tickFormatter={(v) => formatCompactAud(Number(v))}
            stroke="#64748b"
            fontSize={11}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "#ffffff",
              borderColor: "#cbd5e1",
              borderRadius: "12px",
              boxShadow: "0 10px 25px rgba(15,23,42,0.12)",
              fontSize: "12px",
              color: "#0f172a",
            }}
            labelFormatter={(v) => `RBA Cash Rate: ${v}% (Est. Mortgage ${(Number(v) + 4.1).toFixed(2)}%)`}
            formatter={(val: number, name: string) => [
              formatAud(val),
              name === "predicted_price_aud" ? "Predicted Value" : "Monthly Mortgage (80% LVR)",
            ]}
          />
          <ReferenceLine x={activeRate} stroke="#059669" strokeDasharray="4 4" strokeWidth={2} />
          <Area
            type="monotone"
            dataKey="predicted_price_aud"
            stroke="#0284c7"
            strokeWidth={2.5}
            fill="url(#priceGradLight)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
