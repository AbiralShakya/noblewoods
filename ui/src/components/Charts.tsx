import { useMemo, useState } from "react";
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
import type { BindingSegment, EnergyRow, EvaluateResponse, MemoryRow, SweepResponse } from "../types";
import { fmtNum } from "../config";
import { catColor } from "../util";
import { Badge, Button, Card, CardBody, CardHeader, SegmentedControl } from "./ui/primitives";

export type ChartView = "step" | "energy" | "sweep" | "roofline";
type Metric = "tokens_per_s" | "energy_mj_per_token" | "power_w";

const VIEWS: Array<{ id: ChartView; label: string }> = [
  { id: "sweep", label: "Sweep" },
  { id: "step", label: "Step" },
  { id: "energy", label: "Energy" },
  { id: "roofline", label: "Roofline" },
];

const METRICS: Array<{ id: Metric; short: string; label: string; unit: string }> = [
  { id: "tokens_per_s", short: "tok/s", label: "Throughput", unit: "tok/s" },
  { id: "energy_mj_per_token", short: "mJ/tok", label: "Energy", unit: "mJ/tok" },
  { id: "power_w", short: "W", label: "Power", unit: "W" },
];

interface PanelProps {
  view: ChartView;
  setView: (v: ChartView) => void;
  result: EvaluateResponse | null;
  baseline: EvaluateResponse | null;
  sweep: SweepResponse | null;
  sweepLoading: boolean;
  sweepError: string | null;
  sweepParam: string | null;
  onClearSweep: () => void;
  onSelectSegment: (id: string) => void;
  hero?: boolean;
}

export function ChartPanel(p: PanelProps) {
  const [metric, setMetric] = useState<Metric>("tokens_per_s");
  const meta = METRICS.find((m) => m.id === metric)!;

  return (
    <Card hero={p.hero}>
      <CardHeader>
        <SegmentedControl value={p.view} onChange={p.setView} options={VIEWS} />
        <div className="flex-1" />
        {p.view === "sweep" && (
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={metric}
              onChange={setMetric}
              options={METRICS.map((m) => ({ id: m.id, label: m.short }))}
            />
            {p.sweepParam && <Button size="sm" variant="ghost" onClick={p.onClearSweep}>Clear</Button>}
          </div>
        )}
      </CardHeader>

      <CardBody className="min-h-[300px]">
        {p.view === "sweep" && (
          p.sweepLoading ? (
            <div className="grid h-[260px] place-items-center text-sm text-ink-subtle">Running sweep across range…</div>
          ) : p.sweepError ? (
            <div className="rounded-xl border border-bad/25 bg-bad-soft p-3 text-xs text-bad">{p.sweepError}</div>
          ) : p.sweep?.points?.length ? (
            <SweepRechart sweep={p.sweep} metric={metric} meta={meta} />
          ) : (
            <div className="grid h-[260px] place-items-center text-sm text-ink-subtle">
              Click the sweep icon on any assumption knob to plot its curve.
            </div>
          )
        )}

        {p.view === "step" && (
          <HorizontalBarRechart
            rows={(p.result?.binding_chain ?? []).slice(0, 7).map((c: BindingSegment) => ({
              id: c.id,
              name: c.label,
              value: Number((c.time_ms ?? c.share_pct).toFixed(2)),
              share: c.share_pct,
              color: catColor(c.category),
            }))}
            unit={p.result?.binding_chain?.[0]?.time_ms != null ? "ms" : "%"}
            onSelect={p.onSelectSegment}
          />
        )}

        {p.view === "energy" && (
          <HorizontalBarRechart
            rows={(p.result?.energy_breakdown ?? []).slice(0, 7).map((e: EnergyRow, i: number) => ({
              id: `${e.label}-${i}`,
              name: e.label,
              value: Number(e.mj_per_token.toFixed(1)),
              share: e.share_pct ?? 0,
              color: i === 0 ? "#C2532A" : i === 1 ? "#D97736" : i === 2 ? "#8C5A3C" : "#B5835A",
            }))}
            unit="mJ/tok"
          />
        )}

        {p.view === "roofline" && <RooflinePanel result={p.result} />}
      </CardBody>
    </Card>
  );
}

function SweepRechart({
  sweep, metric, meta,
}: {
  sweep: SweepResponse;
  metric: Metric;
  meta: { label: string; unit: string };
}) {
  const data = useMemo(
    () =>
      sweep.points.map((pt, i) => ({
        x: String(pt.value),
        value: Number(pt[metric] ?? 0),
        compare: sweep.compare_points?.[i] ? Number(sweep.compare_points[i][metric] ?? 0) : undefined,
        binding: pt.binding_label ?? "",
      })),
    [sweep, metric],
  );

  const hasCompare = data.some((d) => d.compare !== undefined);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-semibold text-ink-muted">
          {meta.label} ({meta.unit}) vs. {sweep.param_label || sweep.param}
        </div>
        {sweep.crossover && (
          <Badge tone="rust">
            Knee at {String(sweep.crossover.at_value)}: {sweep.crossover.from} → {sweep.crossover.to}
          </Badge>
        )}
      </div>

      <div className="h-[268px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 16, right: 16, left: 0, bottom: 4 }}>
            <defs>
              <linearGradient id="vlsrRustGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#C2532A" stopOpacity={0.22} />
                <stop offset="100%" stopColor="#C2532A" stopOpacity={0.01} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#EDE5D9" strokeDasharray="3 4" vertical={false} />
            <XAxis
              dataKey="x"
              tick={{ fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }}
              axisLine={{ stroke: "#E8DFD3" }}
              tickLine={false}
            />
            <YAxis
              tick={{ fill: "#8D8175", fontSize: 11, fontFamily: "var(--font-mono)" }}
              axisLine={false}
              tickLine={false}
              width={52}
              tickFormatter={(v) => fmtNum(Number(v), Number(v) >= 100 ? 0 : 1)}
            />
            <Tooltip
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as { value: number; compare?: number; binding: string };
                return (
                  <div className="rounded-xl border border-border bg-ink px-3 py-2 text-xs text-canvas shadow-lg">
                    <div className="font-mono font-semibold">
                      {sweep.param_label || sweep.param} = {label}
                    </div>
                    <div className="mt-1 font-mono text-sm font-bold text-[#F6B497]">
                      {fmtNum(row.value, 1)} {meta.unit}
                    </div>
                    {row.compare !== undefined && (
                      <div className="font-mono text-[11px] text-canvas/70">
                        Compare: {fmtNum(row.compare, 1)} {meta.unit}
                      </div>
                    )}
                    {row.binding && <div className="mt-0.5 text-[11px] text-canvas/75">Bound: {row.binding}</div>}
                  </div>
                );
              }}
            />
            {sweep.crossover && (
              <ReferenceLine
                x={String(sweep.crossover.at_value)}
                stroke="#C2532A"
                strokeDasharray="4 4"
                strokeOpacity={0.75}
                label={{ value: "knee", position: "top", fill: "#C2532A", fontSize: 11, fontWeight: 600 }}
              />
            )}
            {hasCompare && (
              <Area
                type="monotone"
                dataKey="compare"
                stroke="#8D8175"
                strokeWidth={2}
                strokeDasharray="5 4"
                fill="none"
                dot={false}
              />
            )}
            <Area
              type="monotone"
              dataKey="value"
              stroke="#C2532A"
              strokeWidth={2.5}
              fill="url(#vlsrRustGrad)"
              dot={{ r: 4, fill: "#FFFFFF", stroke: "#C2532A", strokeWidth: 2 }}
              activeDot={{ r: 6, fill: "#C2532A", stroke: "#FFFFFF", strokeWidth: 2 }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function HorizontalBarRechart({
  rows, unit, onSelect,
}: {
  rows: Array<{ id: string; name: string; value: number; share: number; color: string }>;
  unit: string;
  onSelect?: (id: string) => void;
}) {
  if (!rows.length) {
    return <div className="grid h-[240px] place-items-center text-sm text-ink-subtle">Breakdown appears after evaluation.</div>;
  }
  return (
    <div className="h-[268px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, left: 12, bottom: 4 }}>
          <CartesianGrid stroke="#EDE5D9" strokeDasharray="3 4" horizontal={false} />
          <XAxis
            type="number"
            tick={{ fill: "#8D8175", fontSize: 11, fontFamily: "var(--font-mono)" }}
            axisLine={{ stroke: "#E8DFD3" }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={150}
            tick={{ fill: "#1F1A17", fontSize: 12 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: "#FDF4EE" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const r = payload[0].payload as { name: string; value: number; share: number };
              return (
                <div className="rounded-xl bg-ink px-3 py-2 text-xs text-canvas shadow-lg">
                  <div className="font-semibold">{r.name}</div>
                  <div className="mt-0.5 font-mono text-[#F6B497]">
                    {fmtNum(r.value, 2)} {unit} {r.share > 0 ? `(${fmtNum(r.share, 1)}%)` : ""}
                  </div>
                </div>
              );
            }}
          />
          <Bar
            dataKey="value"
            radius={[0, 8, 8, 0]}
            barSize={20}
            onClick={(d) => d?.id && onSelect?.(String(d.id))}
            style={{ cursor: onSelect ? "pointer" : "default" }}
          >
            {rows.map((r) => <Cell key={r.id} fill={r.color} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function RooflinePanel({ result }: { result: EvaluateResponse | null }) {
  const data = useMemo(() => {
    const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
    const mem: MemoryRow[] = result?.memory_table ?? [];
    const bw = mem.reduce((m, r) => Math.max(m, Number(r.bandwidth_gb_s ?? 0)), 0);
    const peak = Number(raw.peak_tflops ?? raw.peak_flops_tflops ?? 0);
    if (!bw || !peak) return null;
    const ridge = (peak * 1e3) / bw;
    return {
      bw,
      peak,
      ridge,
      points: [0.25, 1, 4, 16, Math.round(ridge), Math.round(ridge * 4), Math.round(ridge * 12)]
        .filter((v, i, a) => v > 0 && a.indexOf(v) === i)
        .sort((a, b) => a - b)
        .map((ai) => ({
          ai: String(ai),
          ceiling: Number(Math.min(peak, (ai * bw) / 1e3).toFixed(2)),
        })),
    };
  }, [result]);

  if (!data) {
    return (
      <div className="grid h-[240px] place-items-center text-center text-sm text-ink-subtle">
        Roofline envelope requires peak compute (TFLOP/s) and memory bandwidth (GB/s) in the active report.
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-muted">
        <span className="font-semibold">Compute / Memory Roofline Ceiling (TFLOP/s)</span>
        <Badge tone="rust" className="font-mono">
          Ridge {fmtNum(data.ridge, 1)} FLOP/B · {fmtNum(data.peak, 1)} TFLOP/s
        </Badge>
      </div>
      <div className="h-[250px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data.points} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
            <CartesianGrid stroke="#EDE5D9" strokeDasharray="3 4" vertical={false} />
            <XAxis dataKey="ai" tick={{ fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }} axisLine={{ stroke: "#E8DFD3" }} tickLine={false} />
            <YAxis tick={{ fill: "#8D8175", fontSize: 11, fontFamily: "var(--font-mono)" }} axisLine={false} tickLine={false} width={52} />
            <Area type="linear" dataKey="ceiling" stroke="#C2532A" strokeWidth={2.5} fill="#FBECE5" fillOpacity={0.5} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
