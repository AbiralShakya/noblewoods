import { useMemo, useState } from "react";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { FrontierPoint, FrontierResponse, ModelEntry } from "../types";
import { fmtNum } from "../config";
import { Card, cn } from "./ui/primitives";

type YAxisKey = "tok_s_per_w" | "throughput_tps" | "tok_s_per_mm2";

const Y_AXES: Array<{ id: YAxisKey; label: string; unit: string }> = [
  { id: "tok_s_per_w", label: "Efficiency (tok/s/W)", unit: "tok/s/W" },
  { id: "throughput_tps", label: "Total Throughput (tok/s)", unit: "tok/s" },
  { id: "tok_s_per_mm2", label: "Area Density (tok/s/mm²)", unit: "tok/s/mm²" },
];

const SERIES_COLORS = ["#C2532A", "#292524", "#D4883A", "#7C6A58", "#9E3B24", "#B56A45"];

interface Props {
  data: FrontierResponse | null;
  loading: boolean;
  error: string | null;
  models: ModelEntry[];
  model: string;
  phase: string;
  context: number;
  onChangeModel: (m: string) => void;
  onChangePhase: (p: string) => void;
  onChangeContext: (c: number) => void;
  onInspectChip: (pt: FrontierPoint) => void;
  customChipName: string | null;
  onClearCustom: () => void;
}

export function FrontierView(p: Props) {
  const [yAxis, setYAxis] = useState<YAxisKey>("tok_s_per_w");
  const [hidden, setHidden] = useState<Set<string>>(new Set());

  const yMeta = Y_AXES.find((a) => a.id === yAxis)!;
  const series = p.data?.series ?? [];

  const toggleSeries = (id: string) => {
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const chartSeries = useMemo(() => {
    return series
      .map((s, idx) => ({
        ...s,
        color: s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length],
        feasiblePts: s.points
          .filter((pt) => pt.feasible && pt.interactivity_tps != null && pt[yAxis] != null)
          .map((pt) => ({
            ...pt,
            x: Number(pt.interactivity_tps!.toFixed(2)),
            y: Number(Number(pt[yAxis]).toFixed(3)),
          }))
          .sort((a, b) => a.x - b.x),
      }))
      .filter((s) => !hidden.has(s.id));
  }, [series, yAxis, hidden]);

  return (
    <div className="flex flex-col gap-6">
      {/* Control strip directly on warm canvas */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-y border-border/70 py-3.5 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          <div className="relative inline-flex items-center">
            <select
              aria-label="Frontier model"
              value={p.model}
              onChange={(e) => p.onChangeModel(e.target.value)}
              className="cursor-pointer appearance-none rounded-lg py-1 pr-5 pl-1 text-sm font-semibold text-ink outline-none hover:text-rust"
            >
              {p.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}{m.params_b ? ` (${m.params_b}B)` : ""}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute right-0.5 h-3.5 w-3.5 text-ink-subtle" />
          </div>

          <div className="inline-flex rounded-full bg-canvas-subtle p-0.5">
            {(["decode", "prefill"] as const).map((ph) => (
              <button
                key={ph}
                type="button"
                onClick={() => p.onChangePhase(ph)}
                className={cn(
                  "rounded-full px-3 py-1 text-xs font-medium capitalize transition",
                  p.phase === ph ? "bg-surface text-rust font-semibold shadow-xs" : "text-ink-muted hover:text-ink",
                )}
              >
                {ph}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-full bg-canvas-subtle p-0.5">
            {[2048, 4096, 16384, 32768].map((ctx) => (
              <button
                key={ctx}
                type="button"
                onClick={() => p.onChangeContext(ctx)}
                className={cn(
                  "rounded-full px-2.5 py-1 font-mono text-[11px] font-medium transition",
                  p.context === ctx ? "bg-surface text-rust font-semibold shadow-xs" : "text-ink-muted hover:text-ink",
                )}
              >
                {ctx >= 1024 ? `${ctx / 1024}k` : ctx}
              </button>
            ))}
          </div>
        </div>

        <div className="inline-flex rounded-full bg-canvas-subtle p-0.5">
          {Y_AXES.map((ax) => (
            <button
              key={ax.id}
              type="button"
              onClick={() => setYAxis(ax.id)}
              className={cn(
                "rounded-full px-3 py-1 text-xs font-medium transition",
                yAxis === ax.id ? "bg-surface text-rust font-semibold shadow-xs" : "text-ink-muted hover:text-ink",
              )}
            >
              {ax.unit}
            </button>
          ))}
        </div>
      </div>

      {/* Hero Pareto Frontier Card */}
      <Card className="p-6">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold tracking-tight text-ink">
              Interactivity vs. {yMeta.label}
            </h2>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Batch 1 → 64 · Click any chip to inspect
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {series.map((s, idx) => {
              const color = s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length];
              const isHidden = hidden.has(s.id);
              const hasFeas = s.points.some((pt) => pt.feasible);
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleSeries(s.id)}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition",
                    isHidden || !hasFeas
                      ? "border-border bg-surface-soft text-ink-subtle opacity-55"
                      : "border-border bg-surface font-medium text-ink hover:border-border-strong",
                  )}
                >
                  <span className="h-2 w-2 rounded-full" style={{ background: color }} />
                  <span>{s.short}</span>
                </button>
              );
            })}
            {p.customChipName && (
              <button type="button" onClick={p.onClearCustom} className="ml-1 text-xs text-ink-subtle hover:text-rust">
                Remove {p.customChipName}
              </button>
            )}
          </div>
        </div>

        {p.error ? (
          <div className="rounded-xl bg-bad-soft p-4 text-xs text-bad">{p.error}</div>
        ) : p.loading && !p.data ? (
          <div className="grid h-[340px] place-items-center text-sm text-ink-subtle">
            Evaluating architectures across batch sizes…
          </div>
        ) : (
          <div className="h-[340px] w-full transition-opacity" style={{ opacity: p.loading ? 0.55 : 1 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 20, left: 4, bottom: 20 }}>
                <CartesianGrid stroke="#F0E9DF" strokeDasharray="3 4" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name="Interactivity"
                  tick={{ fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "#EAE1D5" }}
                  tickLine={false}
                  label={{ value: "Interactivity (tok/s/user)", position: "bottom", offset: 4, fill: "#8D8175", fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name={yMeta.label}
                  tick={{ fill: "#8D8175", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={false}
                  tickLine={false}
                  width={56}
                  tickFormatter={(v) => fmtNum(Number(v), Number(v) >= 10 ? 0 : 2)}
                />
                <ZAxis range={[56, 56]} />
                <Tooltip
                  cursor={{ stroke: "#D6C8B6", strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const pt = payload[0].payload as FrontierPoint;
                    return (
                      <div className="rounded-xl bg-ink px-3.5 py-2.5 text-xs text-canvas shadow-lg">
                        <div className="font-semibold text-white">
                          {pt.chip_name} · Batch {pt.batch}
                        </div>
                        <div className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono text-[11px]">
                          <span className="text-canvas/70">Interactivity</span>
                          <span className="text-right text-[#F6B497]">{fmtNum(pt.interactivity_tps, 1)} tok/s/u</span>
                          <span className="text-canvas/70">Total</span>
                          <span className="text-right">{fmtNum(pt.throughput_tps, 1)} tok/s</span>
                          <span className="text-canvas/70">Efficiency</span>
                          <span className="text-right">{fmtNum(pt.tok_s_per_w, 3)} tok/s/W</span>
                          <span className="text-canvas/70">Power</span>
                          <span className="text-right">{fmtNum(pt.power_w, 1)} W</span>
                        </div>
                        {pt.binding_label && (
                          <div className="mt-1.5 border-t border-white/15 pt-1 text-[11px] text-canvas/80">
                            Bound by {pt.binding_label}
                          </div>
                        )}
                      </div>
                    );
                  }}
                />
                {chartSeries.map((s) =>
                  s.feasiblePts.length > 0 ? (
                    <Scatter
                      key={s.id}
                      name={s.short}
                      data={s.feasiblePts}
                      fill={s.color}
                      line={{ stroke: s.color, strokeWidth: s.id === "__custom" ? 3 : 2.2 }}
                      onClick={(node) => node?.payload && p.onInspectChip(node.payload as FrontierPoint)}
                      style={{ cursor: "pointer" }}
                    />
                  ) : null,
                )}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      {/* Clean Architecture Comparison Table */}
      <Card className="overflow-hidden p-6">
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-border text-left text-xs font-medium text-ink-subtle">
                <th className="py-2.5 pr-4">Architecture</th>
                <th className="px-3 py-2.5 text-right">Peak Interactivity</th>
                <th className="px-3 py-2.5 text-right">Max Throughput</th>
                <th className="px-3 py-2.5 text-right">Peak Efficiency</th>
                <th className="px-3 py-2.5 text-right">Die Area</th>
                <th className="px-3 py-2.5">Primary Limit</th>
                <th className="py-2.5 pl-3" />
              </tr>
            </thead>
            <tbody className="divide-y divide-canvas-subtle">
              {series.map((s, idx) => {
                const feas = s.points.filter((pt) => pt.feasible);
                const bestInter = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.interactivity_tps ?? 0) > (m.interactivity_tps ?? 0) ? c : m), null);
                const bestTps = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.throughput_tps ?? 0) > (m.throughput_tps ?? 0) ? c : m), null);
                const bestEff = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.tok_s_per_w ?? 0) > (m.tok_s_per_w ?? 0) ? c : m), null);
                const firstPt = bestInter ?? s.points[0];
                const color = s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length];

                return (
                  <tr
                    key={s.id}
                    onClick={() => firstPt && p.onInspectChip(firstPt)}
                    className="cursor-pointer transition hover:bg-surface-tint/60"
                  >
                    <td className="py-3.5 pr-4">
                      <div className="flex items-center gap-2.5">
                        <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: color }} />
                        <span className="font-medium text-ink">{s.name}</span>
                      </div>
                    </td>
                    {feas.length > 0 ? (
                      <>
                        <td className="px-3 py-3.5 text-right font-mono text-xs tabular-nums text-rust font-semibold">
                          {fmtNum(bestInter?.interactivity_tps, 1)} tok/s/u
                        </td>
                        <td className="px-3 py-3.5 text-right font-mono text-xs tabular-nums text-ink">
                          {fmtNum(bestTps?.throughput_tps, 1)} tok/s
                        </td>
                        <td className="px-3 py-3.5 text-right font-mono text-xs tabular-nums text-ink">
                          {fmtNum(bestEff?.tok_s_per_w, 3)} tok/s/W
                        </td>
                        <td className="px-3 py-3.5 text-right font-mono text-xs tabular-nums text-ink-muted">
                          {fmtNum(bestInter?.die_area_mm2, 0)} mm²
                        </td>
                        <td className="px-3 py-3.5 text-xs text-ink-muted">
                          {bestInter?.binding_label ?? "—"}
                        </td>
                      </>
                    ) : (
                      <td colSpan={5} className="px-3 py-3.5 text-xs text-ink-subtle">
                        Infeasible — {(s.points[0]?.refusal_reason ?? "Exceeds physical capacity").slice(0, 96)}
                      </td>
                    )}
                    <td className="py-3.5 pl-3 text-right">
                      <span className="inline-flex items-center gap-0.5 text-xs font-medium text-rust">
                        Inspect <ArrowUpRight className="h-3.5 w-3.5" />
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
