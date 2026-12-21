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
import { MiniHardware3D } from "./HardwareStage3D";

type YAxisKey = "tok_s_per_w" | "throughput_tps" | "tok_s_per_mm2";

const Y_AXES: Array<{ id: YAxisKey; label: string; unit: string }> = [
  { id: "tok_s_per_w", label: "tok/s/W", unit: "tok/s/W" },
  { id: "throughput_tps", label: "tok/s", unit: "tok/s" },
  { id: "tok_s_per_mm2", label: "tok/s/mm²", unit: "tok/s/mm²" },
];

const SERIES_COLORS = ["#C2532A", "#1F1A17", "#D4883A", "#7C6A58", "#9E3B24", "#5C5248"];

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
  const [hoverChip, setHoverChip] = useState<string | null>(null);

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
    <div className="flex flex-col gap-5">
      {/* Hardware-instrument Frontier control bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative inline-flex items-center">
            <select
              aria-label="Frontier model"
              value={p.model}
              onChange={(e) => p.onChangeModel(e.target.value)}
              className="cursor-pointer appearance-none rounded-lg border-[1.5px] border-ink bg-surface py-1.5 pr-7 pl-2.5 font-mono text-[11px] font-semibold text-ink shadow-[2px_2px_0_#E4DACB] outline-none hover:border-rust hover:text-rust"
            >
              {p.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}{m.params_b ? ` (${m.params_b}B)` : ""}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-ink-muted" />
          </div>

          <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
            {(["decode", "prefill"] as const).map((ph) => (
              <button
                key={ph}
                type="button"
                onClick={() => p.onChangePhase(ph)}
                className={cn(
                  "rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                  p.phase === ph
                    ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                    : "border-transparent text-ink-muted hover:text-ink",
                )}
              >
                {ph}
              </button>
            ))}
          </div>

          <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
            {[2048, 4096, 16384, 32768].map((ctx) => (
              <button
                key={ctx}
                type="button"
                onClick={() => p.onChangeContext(ctx)}
                className={cn(
                  "rounded-lg border px-2 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                  p.context === ctx
                    ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                    : "border-transparent text-ink-muted hover:text-ink",
                )}
              >
                {ctx >= 1024 ? `${ctx / 1024}k` : ctx}
              </button>
            ))}
          </div>
        </div>

        <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
          {Y_AXES.map((ax) => (
            <button
              key={ax.id}
              type="button"
              onClick={() => setYAxis(ax.id)}
              className={cn(
                "rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                yAxis === ax.id
                  ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                  : "border-transparent text-ink-muted hover:text-ink",
              )}
            >
              {ax.label}
            </button>
          ))}
        </div>
      </div>

      {/* Pareto Frontier Card */}
      <Card className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-rust">
              PARETO FRONTIER // BATCH 1 → 64
            </div>
            <h2 className="mt-0.5 text-base font-bold tracking-tight text-ink">
              Interactivity vs. {yMeta.label}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {series.map((s, idx) => {
              const color = s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length];
              const isHidden = hidden.has(s.id);
              const isHover = hoverChip === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleSeries(s.id)}
                  onMouseEnter={() => setHoverChip(s.id)}
                  onMouseLeave={() => setHoverChip(null)}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-lg border-[1.5px] px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                    isHidden
                      ? "border-border-strong bg-canvas text-ink-subtle opacity-55"
                      : isHover
                        ? "border-rust bg-rust-soft text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                        : "border-ink bg-surface text-ink shadow-[1.5px_1.5px_0_#E4DACB]",
                  )}
                >
                  <span className="h-2 w-2 rounded-full" style={{ background: color }} />
                  {s.short}
                </button>
              );
            })}
            {p.customChipName && (
              <button
                type="button"
                onClick={p.onClearCustom}
                className="rounded-lg border border-rust px-2 py-1 font-mono text-[10px] font-semibold uppercase text-rust hover:bg-rust-soft"
              >
                Clear {p.customChipName}
              </button>
            )}
          </div>
        </div>

        {p.error && <div className="rounded-xl border border-bad bg-bad-soft p-3 font-mono text-xs text-bad">{p.error}</div>}
        {p.loading && !series.length ? (
          <div className="grid h-[280px] place-items-center font-mono text-xs uppercase tracking-wider text-ink-subtle">
            Evaluating architecture frontier…
          </div>
        ) : (
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 22, left: 6 }}>
                <CartesianGrid stroke="#E8DFD3" strokeDasharray="3 4" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name="Interactivity"
                  tick={{ fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "#1F1A17" }}
                  tickLine={false}
                  label={{ value: "Interactivity (tok/s/user)", position: "insideBottom", offset: -12, fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name={yMeta.label}
                  tick={{ fill: "#5C5248", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "#1F1A17" }}
                  tickLine={false}
                />
                <ZAxis range={[56, 56]} />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3", stroke: "#C2532A" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const pt = payload[0].payload as FrontierPoint;
                    return (
                      <div className="rounded-xl border-[1.5px] border-ink bg-surface px-3 py-2.5 font-mono text-xs text-ink shadow-[3px_3px_0_#1F1A17]">
                        <div className="font-bold text-rust">{pt.chip_name} · B={pt.batch}</div>
                        <div className="mt-1 flex gap-3 text-[11px]">
                          <span>{fmtNum(pt.interactivity_tps, 1)} tok/s/u</span>
                          <span>{fmtNum(pt.tok_s_per_w, 2)} tok/s/W</span>
                          <span>{fmtNum(pt.power_w, 1)} W</span>
                        </div>
                        {pt.binding_label && (
                          <div className="mt-1 border-t border-border pt-1 text-[10.5px] text-ink-muted">
                            Bound: {pt.binding_label}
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
                      fillOpacity={hoverChip && hoverChip !== s.id ? 0.2 : 1}
                      line={{
                        stroke: s.color,
                        strokeWidth: hoverChip === s.id ? 3.5 : s.id === "__custom" ? 3 : 2.2,
                        strokeOpacity: hoverChip && hoverChip !== s.id ? 0.2 : 1,
                      }}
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

      {/* Live 3D Architecture Comparison Cards (linked to frontier hover) */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {series.map((s, idx) => {
          const feas = s.points.filter((pt) => pt.feasible);
          const bestInter = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.interactivity_tps ?? 0) > (m.interactivity_tps ?? 0) ? c : m), null);
          const bestTps = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.throughput_tps ?? 0) > (m.throughput_tps ?? 0) ? c : m), null);
          const bestEff = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.tok_s_per_w ?? 0) > (m.tok_s_per_w ?? 0) ? c : m), null);
          const firstPt = bestInter ?? s.points[0];
          const color = s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length];
          const isHover = hoverChip === s.id;
          const isHidden = hidden.has(s.id);

          return (
            <button
              key={s.id}
              type="button"
              onClick={() => firstPt && p.onInspectChip(firstPt)}
              onMouseEnter={() => setHoverChip(s.id)}
              onMouseLeave={() => setHoverChip(null)}
              className={cn(
                "group flex flex-col gap-3 rounded-2xl border-[1.5px] bg-surface p-4 text-left transition-all",
                isHidden && "opacity-45",
                isHover
                  ? "border-rust shadow-[4px_4px_0_#C2532A]"
                  : "border-ink shadow-[3px_3px_0_#E4DACB] hover:border-rust",
              )}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: color }} />
                  <span className="font-mono text-xs font-bold uppercase tracking-wide text-ink">{s.name}</span>
                </div>
                <span className="inline-flex shrink-0 items-center gap-0.5 font-mono text-[10.5px] font-bold uppercase text-rust">
                  3D <ArrowUpRight className="h-3.5 w-3.5" />
                </span>
              </div>

              <MiniHardware3D chipId={s.id} chipName={s.name} accent={isHover} />

              {feas.length > 0 ? (
                <>
                  <div className="grid grid-cols-3 gap-2">
                    <div className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Interactivity</div>
                      <div className="font-mono text-xs font-bold text-rust">{fmtNum(bestInter?.interactivity_tps, 1)} t/s</div>
                    </div>
                    <div className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Efficiency</div>
                      <div className="font-mono text-xs font-bold text-ink">{fmtNum(bestEff?.tok_s_per_w, 2)} /W</div>
                    </div>
                    <div className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Max Tput</div>
                      <div className="font-mono text-xs font-bold text-ink">{fmtNum(bestTps?.throughput_tps, 0)} t/s</div>
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-2 border-t border-dashed border-border-strong pt-2 font-mono text-[10.5px]">
                    <span className="truncate text-ink-muted">{bestInter?.binding_label ?? "—"}</span>
                    <span className="shrink-0 text-ink-subtle">{fmtNum(bestInter?.die_area_mm2, 0)} mm²</span>
                  </div>
                </>
              ) : (
                <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                  Infeasible: {(s.points[0]?.refusal_reason ?? "Exceeds physical capacity").slice(0, 88)}
                </div>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
