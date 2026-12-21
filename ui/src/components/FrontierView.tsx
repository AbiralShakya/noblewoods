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
import type { FrontierPoint, FrontierResponse, FrontierSeries, ModelEntry } from "../types";
import { fmtNum } from "../config";
import { Card, cn } from "./ui/primitives";
import { MiniHardware3D, type StageLens } from "./HardwareStage3D";
import type { StageTab } from "./PrimaryStage";

type YAxisKey = "tok_s_per_w" | "throughput_tps" | "tok_s_per_mm2";
type CompareLens = "performance" | "side_by_side" | "area" | "power_thermal";

const Y_AXES: Array<{ id: YAxisKey; label: string; unit: string }> = [
  { id: "tok_s_per_w", label: "tok/s/W", unit: "tok/s/W" },
  { id: "throughput_tps", label: "tok/s", unit: "tok/s" },
  { id: "tok_s_per_mm2", label: "tok/s/mm²", unit: "tok/s/mm²" },
];

const COMPARE_LENSES: Array<{ id: CompareLens; label: string }> = [
  { id: "performance", label: "Performance" },
  { id: "side_by_side", label: "Side-by-Side 3D" },
  { id: "area", label: "Area & Floorplan" },
  { id: "power_thermal", label: "Power & Thermal" },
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
  onInspectChip: (pt: FrontierPoint, targetTab?: StageTab) => void;
  customChipName: string | null;
  onClearCustom: () => void;
}

function summarizeSeries(s: FrontierSeries) {
  const feas = s.points.filter((pt) => pt.feasible);
  const bestInter = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.interactivity_tps ?? 0) > (m.interactivity_tps ?? 0) ? c : m), null);
  const bestTps = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.throughput_tps ?? 0) > (m.throughput_tps ?? 0) ? c : m), null);
  const bestEff = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.tok_s_per_w ?? 0) > (m.tok_s_per_w ?? 0) ? c : m), null);
  const firstPt = bestInter ?? s.points[0];
  const area = bestInter?.die_area_mm2 ?? firstPt?.die_area_mm2 ?? null;
  const power = bestInter?.power_w ?? firstPt?.power_w ?? null;
  const wPerMm2 = area && power ? power / area : null;
  return { feas, bestInter, bestTps, bestEff, firstPt, area, power, wPerMm2 };
}

function fmtDelta(a?: number | null, b?: number | null, higherIsBetter = true) {
  if (a == null || b == null || !Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-9) return null;
  const pct = ((b - a) / Math.abs(a)) * 100;
  if (Math.abs(pct) < 0.2) return { text: "0%", good: false };
  const sign = pct > 0 ? "+" : "";
  const good = (pct > 0) === higherIsBetter;
  return { text: `${sign}${pct.toFixed(1)}%`, good };
}

export function FrontierView(p: Props) {
  const [compareLens, setCompareLens] = useState<CompareLens>("performance");
  const [yAxis, setYAxis] = useState<YAxisKey>("tok_s_per_w");
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [hoverChip, setHoverChip] = useState<string | null>(null);

  // Side-by-Side 3D state
  const series = p.data?.series ?? [];
  const [chipAId, setChipAId] = useState<string>("");
  const [chipBId, setChipBId] = useState<string>("");
  const [sbsLens, setSbsLens] = useState<StageLens>("bottleneck");
  const [sbsExplode, setSbsExplode] = useState(false);

  const chipA = series.find((s) => s.id === chipAId) ?? series[0] ?? null;
  const chipB = series.find((s) => s.id === chipBId) ?? series[1] ?? series[0] ?? null;

  const yMeta = Y_AXES.find((a) => a.id === yAxis)!;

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

  const maxArea = useMemo(() => Math.max(...series.map((s) => summarizeSeries(s).area ?? 0), 1), [series]);
  const maxPower = useMemo(() => Math.max(...series.map((s) => summarizeSeries(s).power ?? 0), 1), [series]);

  return (
    <div className="flex flex-col gap-5">
      {/* Multi-design comparison toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex flex-wrap gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
          {COMPARE_LENSES.map((l) => (
            <button
              key={l.id}
              type="button"
              onClick={() => setCompareLens(l.id)}
              className={cn(
                "rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase tracking-wide transition",
                compareLens === l.id
                  ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                  : "border-transparent text-ink-muted hover:text-ink",
              )}
            >
              {l.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative inline-flex items-center">
            <select
              aria-label="Workload model"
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
      </div>

      {p.error && <div className="rounded-xl border-[1.5px] border-bad bg-bad-soft p-3 font-mono text-xs text-bad">{p.error}</div>}

      {/* LENS 1: Performance Scaling + Linked 3D Architecture Cards */}
      {compareLens === "performance" && (
        <>
          <Card className="p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-rust">
                  BATCH 1 → 64 SCALING
                </div>
                <h2 className="mt-0.5 text-base font-bold tracking-tight text-ink">
                  Interactivity vs. {yMeta.label}
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-0.5 shadow-[2px_2px_0_#E4DACB]">
                  {Y_AXES.map((ax) => (
                    <button
                      key={ax.id}
                      type="button"
                      onClick={() => setYAxis(ax.id)}
                      className={cn(
                        "rounded-lg border px-2 py-1 font-mono text-[10px] font-semibold uppercase transition",
                        yAxis === ax.id
                          ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                          : "border-transparent text-ink-muted hover:text-ink",
                      )}
                    >
                      {ax.label}
                    </button>
                  ))}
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
                          "inline-flex items-center gap-1.5 rounded-lg border-[1.5px] px-2 py-1 font-mono text-[10px] font-semibold uppercase transition",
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
            </div>

            {p.loading && !series.length ? (
              <div className="grid h-[260px] place-items-center font-mono text-xs uppercase tracking-wider text-ink-subtle">
                Evaluating designs…
              </div>
            ) : (
              <div className="h-[280px] w-full">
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

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {series.map((s, idx) => {
              const sum = summarizeSeries(s);
              const color = s.id === "__custom" ? "#C2532A" : SERIES_COLORS[idx % SERIES_COLORS.length];
              const isHover = hoverChip === s.id;
              const isHidden = hidden.has(s.id);

              return (
                <div
                  key={s.id}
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
                  <button
                    type="button"
                    onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                    className="flex flex-col gap-2.5 text-left"
                  >
                    <div className="flex w-full items-start justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: color }} />
                        <span className="font-mono text-xs font-bold uppercase tracking-wide text-ink group-hover:text-rust">{s.name}</span>
                      </div>
                      <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-rust" />
                    </div>
                    <MiniHardware3D chipId={s.id} chipName={s.name} accent={isHover} />
                  </button>

                  {sum.feas.length > 0 ? (
                    <>
                      <div className="grid grid-cols-3 gap-2">
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "sweep")}
                          className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5 text-left transition hover:border-rust hover:bg-rust-soft/40"
                        >
                          <div className="font-mono text-[9px] uppercase text-ink-subtle">Interactivity</div>
                          <div className="font-mono text-xs font-bold text-rust">{fmtNum(sum.bestInter?.interactivity_tps, 1)} t/s</div>
                        </button>
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "energy")}
                          className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5 text-left transition hover:border-rust hover:bg-rust-soft/40"
                        >
                          <div className="font-mono text-[9px] uppercase text-ink-subtle">Efficiency</div>
                          <div className="font-mono text-xs font-bold text-ink">{fmtNum(sum.bestEff?.tok_s_per_w, 2)} /W</div>
                        </button>
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "sweep")}
                          className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5 text-left transition hover:border-rust hover:bg-rust-soft/40"
                        >
                          <div className="font-mono text-[9px] uppercase text-ink-subtle">Max Tput</div>
                          <div className="font-mono text-xs font-bold text-ink">{fmtNum(sum.bestTps?.throughput_tps, 0)} t/s</div>
                        </button>
                      </div>
                      <div className="flex items-center justify-between gap-2 border-t border-dashed border-border-strong pt-2 font-mono text-[10.5px]">
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                          className="truncate text-ink-muted hover:text-rust"
                        >
                          {sum.bestInter?.binding_label ?? "—"}
                        </button>
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "floorplan")}
                          className="shrink-0 text-ink-subtle hover:text-rust"
                        >
                          {fmtNum(sum.area, 0)} mm²
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                      Infeasible: {(s.points[0]?.refusal_reason ?? "Exceeds physical capacity").slice(0, 88)}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* LENS 2: Side-by-Side 3D Design Diff */}
      {compareLens === "side_by_side" && chipA && chipB && (() => {
        const sumA = summarizeSeries(chipA);
        const sumB = summarizeSeries(chipB);
        const dInter = fmtDelta(sumA.bestInter?.interactivity_tps, sumB.bestInter?.interactivity_tps, true);
        const dEff = fmtDelta(sumA.bestEff?.tok_s_per_w, sumB.bestEff?.tok_s_per_w, true);
        const dPower = fmtDelta(sumA.power, sumB.power, false);
        const dArea = fmtDelta(sumA.area, sumB.area, false);

        return (
          <Card className="p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b-[1.5px] border-dashed border-border-strong pb-4">
              <div className="inline-flex flex-wrap gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
                {(["bottleneck", "thermal", "floorplan", "memory"] as StageLens[]).map((ln) => (
                  <button
                    key={ln}
                    type="button"
                    onClick={() => setSbsLens(ln)}
                    className={cn(
                      "rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                      sbsLens === ln
                        ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                        : "border-transparent text-ink-muted hover:text-ink",
                    )}
                  >
                    {ln}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setSbsExplode((v) => !v)}
                className={cn(
                  "rounded-lg border-[1.5px] border-ink px-3 py-1.5 font-mono text-[10.5px] font-semibold uppercase shadow-[2px_2px_0_#E4DACB] transition",
                  sbsExplode ? "bg-rust text-[#FAF7F2]" : "bg-surface text-ink hover:text-rust",
                )}
              >
                Explode Both
              </button>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              {[{ label: "Design A", s: chipA, sum: sumA, setId: setChipAId }, { label: "Design B", s: chipB, sum: sumB, setId: setChipBId }].map((side) => (
                <div key={side.label} className="flex flex-col gap-3 rounded-xl border-[1.5px] border-ink bg-canvas p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-rust">{side.label}</span>
                    <div className="relative inline-flex items-center">
                      <select
                        value={side.s.id}
                        onChange={(e) => side.setId(e.target.value)}
                        className="cursor-pointer appearance-none rounded-lg border-[1.5px] border-ink bg-surface py-1 pr-7 pl-2.5 font-mono text-[11px] font-semibold text-ink shadow-[2px_2px_0_#E4DACB] outline-none"
                      >
                        {series.map((opt) => <option key={opt.id} value={opt.id}>{opt.name}</option>)}
                      </select>
                      <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-ink-muted" />
                    </div>
                  </div>

                  <MiniHardware3D chipId={side.s.id} chipName={side.s.name} lens={sbsLens} exploded={sbsExplode} tall accent />

                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                    <div className="rounded-lg border border-border-strong bg-surface px-2.5 py-2">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Interactivity</div>
                      <div className="font-mono text-sm font-bold text-rust">{fmtNum(side.sum.bestInter?.interactivity_tps, 1)}</div>
                    </div>
                    <div className="rounded-lg border border-border-strong bg-surface px-2.5 py-2">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">tok/s/W</div>
                      <div className="font-mono text-sm font-bold text-ink">{fmtNum(side.sum.bestEff?.tok_s_per_w, 2)}</div>
                    </div>
                    <div className="rounded-lg border border-border-strong bg-surface px-2.5 py-2">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Power</div>
                      <div className="font-mono text-sm font-bold text-ink">{fmtNum(side.sum.power, 1)} W</div>
                    </div>
                    <div className="rounded-lg border border-border-strong bg-surface px-2.5 py-2">
                      <div className="font-mono text-[9px] uppercase text-ink-subtle">Die Area</div>
                      <div className="font-mono text-sm font-bold text-ink">{fmtNum(side.sum.area, 0)} mm²</div>
                    </div>
                  </div>

                  <div className="flex items-center justify-between border-t border-dashed border-border-strong pt-2 font-mono text-[11px]">
                    <span className="text-ink-muted">Limit: <strong className="text-ink">{side.sum.bestInter?.binding_label ?? "—"}</strong></span>
                    <button
                      type="button"
                      onClick={() => side.sum.firstPt && p.onInspectChip(side.sum.firstPt, sbsLens)}
                      className="inline-flex items-center gap-0.5 font-bold uppercase text-rust hover:underline"
                    >
                      Open 3D <ArrowUpRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>

            {/* Signed Delta Strip (B vs A) */}
            <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border-[1.5px] border-ink bg-surface p-3.5 sm:grid-cols-4">
              {[
                { k: "Δ Interactivity", d: dInter },
                { k: "Δ Efficiency", d: dEff },
                { k: "Δ Power", d: dPower },
                { k: "Δ Die Area", d: dArea },
              ].map((item) => (
                <div key={item.k} className="flex flex-col gap-0.5">
                  <span className="font-mono text-[10px] uppercase text-ink-subtle">{item.k} (B vs A)</span>
                  <span className={cn("font-mono text-base font-bold", item.d?.good ? "text-rust" : "text-ink")}>
                    {item.d ? item.d.text : "—"}
                  </span>
                </div>
              ))}
            </div>
          </Card>
        );
      })()}

      {/* LENS 3: Area & Floorplan Comparison */}
      {compareLens === "area" && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {series.map((s) => {
            const sum = summarizeSeries(s);
            const pct = sum.area ? Math.max(4, (sum.area / maxArea) * 100) : 0;
            return (
              <Card key={s.id} className="flex flex-col gap-3 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-bold uppercase text-ink">{s.name}</span>
                  <span className="font-mono text-xs font-bold text-rust">{fmtNum(sum.area, 0)} mm²</span>
                </div>
                <MiniHardware3D chipId={s.id} chipName={s.name} lens="floorplan" />
                <div className="flex flex-col gap-1">
                  <div className="flex justify-between font-mono text-[10px] uppercase text-ink-subtle">
                    <span>Relative Die Footprint</span>
                    <span>{fmtNum(sum.bestInter?.tok_s_per_mm2, 3)} tok/s/mm²</span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
                    <div
                      className="h-full"
                      style={{
                        width: `${pct}%`,
                        background: "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)",
                      }}
                    />
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "floorplan")}
                  className="mt-auto inline-flex items-center justify-end gap-0.5 font-mono text-[10.5px] font-bold uppercase text-rust hover:underline"
                >
                  Inspect Floorplan <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </Card>
            );
          })}
        </div>
      )}

      {/* LENS 4: Power & Thermal Comparison */}
      {compareLens === "power_thermal" && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {series.map((s) => {
            const sum = summarizeSeries(s);
            const pPct = sum.power ? Math.max(4, (sum.power / maxPower) * 100) : 0;
            const overAir = (sum.wPerMm2 ?? 0) > 0.5;
            return (
              <Card key={s.id} className="flex flex-col gap-3 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-bold uppercase text-ink">{s.name}</span>
                  <span className="font-mono text-xs font-bold text-rust">{fmtNum(sum.power, 1)} W</span>
                </div>
                <MiniHardware3D chipId={s.id} chipName={s.name} lens="thermal" />
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                    <div className="font-mono text-[9px] uppercase text-ink-subtle">Power Density</div>
                    <div className={cn("font-mono text-xs font-bold", overAir ? "text-bad" : "text-ink")}>
                      {sum.wPerMm2 != null ? `${sum.wPerMm2.toFixed(3)} W/mm²` : "—"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                    <div className="font-mono text-[9px] uppercase text-ink-subtle">Energy / Tok</div>
                    <div className="font-mono text-xs font-bold text-ink">
                      {sum.bestInter?.energy_j_per_token != null ? `${sum.bestInter.energy_j_per_token.toFixed(2)} J` : "—"}
                    </div>
                  </div>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
                  <div
                    className="h-full"
                    style={{
                      width: `${pPct}%`,
                      background: overAir
                        ? "repeating-linear-gradient(45deg, #B8382B, #B8382B 3px, #D25346 3px, #D25346 5px)"
                        : "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)",
                    }}
                  />
                </div>
                <button
                  type="button"
                  onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "thermal")}
                  className="mt-auto inline-flex items-center justify-end gap-0.5 font-mono text-[10.5px] font-bold uppercase text-rust hover:underline"
                >
                  Open HotSpot Thermal <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
