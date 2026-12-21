import { useMemo, useState } from "react";
import { ArrowUpDown, Calculator, Plus, RotateCcw, Undo2, X } from "lucide-react";
import type { FrontierPoint, FrontierResponse, FrontierSeries, HardwarePreset, ModelEntry } from "../types";
import type { StageTab } from "./PrimaryStage";
import { fmtNum } from "../config";
import {
  METRIC_CATALOG,
  makeFormulaMetric,
  metricById,
  type MetricDef,
} from "../canvasPrompt";
import { InstrumentLoader, MenuSelect, ThreeBarSpinner, cn } from "./ui/primitives";
import { InstrumentScalingChart, SeriesGlyph, seriesStyleFor } from "./InstrumentCharts";

export type CompareLens = "performance" | "area" | "power_thermal" | "memory";

const FORMULA_HINTS = ["throughput", "interactivity", "power", "area", "energy", "step_ms", "mem_bw", "mem_cap"];

interface Props {
  data: FrontierResponse | null;
  loading: boolean;
  error: string | null;
  model: string;
  phase: string;
  context: number;
  models: ModelEntry[];
  presets: HardwarePreset[];
  activeChips: string[];
  lens: CompareLens;
  onChangeLens: (l: CompareLens) => void;
  yMetric: string;
  onChangeYMetric: (id: string) => void;
  pinnedMetrics: string[];
  customMetrics: MetricDef[];
  onPinMetric: (id: string) => void;
  onUnpinMetric: (id: string) => void;
  onAddFormula: (m: MetricDef) => void;
  onAddChip: (id: string) => void;
  onRemoveChip: (id: string) => void;
  canUndo: boolean;
  onUndo: () => void;
  canReset: boolean;
  onReset: () => void;
  onChangeModel: (m: string) => void;
  onChangePhase: (p: string) => void;
  onChangeContext: (c: number) => void;
  onInspectChip: (pt: FrontierPoint, targetTab?: StageTab) => void;
}

const COMPARE_LENSES: Array<{ id: CompareLens; label: string; inspectTab: StageTab }> = [
  { id: "performance", label: "Performance", inspectTab: "bottleneck" },
  { id: "area", label: "Area & Utilization", inspectTab: "floorplan" },
  { id: "power_thermal", label: "Power & Thermal", inspectTab: "thermal" },
  { id: "memory", label: "Memory Hierarchy", inspectTab: "memory" },
];

function summarizeSeries(s: FrontierSeries) {
  const feasiblePts = s.points.filter((pt) => pt.feasible);
  const b1 = feasiblePts.find((pt) => pt.batch === 1) ?? feasiblePts[0] ?? s.points[0];
  const peak = feasiblePts.reduce<FrontierPoint | null>(
    (best, pt) => ((pt.throughput_tps ?? 0) > (best?.throughput_tps ?? -1) ? pt : best),
    null,
  );
  const firstRefusal = s.points.find((pt) => !pt.feasible && pt.refusal_reason)?.refusal_reason ?? null;
  return {
    b1,
    peak,
    feasible: feasiblePts.length > 0,
    refusal: firstRefusal,
    area: b1?.die_area_mm2 ?? peak?.die_area_mm2 ?? null,
    power: b1?.power_w ?? peak?.power_w ?? null,
    onDiePower: b1?.power_on_die_w ?? peak?.power_on_die_w ?? null,
    powerDensity: b1?.power_density_w_mm2 ?? peak?.power_density_w_mm2 ?? null,
    maxWmm2: b1?.max_w_per_mm2 ?? peak?.max_w_per_mm2 ?? null,
    coolingC: b1?.cooling_limit_c ?? peak?.cooling_limit_c ?? null,
    freqGhz: b1?.freq_ghz ?? peak?.freq_ghz ?? null,
    memBw: b1?.memory_bw_gb_s ?? peak?.memory_bw_gb_s ?? null,
    memCap: b1?.memory_cap_gb ?? peak?.memory_cap_gb ?? null,
    memTech: b1?.memory_tech ?? peak?.memory_tech ?? null,
    areaBreakdown: b1?.area_breakdown ?? peak?.area_breakdown ?? null,
    binding: b1?.binding_label ?? peak?.binding_label ?? null,
    thermalLabel: b1?.thermal_label ?? peak?.thermal_label ?? null,
  };
}

function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps)) return "—";
  return gbps >= 1000 ? `${(gbps / 1000).toFixed(2)} TB/s` : `${Math.round(gbps)} GB/s`;
}

function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb)) return "—";
  return gb >= 1 ? `${gb >= 100 ? Math.round(gb) : gb.toFixed(1)} GB` : `${Math.round(gb * 1024)} MB`;
}

function fmtDeltaPct(cur?: number | null, ref?: number | null, higherIsBetter = true) {
  if (cur == null || ref == null || !Number.isFinite(cur) || !Number.isFinite(ref) || Math.abs(ref) < 1e-12) return null;
  const pct = ((cur - ref) / Math.abs(ref)) * 100;
  if (Math.abs(pct) < 0.5) return { text: "0%", good: true, flat: true };
  return {
    text: `${pct > 0 ? "+" : ""}${Math.round(pct)}%`,
    good: (pct > 0) === higherIsBetter,
    flat: false,
  };
}

function cleanRefusal(raw?: string | null): string {
  if (!raw) return "Configuration exceeds hardware constraints";
  if (/fits in no memory level/i.test(raw)) return "Exceeds on-chip memory capacity";
  return raw.replace(/\s*\(set [^)]+\)/gi, "").slice(0, 72);
}

type SortKey = "name" | "throughput" | "interactivity" | "power" | "energy" | "area" | "memBw";

export function FrontierView(p: Props) {
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [hoverChip, setHoverChip] = useState<string | null>(null);
  const [refChipId, setRefChipId] = useState<string | null>(null);
  const [formulaOpen, setFormulaOpen] = useState(false);
  const [formulaDraft, setFormulaDraft] = useState("");
  const [formulaErr, setFormulaErr] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("throughput");
  const [sortAsc, setSortAsc] = useState(false);

  const series = p.data?.series ?? [];
  const allMetrics = useMemo(() => [...METRIC_CATALOG, ...p.customMetrics], [p.customMetrics]);
  const yMeta = metricById(p.yMetric, p.customMetrics);
  const refSeries = refChipId ? series.find((s) => s.id === refChipId) ?? null : null;
  const refSum = useMemo(() => (refSeries ? summarizeSeries(refSeries) : null), [refSeries]);

  const addableChips = useMemo(
    () =>
      p.presets
        .filter((h) => h.llm_ready !== false && !p.activeChips.includes(h.id))
        .map((h) => ({ value: h.id, label: h.name })),
    [p.presets, p.activeChips],
  );
  const addableMetrics = useMemo(
    () =>
      allMetrics
        .filter((m) => !p.pinnedMetrics.includes(m.id))
        .map((m) => ({ value: m.id, label: m.label })),
    [allMetrics, p.pinnedMetrics],
  );

  const submitFormula = () => {
    const built = makeFormulaMetric(formulaDraft);
    if (!built) {
      setFormulaErr("Invalid expression. Use +, -, *, /, ^, () with primitive names.");
      return;
    }
    setFormulaErr(null);
    p.onAddFormula(built);
    setFormulaDraft("");
    setFormulaOpen(false);
  };

  const toggleSeries = (id: string) => {
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortAsc((v) => !v);
    else { setSortKey(k); setSortAsc(k === "name"); }
  };

  const rows = useMemo(() => {
    const mapped = series.map((s, idx) => ({
      s,
      idx,
      style: seriesStyleFor(idx, s.id === "__custom"),
      sum: summarizeSeries(s),
    }));
    mapped.sort((a, b) => {
      const dir = sortAsc ? 1 : -1;
      if (sortKey === "name") return a.s.name.localeCompare(b.s.name) * dir;
      const val = (r: typeof a) => {
        if (sortKey === "throughput") return r.sum.peak?.throughput_tps ?? -1;
        if (sortKey === "interactivity") return r.sum.b1?.interactivity_tps ?? -1;
        if (sortKey === "power") return r.sum.power ?? -1;
        if (sortKey === "energy") return r.sum.b1?.energy_j_per_token ?? -1;
        if (sortKey === "area") return r.sum.area ?? -1;
        return r.sum.memBw ?? -1;
      };
      return (val(a) - val(b)) * dir;
    });
    return mapped;
  }, [series, sortKey, sortAsc]);

  const activeLensMeta = COMPARE_LENSES.find((l) => l.id === p.lens) ?? COMPARE_LENSES[0];
  const maxArea = Math.max(...rows.map((r) => r.sum.area ?? 0), 1);
  const maxPower = Math.max(...rows.map((r) => r.sum.power ?? 0), 1);
  const maxMemBw = Math.max(...rows.map((r) => r.sum.memBw ?? 0), 1);

  return (
    <div className="flex min-h-0 w-full flex-1 flex-col overflow-hidden lg:flex-row">
      {/* LEFT DOCKED NAVIGATOR (Vivado Flow Navigator / Design Sources Tree) */}
      <aside className="flex w-full shrink-0 flex-col overflow-y-auto border-b border-border bg-[#F3F4F6] lg:w-[272px] lg:border-r lg:border-b-0">
        {/* Section 1: Workload */}
        <div className="border-b border-border px-3 py-2.5">
          <div className="mb-2 text-[10.5px] font-semibold uppercase tracking-wider text-ink-subtle">Workload</div>
          <div className="flex flex-col gap-2">
            <MenuSelect
              ariaLabel="Workload model"
              className="w-full"
              value={p.model}
              onChange={p.onChangeModel}
              options={p.models.map((m) => ({ value: m.id, label: m.name }))}
              loading={p.models.length === 0}
              loadingText="Loading models…"
            />
            <div className="grid grid-cols-2 rounded-[2px] border border-border-strong bg-surface p-0.5">
              {(["decode", "prefill"] as const).map((ph) => (
                <button
                  key={ph}
                  type="button"
                  onClick={() => p.onChangePhase(ph)}
                  className={cn(
                    "h-6 rounded-[1px] text-[11px] font-medium capitalize transition-colors",
                    p.phase === ph ? "bg-rust text-white" : "text-ink-muted hover:text-ink",
                  )}
                >
                  {ph}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-4 gap-1">
              {[2048, 4096, 16384, 32768].map((ctx) => (
                <button
                  key={ctx}
                  type="button"
                  onClick={() => p.onChangeContext(ctx)}
                  className={cn(
                    "h-6 rounded-[2px] border font-mono text-[10.5px] transition-colors",
                    p.context === ctx
                      ? "border-rust bg-rust-soft font-semibold text-rust"
                      : "border-border bg-surface text-ink-muted hover:text-ink",
                  )}
                >
                  {ctx >= 1024 ? `${ctx / 1024}k` : ctx}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Section 2: Active Target Designs */}
        <div className="flex-1 border-b border-border px-3 py-2.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[10.5px] font-semibold uppercase tracking-wider text-ink-subtle">
              Target Suite ({series.length || p.activeChips.length})
            </span>
            {p.loading && <ThreeBarSpinner className="text-rust" />}
          </div>

          <div className="flex flex-col gap-0.5">
            {series.map((s, idx) => {
              const st = seriesStyleFor(idx, s.id === "__custom");
              const isHidden = hidden.has(s.id);
              const isRef = refChipId === s.id;
              const sum = summarizeSeries(s);
              return (
                <div
                  key={s.id}
                  onMouseEnter={() => setHoverChip(s.id)}
                  onMouseLeave={() => setHoverChip(null)}
                  className={cn(
                    "group flex items-center justify-between gap-1.5 rounded-[2px] px-1.5 py-1 text-[11.5px] transition-colors",
                    hoverChip === s.id ? "bg-rust-soft" : "hover:bg-canvas-subtle",
                    isHidden && "opacity-50",
                  )}
                >
                  <div className="flex min-w-0 items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={!isHidden}
                      onChange={() => toggleSeries(s.id)}
                      className="h-3 w-3 shrink-0 accent-rust"
                      title="Toggle visibility on chart"
                    />
                    <SeriesGlyph style={st} size={9} />
                    <button
                      type="button"
                      disabled={!sum.feasible}
                      onClick={() => { if (sum.feasible && sum.b1) p.onInspectChip(sum.b1, activeLensMeta.inspectTab); }}
                      className={cn(
                        "truncate text-left font-medium",
                        sum.feasible ? "text-ink hover:text-rust hover:underline" : "cursor-not-allowed text-ink-subtle line-through",
                      )}
                      title={sum.feasible ? `Inspect ${s.name}` : cleanRefusal(sum.refusal)}
                    >
                      {s.short}
                    </button>
                  </div>
                  <div className="flex shrink-0 items-center gap-0.5">
                    {sum.feasible && (
                      <button
                        type="button"
                        onClick={() => setRefChipId((cur) => (cur === s.id ? null : s.id))}
                        className={cn(
                          "rounded-[2px] px-1 py-0.5 font-mono text-[9.5px] font-semibold",
                          isRef ? "bg-rust text-white" : "text-ink-subtle hover:bg-border/60 hover:text-ink",
                        )}
                        title={isRef ? "Clear reference baseline" : "Set as reference for Δ columns"}
                      >
                        {isRef ? "REF" : "Δ"}
                      </button>
                    )}
                    {p.activeChips.length > 1 && s.id !== "__custom" && (
                      <button
                        type="button"
                        onClick={() => p.onRemoveChip(s.id)}
                        className="rounded-[2px] p-0.5 text-ink-subtle opacity-0 transition group-hover:opacity-100 hover:text-bad"
                        title={`Remove ${s.short}`}
                      >
                        <X className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {addableChips.length > 0 && (
            <div className="mt-2">
              <MenuSelect
                ariaLabel="Add hardware target"
                className="w-full"
                value=""
                placeholder="+ Add Target Architecture"
                onChange={(id) => { if (id) p.onAddChip(id); }}
                options={addableChips}
                searchable
              />
            </div>
          )}
        </div>

        {/* Section 3: Plot Y-Axis & Derived Metrics (Performance lens) */}
        {p.lens === "performance" && (
          <div className="border-b border-border px-3 py-2.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[10.5px] font-semibold uppercase tracking-wider text-ink-subtle">Metrics & Formulas</span>
              <button
                type="button"
                onClick={() => { setFormulaOpen((v) => !v); setFormulaErr(null); }}
                className={cn(
                  "inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] font-medium",
                  formulaOpen ? "border-rust bg-rust text-white" : "border-border-strong bg-surface text-ink-muted hover:text-ink",
                )}
              >
                <Calculator className="h-2.5 w-2.5" /> f(x)
              </button>
            </div>
            <div className="flex flex-col gap-2">
              <label className="flex flex-col gap-1">
                <span className="text-[10.5px] text-ink-subtle">Plot Y-Axis</span>
                <MenuSelect
                  ariaLabel="Plot Y-axis metric"
                  className="w-full"
                  value={p.yMetric}
                  onChange={p.onChangeYMetric}
                  options={allMetrics.map((m) => ({ value: m.id, label: m.label }))}
                />
              </label>

              {addableMetrics.length > 0 && (
                <MenuSelect
                  ariaLabel="Add table column"
                  className="w-full"
                  value=""
                  placeholder="+ Add Table Column"
                  onChange={(id) => { if (id) p.onPinMetric(id); }}
                  options={addableMetrics}
                  searchable
                />
              )}

              {p.pinnedMetrics.length > 0 && (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {p.pinnedMetrics.map((mid) => {
                    const m = metricById(mid, p.customMetrics);
                    return (
                      <span key={mid} className="inline-flex items-center gap-1 rounded-[2px] border border-border-strong bg-surface px-1.5 py-0.5 font-mono text-[10px] text-ink">
                        {m.shortLabel}
                        <button type="button" onClick={() => p.onUnpinMetric(mid)} className="text-ink-subtle hover:text-bad">
                          <X className="h-2.5 w-2.5" />
                        </button>
                      </span>
                    );
                  })}
                </div>
              )}

              {formulaOpen && (
                <div className="mt-1 flex flex-col gap-1.5 rounded-[2px] border border-border-strong bg-surface p-2">
                  <input
                    value={formulaDraft}
                    onChange={(e) => { setFormulaDraft(e.target.value); setFormulaErr(null); }}
                    onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); submitFormula(); } }}
                    placeholder="e.g. throughput / (power * area)"
                    className="h-7 rounded-[2px] border border-border-strong px-2 font-mono text-[11px] outline-none focus:border-rust"
                  />
                  <div className="flex flex-wrap gap-1">
                    {FORMULA_HINTS.map((prim) => (
                      <button
                        key={prim}
                        type="button"
                        onClick={() => setFormulaDraft((d) => (d ? `${d} ${prim}` : prim))}
                        className="rounded-[2px] border border-border bg-canvas-subtle px-1 py-0.5 font-mono text-[9.5px] text-ink-muted hover:text-rust"
                      >
                        {prim}
                      </button>
                    ))}
                  </div>
                  {formulaErr && <div className="text-[10.5px] text-bad">{formulaErr}</div>}
                  <button
                    type="button"
                    onClick={submitFormula}
                    className="inline-flex h-6 items-center justify-center gap-1 rounded-[2px] bg-rust text-[11px] font-medium text-white hover:bg-rust-hover"
                  >
                    <Plus className="h-3 w-3" /> Add Formula Column
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Section 4: History */}
        {(p.canUndo || p.canReset) && (
          <div className="flex items-center gap-1.5 px-3 py-2">
            {p.canUndo && (
              <button
                type="button"
                onClick={p.onUndo}
                className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-[2px] border border-border-strong bg-surface text-[11px] font-medium text-ink hover:bg-canvas-subtle"
              >
                <Undo2 className="h-3 w-3" /> Undo
              </button>
            )}
            {p.canReset && (
              <button
                type="button"
                onClick={p.onReset}
                className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-[2px] border border-border-strong bg-surface text-[11px] font-medium text-ink hover:bg-canvas-subtle"
              >
                <RotateCcw className="h-3 w-3" /> Reset
              </button>
            )}
          </div>
        )}
      </aside>

      {/* RIGHT ANALYTICAL WORKSPACE (Top Chart/Schematic + 4px Splitter + Bottom Engineering Grid) */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-white">
        {/* Classic Rectangular IDE Document Tabs */}
        <div className="flex shrink-0 items-center justify-between border-b border-border bg-[#E4E7EC]">
          <div className="flex items-center">
            {COMPARE_LENSES.map((l) => (
              <button
                key={l.id}
                type="button"
                onClick={() => p.onChangeLens(l.id)}
                className={cn(
                  "-mb-px border-r border-border px-3.5 py-1.5 text-[11.5px] transition-colors",
                  p.lens === l.id
                    ? "border-t-2 border-t-rust bg-white font-semibold text-ink"
                    : "border-t-2 border-t-transparent bg-[#E4E7EC] text-ink-muted hover:bg-[#EDF0F4] hover:text-ink",
                )}
              >
                {l.label}
              </button>
            ))}
          </div>
          {refSeries && (
            <div className="mr-3 flex items-center gap-2 text-[11px] text-ink-muted">
              <span>Reference: <strong className="text-rust">{refSeries.short}</strong></span>
              <button type="button" onClick={() => setRefChipId(null)} className="text-ink-subtle hover:text-ink">Clear</button>
            </div>
          )}
        </div>

        {p.error && (
          <div className="mx-3 mt-3 rounded-[2px] border border-bad/40 border-l-[3px] border-l-bad bg-bad-soft px-3 py-2 text-xs text-bad" role="alert">
            {p.error}
          </div>
        )}

        {/* Top Analytical Viewport */}
        <div className="border-b border-border bg-surface p-3.5">
          {p.loading && !p.data ? (
            <div className="grid h-[280px] place-items-center">
              <InstrumentLoader title="Evaluating target suite" subtitle="Running roofline & memory hierarchy models across batch sizes 1–64" />
            </div>
          ) : p.lens === "performance" ? (
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-ink">
                  Interactivity vs. {yMeta.label} <span className="font-normal text-ink-subtle">(Batch 1 → 64)</span>
                </span>
                <span className="font-mono text-[10.5px] text-ink-subtle">Click any point or table row to inspect</span>
              </div>
              <InstrumentScalingChart
                series={series}
                hidden={hidden}
                hoverChip={hoverChip}
                onHoverChip={setHoverChip}
                onInspectChip={(pt) => p.onInspectChip(pt, "bottleneck")}
                metric={yMeta}
                phase={p.phase}
              />
            </div>
          ) : p.lens === "area" ? (
            <div className="flex flex-col gap-2.5">
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-ink">Die Area & Silicon Element Utilization</span>
                <div className="flex items-center gap-3 text-[10.5px] text-ink-muted">
                  <span className="inline-flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 bg-[#2563EB]" /> Compute</span>
                  <span className="inline-flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 bg-[#0D9488]" /> On-Die SRAM</span>
                  <span className="inline-flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 bg-[#CBD5E1]" /> I/O & Other</span>
                </div>
              </div>
              <div className="flex flex-col gap-2">
                {rows.map(({ s, sum }) => {
                  const ab = sum.areaBreakdown as Record<string, number> | null | undefined;
                  const cPct = ab?.compute_pct ?? ab?.compute ?? 55;
                  const sPct = ab?.sram_pct ?? ab?.sram ?? 25;
                  const oPct = Math.max(0, 100 - cPct - sPct);
                  const wPct = sum.area ? Math.max(6, (sum.area / maxArea) * 100) : 0;
                  return (
                    <div
                      key={s.id}
                      onClick={() => sum.feasible && sum.b1 && p.onInspectChip(sum.b1, "floorplan")}
                      className={cn("grid grid-cols-[170px_1fr_92px] items-center gap-3 text-xs", sum.feasible && "cursor-pointer hover:bg-canvas-subtle/60")}
                    >
                      <span className="truncate font-medium text-ink">{s.short}</span>
                      <div className="h-5 w-full rounded-[2px] bg-canvas-subtle p-0.5">
                        {sum.feasible && sum.area ? (
                          <div className="flex h-full overflow-hidden rounded-[1px]" style={{ width: `${wPct}%` }}>
                            <div className="bg-[#2563EB]" style={{ width: `${cPct}%` }} title={`Compute ${Math.round(cPct)}%`} />
                            <div className="bg-[#0D9488]" style={{ width: `${sPct}%` }} title={`SRAM ${Math.round(sPct)}%`} />
                            <div className="bg-[#CBD5E1]" style={{ width: `${oPct}%` }} title={`Other ${Math.round(oPct)}%`} />
                          </div>
                        ) : (
                          <span className="px-1.5 text-[10.5px] text-bad">{cleanRefusal(sum.refusal)}</span>
                        )}
                      </div>
                      <span className="text-right font-mono text-[11px] tabular-nums text-ink">{sum.area ? `${fmtNum(sum.area, 0)} mm²` : "—"}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : p.lens === "power_thermal" ? (
            <div className="flex flex-col gap-2.5">
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-ink">Power Envelope & Thermal Flux Density</span>
                <span className="font-mono text-[10.5px] text-ink-subtle">Bar length scaled to peak package power</span>
              </div>
              <div className="flex flex-col gap-2">
                {rows.map(({ s, sum }) => {
                  const wPct = sum.power ? Math.max(4, (sum.power / maxPower) * 100) : 0;
                  const ratio = sum.powerDensity && sum.maxWmm2 ? sum.powerDensity / sum.maxWmm2 : 0;
                  const barCol = ratio > 0.85 ? "bg-bad" : ratio > 0.6 ? "bg-warn" : "bg-[#1A62B8]";
                  return (
                    <div
                      key={s.id}
                      onClick={() => sum.feasible && sum.b1 && p.onInspectChip(sum.b1, "thermal")}
                      className={cn("grid grid-cols-[170px_1fr_140px] items-center gap-3 text-xs", sum.feasible && "cursor-pointer hover:bg-canvas-subtle/60")}
                    >
                      <span className="truncate font-medium text-ink">{s.short}</span>
                      <div className="h-5 w-full rounded-[2px] bg-canvas-subtle p-0.5">
                        {sum.feasible && sum.power ? (
                          <div className={cn("h-full rounded-[1px]", barCol)} style={{ width: `${wPct}%` }} />
                        ) : (
                          <span className="px-1.5 text-[10.5px] text-bad">{cleanRefusal(sum.refusal)}</span>
                        )}
                      </div>
                      <span className="text-right font-mono text-[11px] tabular-nums text-ink">
                        {sum.power ? `${fmtNum(sum.power, 1)} W` : "—"}{sum.powerDensity != null ? ` · ${sum.powerDensity.toFixed(2)} W/mm²` : ""}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-ink">Installed Memory Bandwidth & Capacity</span>
                <span className="font-mono text-[10.5px] text-ink-subtle">Click any row to inspect memory hierarchy</span>
              </div>
              <div className="flex flex-col gap-2">
                {rows.map(({ s, sum }) => {
                  const wPct = sum.memBw ? Math.max(4, (sum.memBw / maxMemBw) * 100) : 0;
                  return (
                    <div
                      key={s.id}
                      onClick={() => sum.feasible && sum.b1 && p.onInspectChip(sum.b1, "memory")}
                      className={cn("grid grid-cols-[170px_1fr_170px] items-center gap-3 text-xs", sum.feasible && "cursor-pointer hover:bg-canvas-subtle/60")}
                    >
                      <span className="truncate font-medium text-ink">{s.short}</span>
                      <div className="h-5 w-full rounded-[2px] bg-canvas-subtle p-0.5">
                        {sum.feasible && sum.memBw ? (
                          <div className="h-full rounded-[1px] bg-[#0D9488]" style={{ width: `${wPct}%` }} />
                        ) : (
                          <span className="px-1.5 text-[10.5px] text-ink-subtle">{sum.feasible ? "On-die / unreported" : cleanRefusal(sum.refusal)}</span>
                        )}
                      </div>
                      <span className="text-right font-mono text-[11px] tabular-nums text-ink">
                        {fmtBw(sum.memBw)} · {fmtCap(sum.memCap)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* 4px Horizontal Splitter */}
        <div className="h-1 shrink-0 border-y border-border bg-[#DCE0E6]" />

        {/* BOTTOM DOCKED ENGINEERING DATA GRID (Sortable Spreadsheet Report) */}
        <div className="min-h-0 flex-1 overflow-auto bg-white">
          <div className="flex items-center justify-between border-b border-border bg-[#E4E7EC] px-2.5 py-1">
            <span className="text-[11px] font-semibold text-ink">
              Design Summary Report ({rows.length} targets · {p.phase} · {p.context >= 1024 ? `${p.context / 1024}k` : p.context} ctx)
            </span>
            <span className="text-[10.5px] text-ink-muted">Click column header to sort · Click row to inspect</span>
          </div>

          <table className="w-full border-collapse text-left text-[12px]">
            <thead className="sticky top-0 z-10 bg-[#F4F6F8] text-[11px] font-semibold text-ink-muted">
              <tr className="border-b border-border">
                <th className="cursor-pointer px-3.5 py-2 hover:text-ink" onClick={() => toggleSort("name")}>
                  <span className="inline-flex items-center gap-1">Design <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("throughput")}>
                  <span className="inline-flex items-center gap-1">Peak tok/s <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("interactivity")}>
                  <span className="inline-flex items-center gap-1">B1 tok/s/u <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("power")}>
                  <span className="inline-flex items-center gap-1">Power (W) <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("energy")}>
                  <span className="inline-flex items-center gap-1">Energy (J/tok) <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("area")}>
                  <span className="inline-flex items-center gap-1">Area (mm²) <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                <th className="cursor-pointer px-3 py-2 text-right hover:text-ink" onClick={() => toggleSort("memBw")}>
                  <span className="inline-flex items-center gap-1">Mem BW <ArrowUpDown className="h-3 w-3 opacity-60" /></span>
                </th>
                {p.lens === "performance" && p.pinnedMetrics
                  .map((mid) => {
                    const m = metricById(mid, p.customMetrics);
                    return <th key={mid} className="px-3 py-2 text-right">{m.shortLabel}</th>;
                  })}
                <th className="px-3 py-2">Limiting Factor / Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border font-mono text-[11.5px] tabular-nums">
              {rows.map(({ s, style, sum }, rIdx) => {
                const isRef = refChipId === s.id;
                const dTps = refSum && !isRef ? fmtDeltaPct(sum.peak?.throughput_tps, refSum.peak?.throughput_tps, true) : null;
                const dPwr = refSum && !isRef ? fmtDeltaPct(sum.power, refSum.power, false) : null;
                return (
                  <tr
                    key={s.id}
                    onMouseEnter={() => setHoverChip(s.id)}
                    onMouseLeave={() => setHoverChip(null)}
                    onClick={() => { if (sum.feasible && sum.b1) p.onInspectChip(sum.b1, activeLensMeta.inspectTab); }}
                    className={cn(
                      "transition-colors",
                      rIdx % 2 === 1 && "bg-[#FAFBFD]",
                      hoverChip === s.id && "bg-rust-soft",
                      sum.feasible ? "cursor-pointer" : "opacity-65",
                    )}
                  >
                    <td className="px-3.5 py-2 font-sans">
                      <div className="flex items-center gap-2">
                        <SeriesGlyph style={style} size={10} />
                        <span className="font-medium text-ink">{s.name}</span>
                        {isRef && <span className="rounded-[2px] bg-rust px-1 py-0.5 font-mono text-[9px] font-semibold text-white">REF</span>}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-rust">
                      {sum.feasible ? fmtNum(sum.peak?.throughput_tps, 1) : "—"}
                      {dTps && <span className={cn("ml-1.5 text-[10px]", dTps.good ? "text-ok" : "text-bad")}>{dTps.text}</span>}
                    </td>
                    <td className="px-3 py-2 text-right text-ink">
                      {sum.feasible ? fmtNum(sum.b1?.interactivity_tps, 1) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right text-ink">
                      {sum.feasible ? fmtNum(sum.power, 1) : "—"}
                      {dPwr && <span className={cn("ml-1.5 text-[10px]", dPwr.good ? "text-ok" : "text-bad")}>{dPwr.text}</span>}
                    </td>
                    <td className="px-3 py-2 text-right text-ink">
                      {sum.feasible ? fmtNum(sum.b1?.energy_j_per_token, 2) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right text-ink">
                      {sum.feasible ? fmtNum(sum.area, 0) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right text-ink">
                      {sum.feasible ? fmtBw(sum.memBw) : "—"}
                    </td>
                    {p.lens === "performance" && p.pinnedMetrics
                      .map((mid) => {
                        const m = metricById(mid, p.customMetrics);
                        const v = sum.b1 ? m.extract(sum.b1, p.phase) : null;
                        return <td key={mid} className="px-3 py-2 text-right text-ink">{v != null ? m.format(v) : "—"}</td>;
                      })}
                    <td className="px-3 py-2 font-sans text-[11px]">
                      {sum.feasible ? (
                        <span className="text-ink-muted">{sum.binding ?? "Feasible"}</span>
                      ) : (
                        <span className="rounded-[2px] border border-bad/30 bg-bad-soft px-1.5 py-0.5 text-[10.5px] font-medium text-bad">
                          {cleanRefusal(sum.refusal)}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
