import { useMemo, useState } from "react";
import { ArrowUpRight, FunctionSquare, RotateCcw, X } from "lucide-react";
import type { FrontierPoint, FrontierResponse, FrontierSeries, HardwarePreset, ModelEntry } from "../types";
import { fmtNum } from "../config";
import { Button, Card, Input, InstrumentLoader, LiveScanBar, MenuSelect, UiPopover, cn } from "./ui/primitives";
import { MiniHardware3D } from "./HardwareStage3D";
import { InstrumentScalingChart, SeriesGlyph, seriesStyleFor } from "./InstrumentCharts";
import { METRIC_CATALOG, PRIMITIVE_VARS, makeFormulaMetric, metricById, type MetricDef, type MetricId } from "../canvasPrompt";
import type { StageTab } from "./PrimaryStage";

export type CompareLens = "performance" | "area" | "power_thermal" | "memory";

const COMPARE_LENSES: Array<{ id: CompareLens; label: string }> = [
  { id: "performance", label: "Performance" },
  { id: "area", label: "Area" },
  { id: "power_thermal", label: "Power & Thermal" },
  { id: "memory", label: "Memory" },
];

interface Props {
  data: FrontierResponse | null;
  loading: boolean;
  modelsLoading?: boolean;
  error: string | null;
  models: ModelEntry[];
  presets: HardwarePreset[];
  activeChips: string[];
  onAddChip: (id: string) => void;
  onRemoveChip: (id: string) => void;
  lens: CompareLens;
  onChangeLens: (l: CompareLens) => void;
  yMetric: MetricId;
  onChangeYMetric: (m: MetricId) => void;
  pinnedMetrics: MetricId[];
  customMetrics: MetricDef[];
  onAddFormula: (m: MetricDef) => void;
  onToggleMetric: (m: MetricId) => void;
  canUndo: boolean;
  onUndo: () => void;
  canReset: boolean;
  onReset: () => void;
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

function fmtFreq(ghz?: number | null): string {
  if (ghz == null || !Number.isFinite(ghz) || ghz <= 0) return "—";
  return ghz < 1 ? `${Math.round(ghz * 1000)} MHz` : `${ghz.toFixed(2)} GHz`;
}

function fmtDensity(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (v > 0 && v < 0.001) return "<0.001";
  return fmtNum(v, 3);
}

function fmtDelta(ref?: number | null, cur?: number | null, higherIsBetter = true) {
  if (ref == null || cur == null || !Number.isFinite(ref) || !Number.isFinite(cur) || Math.abs(ref) < 1e-9) return null;
  const pct = ((cur - ref) / Math.abs(ref)) * 100;
  if (Math.abs(pct) < 0.5) return null;
  const sign = pct > 0 ? "+" : "";
  const good = (pct > 0) === higherIsBetter;
  return { text: `${sign}${pct.toFixed(0)}%`, good };
}

function humanizeRefusal(raw?: string | null): string {
  if (!raw) return "Exceeds physical capacity for this workload";
  if (/fits in no memory level/i.test(raw)) return "Exceeds memory capacity for this workload";
  if (/thermal|power/i.test(raw)) return "Exceeds thermal / power budget";
  if (/requires \d+ ranks/i.test(raw)) return "Insufficient chips installed for rank count";
  return raw.replace(/pipeline stage \d+:\s*/gi, "").slice(0, 88);
}

function summarizeSeries(s: FrontierSeries) {
  const feas = s.points.filter((pt) => pt.feasible);
  const bestInter = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.interactivity_tps ?? 0) > (m.interactivity_tps ?? 0) ? c : m), null);
  const bestTps = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.throughput_tps ?? 0) > (m.throughput_tps ?? 0) ? c : m), null);
  const bestEff = feas.reduce<FrontierPoint | null>((m, c) => (!m || (c.tok_s_per_w ?? 0) > (m.tok_s_per_w ?? 0) ? c : m), null);
  const firstPt = bestInter ?? s.points[0];
  const area = bestInter?.die_area_mm2 ?? firstPt?.die_area_mm2 ?? null;
  const power = bestInter?.power_w ?? firstPt?.power_w ?? null;
  const onDiePower = bestInter?.power_on_die_w ?? firstPt?.power_on_die_w ?? null;
  const wPerMm2 = bestInter?.power_density_w_mm2 ?? (area && power ? power / area : null);
  const maxWPerMm2 = bestInter?.max_w_per_mm2 ?? firstPt?.max_w_per_mm2 ?? 0.5;
  const coolingLimitC = bestInter?.cooling_limit_c ?? firstPt?.cooling_limit_c ?? null;
  const freqGhz = bestInter?.freq_ghz ?? firstPt?.freq_ghz ?? null;
  const throttle = bestInter?.throttle_factor ?? firstPt?.throttle_factor ?? null;
  const areaDist = bestInter?.area_breakdown ?? firstPt?.area_breakdown ?? null;
  const memBw = bestInter?.memory_bw_gb_s ?? firstPt?.memory_bw_gb_s ?? null;
  const memCap = bestInter?.memory_cap_gb ?? firstPt?.memory_cap_gb ?? null;
  const memTech = bestInter?.memory_tech ?? firstPt?.memory_tech ?? null;
  return {
    feas, bestInter, bestTps, bestEff, firstPt, area, power, onDiePower,
    wPerMm2, maxWPerMm2, coolingLimitC, freqGhz, throttle, areaDist, memBw, memCap, memTech,
  };
}

function ElementDistBar({ dist }: { dist?: FrontierPoint["area_breakdown"] }) {
  if (!dist || !dist.total_die_mm2 || (dist.compute_mm2 == null && dist.sram_mm2 == null)) return null;
  const total = dist.total_die_mm2;
  const compPct = Math.min(100, Math.max(0, ((dist.compute_mm2 ?? 0) / total) * 100));
  const sramPct = Math.min(100 - compPct, Math.max(0, ((dist.sram_mm2 ?? 0) / total) * 100));
  const otherPct = Math.max(0, 100 - compPct - sramPct);
  return (
    <div className="flex flex-col gap-1">
      <div className="flex h-2 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
        <div style={{ width: `${compPct}%`, background: "#C2532A" }} title={`Compute: ${fmtNum(dist.compute_mm2, 0)} mm²`} />
        <div style={{ width: `${sramPct}%`, background: "#1F1A17" }} title={`SRAM: ${fmtNum(dist.sram_mm2, 0)} mm²`} />
        <div style={{ width: `${otherPct}%`, background: "#DDD2C4" }} title={`Routing / I/O: ${fmtNum(dist.other_mm2, 0)} mm²`} />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[9px] text-ink-subtle">
        <span><strong className="text-rust">Compute</strong> {Math.round(compPct)}%</span>
        <span><strong className="text-ink">SRAM</strong> {Math.round(sramPct)}%</span>
        <span>Other {Math.round(otherPct)}%</span>
      </div>
    </div>
  );
}

export function FrontierView(p: Props) {
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [hoverChip, setHoverChip] = useState<string | null>(null);
  const [refChipId, setRefChipId] = useState<string | null>(null);
  const [formulaOpen, setFormulaOpen] = useState(false);
  const [formulaDraft, setFormulaDraft] = useState("");
  const [formulaErr, setFormulaErr] = useState<string | null>(null);

  const compareLens = p.lens;
  const setCompareLens = p.onChangeLens;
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
      setFormulaErr("Invalid expression — use +, -, *, /, ^, () and primitive names below.");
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

  const maxArea = useMemo(() => Math.max(...series.map((s) => summarizeSeries(s).area ?? 0), 1), [series]);
  const maxPower = useMemo(() => Math.max(...series.map((s) => summarizeSeries(s).power ?? 0), 1), [series]);
  const maxMemBw = useMemo(() => Math.max(...series.map((s) => summarizeSeries(s).memBw ?? 0), 1), [series]);

  return (
    <div className="flex flex-col gap-5">
      {/* Unified multi-design toolbar — every lens applies to the full suite */}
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
          {p.canUndo && (
            <button
              type="button"
              onClick={p.onUndo}
              className="inline-flex h-8 items-center gap-1 rounded-lg border-[1.5px] border-ink bg-surface px-2.5 font-mono text-[10.5px] font-semibold uppercase text-ink shadow-[2px_2px_0_#E4DACB] transition hover:border-rust hover:text-rust"
              title="Step back to previous canvas state"
            >
              <RotateCcw className="h-3 w-3" /> Undo
            </button>
          )}

          {p.canReset && (
            <button
              type="button"
              onClick={p.onReset}
              className="inline-flex h-8 items-center gap-1 rounded-lg border-[1.5px] border-ink bg-surface px-2.5 font-mono text-[10.5px] font-semibold uppercase text-ink-muted shadow-[2px_2px_0_#E4DACB] transition hover:border-rust hover:text-rust"
              title="Start a fresh default canvas"
            >
              Reset
            </button>
          )}

          {addableChips.length > 0 && (
            <MenuSelect
              ariaLabel="Add architecture to canvas"
              placeholder="+ Add chip"
              value=""
              onChange={(id) => id && p.onAddChip(id)}
              options={addableChips}
            />
          )}

          <MenuSelect
            ariaLabel="Workload model"
            loading={p.modelsLoading || p.models.length === 0}
            loadingText="Loading models…"
            value={p.model}
            onChange={p.onChangeModel}
            options={p.models.map((m) => ({ value: m.id, label: `${m.name}${m.params_b ? ` (${m.params_b}B)` : ""}` }))}
          />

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

      {p.error && (
        <div className="rounded-xl border-[1.5px] border-ink bg-bad-soft px-4 py-3 font-mono text-xs text-bad shadow-[3px_3px_0_#E4DACB]" role="alert">
          {p.error}
        </div>
      )}

      {p.loading && !series.length && (
        <Card className="bg-dot-grid p-6">
          <InstrumentLoader
            title="Evaluating architectures"
            subtitle={`${p.models.find((m) => m.id === p.model)?.name ?? p.model} · ${p.phase} · ${p.context >= 1024 ? `${p.context / 1024}k` : p.context} context`}
            className="py-16"
          />
        </Card>
      )}

      {!p.loading && !p.error && !series.length && (
        <Card className="flex flex-col items-center justify-center gap-1.5 px-6 py-14 text-center">
          <div className="font-mono text-xs font-bold uppercase tracking-wider text-ink">
            No results
          </div>
          <div className="font-mono text-[11px] text-ink-subtle">
            Select a model and workload above to evaluate candidate architectures.
          </div>
        </Card>
      )}

      {/* LENS 1: Performance Scaling + Full Suite Cards */}
      {compareLens === "performance" && series.length > 0 && (
        <>
          <Card className="animate-widget relative overflow-hidden p-5">
            <LiveScanBar active={p.loading} className="absolute top-0 right-0 left-0" />
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-rust">
                  BATCH 1 → 64 SCALING
                </div>
                <h2 className="mt-0.5 font-mono text-sm font-bold uppercase tracking-tight text-ink">
                  Interactivity vs. {yMeta.label}
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <MenuSelect
                  ariaLabel="Y-axis metric"
                  align="end"
                  value={p.yMetric}
                  onChange={(v) => p.onChangeYMetric(v as MetricId)}
                  options={allMetrics.map((m) => ({ value: m.id, label: m.label }))}
                />

                {addableMetrics.length > 0 && (
                  <MenuSelect
                    ariaLabel="Pin derived metric"
                    align="end"
                    placeholder="+ Metric"
                    value=""
                    onChange={(id) => id && p.onToggleMetric(id as MetricId)}
                    options={addableMetrics}
                  />
                )}

                <UiPopover
                  open={formulaOpen}
                  onOpenChange={(v) => { setFormulaOpen(v); if (!v) setFormulaErr(null); }}
                  title="Custom metric equation"
                  trigger={
                    <button
                      type="button"
                      className="inline-flex h-8 items-center gap-1 rounded-lg border-[1.5px] border-ink bg-surface px-2.5 font-mono text-[10.5px] font-semibold uppercase text-ink shadow-[2px_2px_0_#E4DACB] transition hover:border-rust hover:text-rust"
                      title="Define a custom metric from evaluator primitives"
                    >
                      <FunctionSquare className="h-3.5 w-3.5 text-rust" /> f(x)
                    </button>
                  }
                >
                  <form onSubmit={(e) => { e.preventDefault(); submitFormula(); }} className="flex flex-col gap-2.5">
                    <Input
                      autoFocus
                      placeholder="e.g. throughput / (power * area)"
                      value={formulaDraft}
                      onChange={(e) => { setFormulaDraft(e.target.value); setFormulaErr(null); }}
                    />
                    {formulaErr && <div className="font-mono text-[10px] text-bad">{formulaErr}</div>}
                    <div className="flex flex-wrap gap-1">
                      {PRIMITIVE_VARS.map((v) => (
                        <button
                          key={v.name}
                          type="button"
                          onClick={() => setFormulaDraft((d) => (d ? `${d} ${v.name}` : v.name))}
                          className="rounded border border-border-strong bg-canvas px-1.5 py-0.5 font-mono text-[9.5px] text-ink hover:border-rust hover:text-rust"
                          title={v.desc}
                        >
                          {v.name}
                        </button>
                      ))}
                    </div>
                    <div className="flex justify-end gap-1.5">
                      <Button size="sm" variant="ghost" onClick={() => setFormulaOpen(false)}>Cancel</Button>
                      <Button size="sm" variant="primary" type="submit">Pin & Plot</Button>
                    </div>
                  </form>
                </UiPopover>

                <div className="flex flex-wrap items-center gap-1.5">
                  {series.map((s, idx) => {
                    const style = seriesStyleFor(idx, s.id === "__custom");
                    const isHidden = hidden.has(s.id);
                    const isHover = hoverChip === s.id;
                    return (
                      <div
                        key={s.id}
                        onMouseEnter={() => setHoverChip(s.id)}
                        onMouseLeave={() => setHoverChip(null)}
                        className={cn(
                          "inline-flex items-center gap-1 rounded-lg border-[1.5px] py-0.5 pr-1 pl-2 font-mono text-[10px] font-semibold uppercase transition",
                          isHidden
                            ? "border-border-strong bg-canvas text-ink-subtle opacity-55"
                            : isHover
                              ? "border-rust bg-rust-soft text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                              : "border-ink bg-surface text-ink shadow-[1.5px_1.5px_0_#E4DACB]",
                        )}
                      >
                        <button type="button" onClick={() => toggleSeries(s.id)} className="inline-flex items-center gap-1.5 py-0.5">
                          <SeriesGlyph style={style} />
                          <span>{s.short}</span>
                        </button>
                        {series.length > 1 && s.id !== "__custom" && (
                          <button
                            type="button"
                            onClick={() => p.onRemoveChip(s.id)}
                            aria-label={`Remove ${s.short}`}
                            className="grid h-4 w-4 place-items-center rounded text-ink-subtle hover:bg-canvas-subtle hover:text-rust"
                          >
                            <X className="h-2.5 w-2.5" />
                          </button>
                        )}
                      </div>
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

            <InstrumentScalingChart
              series={series}
              hidden={hidden}
              metric={yMeta}
              phase={p.phase}
              hoverChip={hoverChip}
              onHoverChip={setHoverChip}
              onInspectChip={(pt) => p.onInspectChip(pt)}
            />

            {p.pinnedMetrics.length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-dashed border-border-strong pt-3">
                <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-ink-subtle">Pinned on cards:</span>
                {p.pinnedMetrics.map((mid) => {
                  const m = metricById(mid, p.customMetrics);
                  return (
                    <span
                      key={mid}
                      className="inline-flex items-center gap-1 rounded-lg border-[1.5px] border-ink bg-rust-soft py-0.5 pr-1.5 pl-2 font-mono text-[10.5px] font-bold uppercase text-rust"
                    >
                      <button type="button" onClick={() => p.onChangeYMetric(mid)} className="hover:underline" title="Plot on Y-axis">
                        {m.shortLabel}
                      </button>
                      <button type="button" onClick={() => p.onToggleMetric(mid)} aria-label={`Remove ${m.shortLabel}`} className="grid h-4 w-4 place-items-center rounded hover:bg-rust/15">
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  );
                })}
              </div>
            )}
          </Card>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {series.map((s, idx) => {
              const sum = summarizeSeries(s);
              const style = seriesStyleFor(idx, s.id === "__custom");
              const isHover = hoverChip === s.id;
              const isHidden = hidden.has(s.id);
              const isRef = refChipId === s.id;
              const dInter = refSum && !isRef ? fmtDelta(refSum.bestInter?.interactivity_tps, sum.bestInter?.interactivity_tps, true) : null;
              const dEff = refSum && !isRef ? fmtDelta(refSum.bestEff?.tok_s_per_w, sum.bestEff?.tok_s_per_w, true) : null;

              return (
                <div
                  key={s.id}
                  onMouseEnter={() => setHoverChip(s.id)}
                  onMouseLeave={() => setHoverChip(null)}
                  style={{ animationDelay: `${idx * 40}ms` }}
                  className={cn(
                    "animate-card-in group flex flex-col gap-3 rounded-2xl border-[1.5px] bg-surface p-4 text-left transition-all",
                    isHidden && "opacity-45",
                    isHover
                      ? "border-rust shadow-[4px_4px_0_#C2532A]"
                      : "border-ink shadow-[3px_3px_0_#E4DACB] hover:border-rust",
                  )}
                >
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      disabled={sum.feas.length === 0}
                      onClick={() => sum.feas.length > 0 && sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                      className="flex min-w-0 items-center gap-2 text-left disabled:cursor-default"
                    >
                      <SeriesGlyph style={style} />
                      <span className={cn("truncate font-mono text-xs font-bold uppercase tracking-wide", sum.feas.length > 0 ? "text-ink group-hover:text-rust" : "text-ink-subtle")}>{s.name}</span>
                    </button>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {sum.feas.length > 0 && (
                        <>
                          <button
                            type="button"
                            onClick={() => setRefChipId(isRef ? null : s.id)}
                            className={cn(
                              "rounded border px-1.5 py-0.5 font-mono text-[9px] font-bold uppercase transition",
                              isRef
                                ? "border-ink bg-rust text-[#FAF7F2]"
                                : "border-border-strong bg-canvas text-ink-subtle hover:border-ink hover:text-ink",
                            )}
                            title={isRef ? "Clear reference" : "Show deltas relative to this design"}
                          >
                            {isRef ? "Ref" : "Δ"}
                          </button>
                          <button
                            type="button"
                            onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                            aria-label={s.name}
                            className="text-rust"
                          >
                            <ArrowUpRight className="h-3.5 w-3.5" />
                          </button>
                        </>
                      )}
                      {series.length > 1 && s.id !== "__custom" && (
                        <button
                          type="button"
                          onClick={() => p.onRemoveChip(s.id)}
                          aria-label={`Remove ${s.name}`}
                          title={`Remove ${s.name} from canvas`}
                          className="grid h-5 w-5 place-items-center rounded text-ink-subtle transition hover:bg-canvas-subtle hover:text-bad"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={sum.feas.length === 0}
                    onClick={() => sum.feas.length > 0 && sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                    className="block w-full text-left disabled:cursor-default"
                  >
                    <MiniHardware3D chipId={s.id} chipName={s.name} accent={isHover && sum.feas.length > 0} />
                  </button>

                  {sum.feas.length > 0 ? (
                    <>
                      <div className="grid grid-cols-3 gap-2">
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "sweep")}
                          className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5 text-left transition hover:border-rust hover:bg-rust-soft/40"
                        >
                          <div className="flex items-center justify-between gap-1 font-mono text-[9px] uppercase text-ink-subtle">
                            <span>Interactivity</span>
                            {dInter && <span className={dInter.good ? "text-rust" : "text-ink-muted"}>{dInter.text}</span>}
                          </div>
                          <div className="font-mono text-xs font-bold text-rust">{fmtNum(sum.bestInter?.interactivity_tps, 1)} t/s</div>
                        </button>
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "energy")}
                          className="rounded-lg border border-border-strong bg-canvas px-2 py-1.5 text-left transition hover:border-rust hover:bg-rust-soft/40"
                        >
                          <div className="flex items-center justify-between gap-1 font-mono text-[9px] uppercase text-ink-subtle">
                            <span>Efficiency</span>
                            {dEff && <span className={dEff.good ? "text-rust" : "text-ink-muted"}>{dEff.text}</span>}
                          </div>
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
                      {p.pinnedMetrics.length > 0 && sum.bestInter && (
                        <div className="grid grid-cols-2 gap-2">
                          {p.pinnedMetrics.map((mid) => {
                            const m = metricById(mid, p.customMetrics);
                            const val = m.extract(sum.bestInter!, p.phase);
                            const refVal = refSum?.bestInter && !isRef ? m.extract(refSum.bestInter, p.phase) : null;
                            const dm = fmtDelta(refVal, val, m.higherIsBetter);
                            return (
                              <button
                                key={mid}
                                type="button"
                                onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, m.drillTab)}
                                className="rounded-lg border border-rust/50 bg-rust-soft/35 px-2 py-1.5 text-left transition hover:border-rust"
                              >
                                <div className="flex items-center justify-between gap-1 font-mono text-[9px] uppercase text-ink-subtle">
                                  <span className="truncate">{m.shortLabel}</span>
                                  {dm && <span className={dm.good ? "text-rust" : "text-ink-muted"}>{dm.text}</span>}
                                </div>
                                <div className="font-mono text-xs font-bold text-ink">{val != null ? m.format(val) : "—"}</div>
                              </button>
                            );
                          })}
                        </div>
                      )}
                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-dashed border-border-strong pt-2 font-mono text-[10px]">
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "bottleneck")}
                          className="truncate text-ink-muted hover:text-rust"
                        >
                          {fmtFreq(sum.freqGhz)} · {sum.bestInter?.binding_label ?? "—"}
                        </button>
                        <div className="flex shrink-0 items-center gap-2">
                          <button
                            type="button"
                            onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "thermal")}
                            className="text-ink-subtle hover:text-rust"
                          >
                            {fmtNum(sum.power, 0)} W
                          </button>
                          <span className="text-border-strong">·</span>
                          <button
                            type="button"
                            onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "floorplan")}
                            className="text-ink-subtle hover:text-rust"
                          >
                            {fmtNum(sum.area, 0)} mm²
                          </button>
                        </div>
                      </div>
                      {sum.areaDist && sum.areaDist.compute_mm2 != null && (
                        <button
                          type="button"
                          onClick={() => sum.firstPt && p.onInspectChip(sum.firstPt, "floorplan")}
                          className="w-full rounded-lg border border-transparent p-1 text-left transition hover:border-rust/50 hover:bg-canvas"
                        >
                          <ElementDistBar dist={sum.areaDist} />
                        </button>
                      )}
                    </>
                  ) : (
                    <div className="rounded-lg border border-dashed border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                      {humanizeRefusal(s.points[0]?.refusal_reason)}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* LENS 2: Area & Element Distribution (Full Suite) */}
      {compareLens === "area" && series.length > 0 && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {series.map((s, idx) => {
            const sum = summarizeSeries(s);
            const pct = sum.area ? Math.max(4, (sum.area / maxArea) * 100) : 0;
            const ok = sum.feas.length > 0;
            return (
              <Card key={s.id} style={{ animationDelay: `${idx * 40}ms` }} className={cn("animate-card-in group flex flex-col gap-3 p-4 transition", ok ? "hover:border-rust" : "opacity-75")}>
                <button
                  type="button"
                  disabled={!ok}
                  onClick={() => ok && sum.firstPt && p.onInspectChip(sum.firstPt, "floorplan")}
                  className="flex flex-col gap-2.5 text-left disabled:cursor-default"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className={cn("truncate font-mono text-xs font-bold uppercase", ok ? "text-ink group-hover:text-rust" : "text-ink-subtle")}>{s.name}</span>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {ok && (
                        <span className="inline-flex items-center gap-1 font-mono text-xs font-bold text-rust">
                          {fmtNum(sum.area, 0)} mm² <ArrowUpRight className="h-3.5 w-3.5" />
                        </span>
                      )}
                      {series.length > 1 && s.id !== "__custom" && (
                        <span
                          role="button"
                          tabIndex={0}
                          onClick={(e) => { e.stopPropagation(); p.onRemoveChip(s.id); }}
                          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.stopPropagation(); p.onRemoveChip(s.id); } }}
                          aria-label={`Remove ${s.name}`}
                          title={`Remove ${s.name} from canvas`}
                          className="grid h-5 w-5 place-items-center rounded text-ink-subtle transition hover:bg-canvas-subtle hover:text-bad"
                        >
                          <X className="h-3 w-3" />
                        </span>
                      )}
                    </div>
                  </div>
                  <MiniHardware3D chipId={s.id} chipName={s.name} lens="floorplan" />
                </button>
                {ok ? (
                  <>
                    <div className="flex flex-col gap-1">
                      <div className="flex justify-between font-mono text-[10px] uppercase text-ink-subtle">
                        <span>Die area</span>
                        <span>{fmtDensity(sum.bestInter?.tok_s_per_mm2)} tok/s/mm²</span>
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
                    <ElementDistBar dist={sum.areaDist} />
                    {sum.areaDist?.array_count != null && (
                      <div className="flex items-center justify-between font-mono text-[10px] text-ink-muted">
                        <span>{sum.areaDist.array_count}× Matrix arrays{sum.areaDist.vpu_count ? ` · ${sum.areaDist.vpu_count}× VPU` : ""}</span>
                        <span>{fmtFreq(sum.freqGhz)}</span>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="rounded-lg border border-dashed border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                    {humanizeRefusal(s.points[0]?.refusal_reason)}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}

      {/* LENS 3: Power & Thermal (Full Suite) */}
      {compareLens === "power_thermal" && series.length > 0 && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {series.map((s, idx) => {
            const sum = summarizeSeries(s);
            const pPct = sum.power ? Math.max(4, (sum.power / maxPower) * 100) : 0;
            const limitDensity = sum.maxWPerMm2 ?? 0.5;
            const overAir = (sum.wPerMm2 ?? 0) > limitDensity;
            const ok = sum.feas.length > 0;
            return (
              <Card key={s.id} style={{ animationDelay: `${idx * 40}ms` }} className={cn("animate-card-in group flex flex-col gap-3 p-4 transition", ok ? "hover:border-rust" : "opacity-75")}>
                <button
                  type="button"
                  disabled={!ok}
                  onClick={() => ok && sum.firstPt && p.onInspectChip(sum.firstPt, "thermal")}
                  className="flex flex-col gap-2.5 text-left disabled:cursor-default"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className={cn("truncate font-mono text-xs font-bold uppercase", ok ? "text-ink group-hover:text-rust" : "text-ink-subtle")}>{s.name}</span>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {ok && (
                        <span className="inline-flex items-center gap-1 font-mono text-xs font-bold text-rust">
                          {fmtNum(sum.power, 1)} W <ArrowUpRight className="h-3.5 w-3.5" />
                        </span>
                      )}
                      {series.length > 1 && s.id !== "__custom" && (
                        <span
                          role="button"
                          tabIndex={0}
                          onClick={(e) => { e.stopPropagation(); p.onRemoveChip(s.id); }}
                          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.stopPropagation(); p.onRemoveChip(s.id); } }}
                          aria-label={`Remove ${s.name}`}
                          title={`Remove ${s.name} from canvas`}
                          className="grid h-5 w-5 place-items-center rounded text-ink-subtle transition hover:bg-canvas-subtle hover:text-bad"
                        >
                          <X className="h-3 w-3" />
                        </span>
                      )}
                    </div>
                  </div>
                  <MiniHardware3D chipId={s.id} chipName={s.name} lens="thermal" />
                </button>
                {ok ? (
                  <>
                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                        <div className="font-mono text-[9px] uppercase text-ink-subtle">Power Density</div>
                        <div className={cn("font-mono text-xs font-bold", overAir ? "text-bad" : "text-ink")}>
                          {sum.wPerMm2 != null ? `${sum.wPerMm2.toFixed(3)} W/mm²` : "—"}
                        </div>
                      </div>
                      <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                        <div className="font-mono text-[9px] uppercase text-ink-subtle">Cooling Limit</div>
                        <div className="font-mono text-xs font-bold text-ink">
                          {fmtNum(limitDensity, 2)} W/mm²{sum.coolingLimitC ? ` · ${Math.round(sum.coolingLimitC)}°C` : ""}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center justify-between font-mono text-[10px] text-ink-muted">
                      <span>On-die: {sum.onDiePower != null ? `${fmtNum(sum.onDiePower, 1)} W` : "—"}</span>
                      <span>Clock: {fmtFreq(sum.freqGhz)}{sum.throttle != null && sum.throttle < 1 ? ` (${Math.round(sum.throttle * 100)}% throttled)` : ""}</span>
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
                  </>
                ) : (
                  <div className="rounded-lg border border-dashed border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                    {humanizeRefusal(s.points[0]?.refusal_reason)}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}

      {/* LENS 4: Memory Hierarchy (Full Suite) */}
      {compareLens === "memory" && series.length > 0 && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {series.map((s, idx) => {
            const sum = summarizeSeries(s);
            const bwPct = sum.memBw ? Math.max(4, (sum.memBw / maxMemBw) * 100) : 0;
            const capStr = sum.memCap == null ? "—" : sum.memCap >= 1 ? `${fmtNum(sum.memCap, 1)} GB` : `${fmtNum(sum.memCap * 1024, 0)} MB`;
            const ok = sum.feas.length > 0;
            return (
              <Card key={s.id} style={{ animationDelay: `${idx * 40}ms` }} className={cn("animate-card-in group flex flex-col gap-3 p-4 transition", ok ? "hover:border-rust" : "opacity-75")}>
                <button
                  type="button"
                  disabled={!ok}
                  onClick={() => ok && sum.firstPt && p.onInspectChip(sum.firstPt, "memory")}
                  className="flex flex-col gap-2.5 text-left disabled:cursor-default"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className={cn("truncate font-mono text-xs font-bold uppercase", ok ? "text-ink group-hover:text-rust" : "text-ink-subtle")}>{s.name}</span>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {ok && (
                        <span className="inline-flex items-center gap-1 font-mono text-xs font-bold text-rust">
                          {sum.memBw ? `${fmtNum(sum.memBw, 0)} GB/s` : "—"} <ArrowUpRight className="h-3.5 w-3.5" />
                        </span>
                      )}
                      {series.length > 1 && s.id !== "__custom" && (
                        <span
                          role="button"
                          tabIndex={0}
                          onClick={(e) => { e.stopPropagation(); p.onRemoveChip(s.id); }}
                          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.stopPropagation(); p.onRemoveChip(s.id); } }}
                          aria-label={`Remove ${s.name}`}
                          title={`Remove ${s.name} from canvas`}
                          className="grid h-5 w-5 place-items-center rounded text-ink-subtle transition hover:bg-canvas-subtle hover:text-bad"
                        >
                          <X className="h-3 w-3" />
                        </span>
                      )}
                    </div>
                  </div>
                  <MiniHardware3D chipId={s.id} chipName={s.name} lens="memory" />
                </button>
                {ok ? (
                  <>
                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                        <div className="font-mono text-[9px] uppercase text-ink-subtle">Capacity</div>
                        <div className="font-mono text-xs font-bold text-ink">{capStr}</div>
                      </div>
                      <div className="rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5">
                        <div className="font-mono text-[9px] uppercase text-ink-subtle">Tier</div>
                        <div className="truncate font-mono text-xs font-bold uppercase text-ink">{(sum.memTech ?? "—").replace(/_/g, " ")}</div>
                      </div>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
                      <div
                        className="h-full"
                        style={{
                          width: `${bwPct}%`,
                          background: "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)",
                        }}
                      />
                    </div>
                    <div className="flex items-center justify-between font-mono text-[10px] text-ink-muted">
                      <span className="truncate">Limit: {sum.bestInter?.binding_label ?? "—"}</span>
                      <span className="shrink-0">{fmtFreq(sum.freqGhz)}</span>
                    </div>
                  </>
                ) : (
                  <div className="rounded-lg border border-dashed border-border-strong bg-canvas px-2.5 py-2 font-mono text-[10.5px] text-ink-subtle">
                    {humanizeRefusal(s.points[0]?.refusal_reason)}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
