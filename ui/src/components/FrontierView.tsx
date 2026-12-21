import { useCallback, useMemo, useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp, Eye, EyeOff, X } from "lucide-react";
import type { FrontierPoint, FrontierResponse, FrontierSeries } from "../types";
import { fmtNum } from "../config";
import { metricById, type MetricDef } from "../canvasPrompt";
import { BusyPane, LinearProgress, ResizeHandle, UnderlineTabs, cn } from "./ui/primitives";
import { EdaScalingPlot, TraceSwatch, seriesColor } from "./EdaWaveformPlot";
import { MiniHardware3D, type StageLens } from "./HardwareStage3D";
import { fmtBw, fmtCap, type StageTab } from "./PrimaryStage";

export type CompareLens = "performance" | "area" | "power_thermal" | "memory";

interface Props {
  data: FrontierResponse | null;
  loading: boolean;
  error: string | null;
  phase: string;
  context: number;
  activeChips: string[];
  onRemoveChip: (id: string) => void;
  lens: CompareLens;
  onChangeLens: (l: CompareLens) => void;
  yMetric: string;
  pinnedMetrics: string[];
  customMetrics: MetricDef[];
  onUnpinMetric: (id: string) => void;
  onInspectChip: (pt: FrontierPoint, targetTab?: StageTab) => void;
}

const LENSES: Array<{ id: CompareLens; label: string; inspectTab: StageTab; mini: StageLens }> = [
  { id: "performance", label: "Performance", inspectTab: "bottleneck", mini: "bottleneck" },
  { id: "area", label: "Area", inspectTab: "package", mini: "floorplan" },
  { id: "power_thermal", label: "Power & Thermal", inspectTab: "thermal", mini: "thermal" },
  { id: "memory", label: "Memory", inspectTab: "memory", mini: "memory" },
];

function summarize(s: FrontierSeries) {
  const ok = s.points.filter((pt) => pt.feasible);
  const b1 = ok.find((pt) => pt.batch === 1) ?? ok[0] ?? null;
  const peak = ok.reduce<FrontierPoint | null>((best, pt) => ((pt.throughput_tps ?? -1) > (best?.throughput_tps ?? -1) ? pt : best), null);
  const pick = <K extends keyof FrontierPoint>(k: K): FrontierPoint[K] | null => (b1?.[k] ?? peak?.[k] ?? null) as FrontierPoint[K] | null;
  return {
    b1,
    peak,
    feasible: ok.length > 0,
    refusal: s.points.find((pt) => !pt.feasible && pt.refusal_reason)?.refusal_reason ?? null,
    area: pick("die_area_mm2"),
    power: pick("power_w"),
    powerDensity: pick("power_density_w_mm2"),
    maxWmm2: pick("max_w_per_mm2"),
    coolingC: pick("cooling_limit_c"),
    memBw: pick("memory_bw_gb_s"),
    memCap: pick("memory_cap_gb"),
    memTech: pick("memory_tech"),
    areaBreakdown: pick("area_breakdown"),
    binding: pick("binding_label"),
    thermalLabel: pick("thermal_label"),
    energyMj: b1?.energy_j_per_token != null ? b1.energy_j_per_token * 1000 : null,
  };
}
type Summary = ReturnType<typeof summarize>;

function cleanRefusal(raw?: string | null): string {
  if (!raw) return "Exceeds hardware constraints";
  if (/fits in no memory level/i.test(raw)) return "Exceeds memory capacity";
  const s = raw.replace(/\s*\(set [^)]+\)/gi, "").trim();
  return s.length > 80 ? `${s.slice(0, 78)}…` : s;
}

function deltaPct(cur?: number | null, ref?: number | null, higherIsBetter = true) {
  if (cur == null || ref == null || !Number.isFinite(cur) || !Number.isFinite(ref) || Math.abs(ref) < 1e-12) return null;
  const pct = ((cur - ref) / Math.abs(ref)) * 100;
  if (Math.abs(pct) < 0.5) return null;
  return { text: `${pct > 0 ? "+" : ""}${fmtNum(pct, 0)}%`, good: (pct > 0) === higherIsBetter };
}

type SortKey = "name" | "throughput" | "interactivity" | "power" | "energy" | "area" | "memBw";

export function FrontierView(p: Props) {
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [hoverChip, setHoverChip] = useState<string | null>(null);
  const [refId, setRefId] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("throughput");
  const [sortAsc, setSortAsc] = useState(false);
  const [plotHeight, setPlotHeight] = useState<number | null>(null);

  const series = p.data?.series ?? [];
  const yMeta = metricById(p.yMetric, p.customMetrics);
  const lensMeta = LENSES.find((l) => l.id === p.lens) ?? LENSES[0];

  const colorMap = useMemo(() => new Map(series.map((s, i) => [s.id, i])), [series]);
  const colorIndex = useCallback((id: string) => colorMap.get(id) ?? 0, [colorMap]);

  const rows = useMemo(() => {
    const mapped = series.map((s) => ({ s, idx: colorMap.get(s.id) ?? 0, sum: summarize(s) }));
    const val = (r: (typeof mapped)[number]): number => {
      switch (sortKey) {
        case "throughput": return r.sum.peak?.throughput_tps ?? -1;
        case "interactivity": return r.sum.b1?.interactivity_tps ?? -1;
        case "power": return r.sum.power ?? -1;
        case "energy": return r.sum.energyMj ?? -1;
        case "area": return r.sum.area ?? -1;
        case "memBw": return r.sum.memBw ?? -1;
        default: return 0;
      }
    };
    mapped.sort((a, b) => {
      const dir = sortAsc ? 1 : -1;
      if (sortKey === "name") return a.s.name.localeCompare(b.s.name) * dir;
      return (val(a) - val(b)) * dir;
    });
    return mapped;
  }, [series, colorMap, sortKey, sortAsc]);

  const refRow = refId ? rows.find((r) => r.s.id === refId) ?? null : null;
  const toggleHidden = (id: string) => setHidden((prev) => { const n = new Set(prev); if (n.has(id)) n.delete(id); else n.add(id); return n; });
  const toggleSort = (k: SortKey) => { if (sortKey === k) setSortAsc((v) => !v); else { setSortKey(k); setSortAsc(k === "name"); } };
  const inspect = (sum: Summary, tab: StageTab = lensMeta.inspectTab) => { if (sum.feasible && sum.b1) p.onInspectChip(sum.b1, tab); };

  return (
    <div className="flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-bg">
      <UnderlineTabs<CompareLens>
        ariaLabel="Compare lens"
        value={p.lens}
        onChange={p.onChangeLens}
        tabs={LENSES}
        right={
          <span className="text-[11px] text-ink-3">
            {refRow ? (
              <>Reference <span className="font-medium text-ink">{refRow.s.short}</span> · <button type="button" className="text-accent hover:underline" onClick={() => setRefId(null)}>clear</button></>
            ) : (
              <span className="num">{series.length || p.activeChips.length} designs · {p.phase} · {p.context / 1024}K</span>
            )}
          </span>
        }
      />
      <LinearProgress active={p.loading && !!p.data} />

      {p.error && (
        <div className="border-b border-rule bg-danger-soft px-4 py-2 text-[12px] text-danger" role="alert">{p.error}</div>
      )}

      <div className="min-h-0 flex-1 overflow-auto">
        {/* Plot / lens chart (resizable) */}
        <div style={plotHeight != null ? { height: plotHeight } : undefined} className={cn("overflow-auto px-4 py-3", plotHeight != null && "shrink-0")}>
          {p.loading && !p.data ? (
            <div className="grid h-[300px] place-items-center">
              <BusyPane title="Evaluating designs" subtitle="Batches 1 · 4 · 16 · 64 on each chip…" />
            </div>
          ) : !series.length ? (
            <div className="grid h-[200px] place-items-center text-[12px] text-ink-3">No designs on the canvas — add a chip from the bar above.</div>
          ) : p.lens === "performance" ? (
            <div className={cn("transition-opacity", p.loading && "opacity-40")}>
              <EdaScalingPlot
                series={series}
                hidden={hidden}
                hoverChip={hoverChip}
                onHoverChip={setHoverChip}
                onInspectChip={(pt) => p.onInspectChip(pt, "bottleneck")}
                metric={yMeta}
                phase={p.phase}
                colorIndex={colorIndex}
              />
            </div>
          ) : (
            <div className={cn("transition-opacity", p.loading && "opacity-40")}>
              <LensBars lens={p.lens} rows={rows} hoverChip={hoverChip} setHoverChip={setHoverChip} onInspect={inspect} />
            </div>
          )}
        </div>
        <ResizeHandle
          direction="vertical"
          ariaLabel="Resize comparison chart"
          onDelta={(dy) => setPlotHeight((h) => Math.max(200, Math.min(620, (h ?? 360) + dy)))}
          onReset={() => setPlotHeight(null)}
        />

        {/* Comparison cards */}
        {series.length > 0 && (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(230px,1fr))] gap-px border-b border-rule bg-rule">
            {rows.map(({ s, idx, sum }) => (
              <ChipCard
                key={s.id}
                s={s}
                idx={idx}
                sum={sum}
                lens={lensMeta.mini}
                hidden={hidden.has(s.id)}
                hovered={hoverChip === s.id}
                isRef={refId === s.id}
                refSum={refRow && refRow.s.id !== s.id ? refRow.sum : null}
                removable={p.activeChips.length > 1 && s.id !== "__custom"}
                onHover={setHoverChip}
                onToggleHidden={() => toggleHidden(s.id)}
                onToggleRef={() => setRefId((cur) => (cur === s.id ? null : s.id))}
                onRemove={() => p.onRemoveChip(s.id)}
                onInspect={() => inspect(sum)}
              />
            ))}
          </div>
        )}

        {/* Summary table */}
        {series.length > 0 && (
          <table className="w-full border-collapse">
            <thead className="sticky top-0 z-[1] bg-bg">
              <tr className="border-b border-rule">
                <SortTh k="name" cur={sortKey} asc={sortAsc} onSort={toggleSort}>Design</SortTh>
                <SortTh k="throughput" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>Peak tok/s</SortTh>
                <SortTh k="interactivity" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>B1 tok/s/user</SortTh>
                <SortTh k="power" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>Power (W)</SortTh>
                <SortTh k="energy" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>Energy (mJ/tok)</SortTh>
                <SortTh k="area" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>Die area (mm²)</SortTh>
                <SortTh k="memBw" cur={sortKey} asc={sortAsc} onSort={toggleSort} right>Mem BW</SortTh>
                {p.pinnedMetrics.map((mid) => {
                  const m = metricById(mid, p.customMetrics);
                  return (
                    <th key={mid} className="group h-8 px-3 text-right text-[11px] font-medium whitespace-nowrap text-ink-3">
                      <span className="inline-flex items-center gap-1">
                        {m.shortLabel}
                        <button type="button" onClick={() => p.onUnpinMetric(mid)} className="opacity-0 group-hover:opacity-100 hover:text-danger" aria-label={`Unpin ${m.shortLabel}`}>
                          <X className="h-3 w-3" />
                        </button>
                      </span>
                    </th>
                  );
                })}
                <th className="h-8 px-3 text-left text-[11px] font-medium text-ink-3">Bound by</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ s, idx, sum }) => {
                const isRef = refId === s.id;
                const dT = refRow && !isRef ? deltaPct(sum.peak?.throughput_tps, refRow.sum.peak?.throughput_tps, true) : null;
                const dP = refRow && !isRef ? deltaPct(sum.power, refRow.sum.power, false) : null;
                return (
                  <tr
                    key={s.id}
                    onMouseEnter={() => setHoverChip(s.id)}
                    onMouseLeave={() => setHoverChip(null)}
                    onClick={() => inspect(sum)}
                    className={cn(
                      "border-b border-rule text-[12px]",
                      hoverChip === s.id && "bg-shell",
                      sum.feasible ? "cursor-pointer" : "text-ink-3",
                    )}
                  >
                    <td className="h-8 px-3">
                      <span className="inline-flex items-center gap-2">
                        <TraceSwatch idx={idx} size={8} />
                        <span className="font-medium text-ink">{s.name}</span>
                        {isRef && <span className="rounded bg-accent-soft px-1 text-[10.5px] text-accent">ref</span>}
                      </span>
                    </td>
                    <NumTd v={sum.feasible ? fmtNum(sum.peak?.throughput_tps, 1) : "—"} delta={dT} />
                    <NumTd v={sum.feasible ? fmtNum(sum.b1?.interactivity_tps, 1) : "—"} />
                    <NumTd v={sum.feasible ? fmtNum(sum.power, 1) : "—"} delta={dP} />
                    <NumTd v={sum.feasible ? fmtNum(sum.energyMj, 2) : "—"} />
                    <td className="h-8 px-3 text-right">
                      {sum.area != null ? <span className="num text-ink">{fmtNum(sum.area, 0)}</span> : <span className="text-[11px] text-ink-3">Not reported</span>}
                    </td>
                    <NumTd v={sum.feasible ? fmtBw(sum.memBw) : "—"} />
                    {p.pinnedMetrics.map((mid) => {
                      const m = metricById(mid, p.customMetrics);
                      const v = sum.b1 ? m.extract(sum.b1, p.phase) : null;
                      return <NumTd key={mid} v={v != null ? m.format(v) : "—"} />;
                    })}
                    <td className="h-8 max-w-[280px] truncate px-3 text-ink-2">
                      {sum.feasible ? (sum.binding ?? "—") : <span className="text-danger">{cleanRefusal(sum.refusal)}</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

function SortTh({ k, cur, asc, onSort, right, children }: { k: SortKey; cur: SortKey; asc: boolean; onSort: (k: SortKey) => void; right?: boolean; children: ReactNode }) {
  const active = cur === k;
  return (
    <th className={cn("h-8 px-3 text-[11px] font-medium whitespace-nowrap", right ? "text-right" : "text-left", active ? "text-ink" : "text-ink-3")}>
      <button type="button" onClick={() => onSort(k)} className="inline-flex items-center gap-1 hover:text-ink" aria-sort={active ? (asc ? "ascending" : "descending") : undefined}>
        {children}
        {active && (asc ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />)}
      </button>
    </th>
  );
}

function NumTd({ v, delta }: { v: string; delta?: { text: string; good: boolean } | null }) {
  return (
    <td className="h-8 px-3 text-right whitespace-nowrap">
      <span className="num text-ink">{v}</span>
      {delta && <span className={cn("num ml-1.5 text-[11px]", delta.good ? "text-ok" : "text-danger")}>{delta.text}</span>}
    </td>
  );
}

/* ---------------- cards ---------------- */

function ChipCard({
  s, idx, sum, lens, hidden, hovered, isRef, refSum, removable, onHover, onToggleHidden, onToggleRef, onRemove, onInspect,
}: {
  s: FrontierSeries;
  idx: number;
  sum: Summary;
  lens: StageLens;
  hidden: boolean;
  hovered: boolean;
  isRef: boolean;
  refSum: Summary | null;
  removable: boolean;
  onHover: (id: string | null) => void;
  onToggleHidden: () => void;
  onToggleRef: () => void;
  onRemove: () => void;
  onInspect: () => void;
}) {
  const dT = refSum ? deltaPct(sum.peak?.throughput_tps, refSum.peak?.throughput_tps, true) : null;
  const dE = refSum ? deltaPct(sum.energyMj, refSum.energyMj, false) : null;
  return (
    <div
      onMouseEnter={() => onHover(s.id)}
      onMouseLeave={() => onHover(null)}
      className={cn("group flex flex-col bg-bg transition-colors", hovered && "bg-shell", hidden && "opacity-55")}
    >
      <div className="flex items-center justify-between gap-2 px-3 pt-2.5">
        <button type="button" onClick={onInspect} disabled={!sum.feasible} className="flex min-w-0 items-center gap-2 text-left disabled:cursor-not-allowed" title={sum.feasible ? `Inspect ${s.name}` : cleanRefusal(sum.refusal)}>
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: seriesColor(idx) }} />
          <span className="truncate text-[12.5px] font-medium text-ink group-hover:text-accent">{s.name}</span>
        </button>
        <div className="flex shrink-0 items-center gap-0.5">
          {sum.feasible && (
            <button type="button" onClick={onToggleRef} className={cn("rounded px-1 text-[10.5px]", isRef ? "bg-accent-soft text-accent" : "text-ink-3 opacity-0 group-hover:opacity-100 hover:bg-hover hover:text-ink")} title={isRef ? "Clear reference" : "Use as reference for deltas"}>
              {isRef ? "ref" : "Δ"}
            </button>
          )}
          <button type="button" onClick={onToggleHidden} className="rounded p-0.5 text-ink-3 opacity-0 group-hover:opacity-100 hover:bg-hover hover:text-ink" title={hidden ? "Show on plot" : "Hide from plot"}>
            {hidden ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
          </button>
          {removable && (
            <button type="button" onClick={onRemove} className="rounded p-0.5 text-ink-3 hover:bg-hover hover:text-danger" title={`Remove ${s.short}`} aria-label={`Remove ${s.short}`}>
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <button type="button" onClick={onInspect} disabled={!sum.feasible} className="mx-3 mt-2 overflow-hidden rounded border border-rule disabled:cursor-not-allowed" tabIndex={-1} aria-hidden>
        <MiniHardware3D chipId={s.id} chipName={s.name} lens={lens} accent={hovered} />
      </button>

      {sum.feasible ? (
        <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 px-3 pt-2.5 pb-3 text-[11px]">
          <Stat label="Peak" value={fmtNum(sum.peak?.throughput_tps, 1)} unit="tok/s" delta={dT} />
          <Stat label="B1 interactivity" value={fmtNum(sum.b1?.interactivity_tps, 1)} unit="tok/s/u" />
          <Stat label="Power" value={fmtNum(sum.power, 1)} unit="W" />
          <Stat label="Energy" value={fmtNum(sum.energyMj, 2)} unit="mJ/tok" delta={dE} />
          {sum.area != null ? <Stat label="Die area" value={fmtNum(sum.area, 0)} unit="mm²" /> : <Stat label="Die area" note="Not reported in preset" />}
          <Stat label="Memory" value={fmtBw(sum.memBw)} unit={sum.memCap != null ? `· ${fmtCap(sum.memCap)}` : undefined} />
          <div className="col-span-2 truncate pt-0.5 text-ink-3" title={sum.binding ?? undefined}>
            Bound by <span className="text-ink-2">{sum.binding ?? "—"}</span>
          </div>
        </dl>
      ) : (
        <div className="px-3 pt-2.5 pb-3 text-[11.5px] text-danger">{cleanRefusal(sum.refusal)}</div>
      )}
    </div>
  );
}

function Stat({ label, value, unit, note, delta }: { label: string; value?: string; unit?: string; note?: string; delta?: { text: string; good: boolean } | null }) {
  return (
    <div className="min-w-0">
      <dt className="truncate text-ink-3">{label}</dt>
      <dd className="m-0 flex items-baseline gap-1 truncate">
        {note ? (
          <span className="text-[11px] text-ink-3">{note}</span>
        ) : (
          <>
            <span className="num text-[12.5px] text-ink">{value}</span>
            {unit && <span className="text-ink-3">{unit}</span>}
            {delta && <span className={cn("num", delta.good ? "text-ok" : "text-danger")}>{delta.text}</span>}
          </>
        )}
      </dd>
    </div>
  );
}

/* ---------------- non-performance lens bars ---------------- */

const AREA_PARTS: Array<{ key: "compute_mm2" | "sram_mm2" | "memory_io_mm2" | "other_mm2"; label: string; color: string }> = [
  { key: "compute_mm2", label: "Compute", color: "var(--s1)" },
  { key: "sram_mm2", label: "On-die SRAM", color: "var(--s3)" },
  { key: "memory_io_mm2", label: "Memory I/O", color: "var(--s4)" },
  { key: "other_mm2", label: "Other", color: "var(--rule-strong)" },
];

function LensBars({
  lens, rows, hoverChip, setHoverChip, onInspect,
}: {
  lens: Exclude<CompareLens, "performance">;
  rows: Array<{ s: FrontierSeries; idx: number; sum: Summary }>;
  hoverChip: string | null;
  setHoverChip: (id: string | null) => void;
  onInspect: (sum: Summary, tab?: StageTab) => void;
}) {
  const maxArea = Math.max(...rows.map((r) => r.sum.area ?? 0), 1);
  const maxPower = Math.max(...rows.map((r) => r.sum.power ?? 0), 1);
  const maxBw = Math.max(...rows.map((r) => r.sum.memBw ?? 0), 1);

  const title = lens === "area" ? "Die area by region" : lens === "power_thermal" ? "Package power and power density vs cooling limit" : "Installed memory bandwidth and capacity";
  const legend =
    lens === "area" ? (
      <div className="flex flex-wrap items-center gap-3 text-[11px] text-ink-2">
        {AREA_PARTS.map((a) => <span key={a.key} className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: a.color }} />{a.label}</span>)}
      </div>
    ) : lens === "power_thermal" ? (
      <div className="flex items-center gap-3 text-[11px] text-ink-2">
        <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: "var(--s3)" }} />&lt;60% of limit</span>
        <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: "var(--s4)" }} />60–85%</span>
        <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: "var(--danger)" }} />&gt;85%</span>
      </div>
    ) : null;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex min-h-8 flex-wrap items-center justify-between gap-2">
        <span className="text-[12px] font-medium text-ink">{title}</span>
        {legend}
      </div>
      <div className="flex flex-col">
        {rows.map(({ s, idx, sum }) => {
          let bar: ReactNode;
          let readout: ReactNode;
          if (!sum.feasible) {
            bar = <span className="text-[11.5px] text-danger">{cleanRefusal(sum.refusal)}</span>;
            readout = "—";
          } else if (lens === "area") {
            const ab = sum.areaBreakdown;
            const parts = AREA_PARTS.map((a) => ({ ...a, v: ab?.[a.key] ?? null })).filter((a) => a.v != null && a.v > 0) as Array<(typeof AREA_PARTS)[number] & { v: number }>;
            const partSum = parts.reduce((t, a) => t + a.v, 0);
            const total = sum.area ?? (partSum > 0 ? partSum : null);
            if (total == null) {
              bar = <span className="text-[11.5px] text-ink-3">Die area not reported in preset</span>;
              readout = <span className="text-ink-3">—</span>;
            } else {
              const w = Math.max(3, (total / maxArea) * 100);
              bar = (
                <div className="flex h-3 overflow-hidden rounded-sm bg-hover" style={{ width: `${w}%` }} title={parts.length ? undefined : "Region breakdown not reported"}>
                  {parts.length ? parts.map((a) => (
                    <div key={a.key} style={{ width: `${(a.v / Math.max(partSum, total)) * 100}%`, background: a.color }} title={`${a.label}: ${fmtNum(a.v, 1)} mm²`} />
                  )) : <div className="h-full w-full" style={{ background: seriesColor(idx), opacity: 0.55 }} />}
                </div>
              );
              readout = <>{fmtNum(total, 0)} mm²</>;
            }
          } else if (lens === "power_thermal") {
            const ratio = sum.powerDensity != null && sum.maxWmm2 ? sum.powerDensity / sum.maxWmm2 : null;
            const col = ratio == null ? seriesColor(idx) : ratio > 0.85 ? "var(--danger)" : ratio > 0.6 ? "var(--s4)" : "var(--s3)";
            bar = sum.power != null ? (
              <div className="h-3 rounded-sm" style={{ width: `${Math.max(3, (sum.power / maxPower) * 100)}%`, background: col }} />
            ) : <span className="text-[11.5px] text-ink-3">Power not reported</span>;
            readout = <>{fmtNum(sum.power, 1)} W{sum.powerDensity != null ? <span className="text-ink-3"> · {fmtNum(sum.powerDensity, 2)} W/mm²</span> : null}</>;
          } else {
            bar = sum.memBw != null ? (
              <div className="h-3 rounded-sm" style={{ width: `${Math.max(3, (sum.memBw / maxBw) * 100)}%`, background: seriesColor(idx) }} />
            ) : <span className="text-[11.5px] text-ink-3">On-die only / not reported</span>;
            readout = <>{fmtBw(sum.memBw)}<span className="text-ink-3"> · {fmtCap(sum.memCap)}{sum.memTech ? ` ${sum.memTech}` : ""}</span></>;
          }
          return (
            <div
              key={s.id}
              onMouseEnter={() => setHoverChip(s.id)}
              onMouseLeave={() => setHoverChip(null)}
              onClick={() => onInspect(sum, lens === "area" ? "package" : lens === "power_thermal" ? "thermal" : "memory")}
              className={cn(
                "grid grid-cols-[minmax(120px,200px)_1fr_minmax(120px,220px)] items-center gap-4 border-b border-rule py-2 text-[12px] last:border-b-0",
                sum.feasible && "cursor-pointer",
                hoverChip === s.id && "bg-shell",
              )}
            >
              <span className="flex min-w-0 items-center gap-2">
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: seriesColor(idx) }} />
                <span className="truncate text-ink">{s.short}</span>
              </span>
              <div className="min-w-0">{bar}</div>
              <span className="num truncate text-right text-ink">{readout}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
