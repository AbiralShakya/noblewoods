import { useCallback, useLayoutEffect, useMemo, useRef, useState, type MutableRefObject, type ReactNode } from "react";
import { Plus } from "lucide-react";
import type { FrontierPoint, FrontierResponse, HardwarePreset } from "../types";
import { memoryName } from "../archClassifier";
import { fmtBw, fmtCap, fmtNum } from "../config";
import { METRIC_CATALOG, metricById, type MetricDef, type MetricId } from "../canvasPrompt";
import { FOOT_H, HEAD_H, ACTIONS_W, SIDE_BY_SIDE_MIN, assignSlots, columnRoom, compareColumns, listWidth, listsMetric, rowHeight, sortDesigns, visibleColumns } from "../compareTable";
import { summarizeSeries, type SeriesSummary } from "../frontierSummary";
import { presetGroups } from "../presetGroups";
import { useElementSize } from "../util";
import { ErrorBanner } from "./Banners";
import { CompareTable, type CompareRow } from "./CompareTable";
import { EdaScalingPlot, seriesColor } from "./EdaWaveformPlot";
import { MetricPicker } from "./MetricPicker";
import type { StageTab } from "./PrimaryStage";
import { BusyPane, LinearProgress, MenuSelect, ResizeHandle, UnderlineTabs, cn } from "./ui/primitives";

export type CompareLens = "performance" | "area" | "power_thermal" | "memory";
type BarLens = Exclude<CompareLens, "performance">;

/** Overview settings that outlive the view itself, which unmounts while a design tab is open. */
export interface FrontierViewState {
  /** Designs taken off the chart. They stay in the table, dimmed. */
  hidden: Set<string>;
  /** The design the others are compared to. */
  refId: string | null;
  sortKey: string;
  sortAsc: boolean;
  /** Width of the table beside the chart; null sizes it to its columns. */
  listWidth: number | null;
  /** Height of the chart where it sits above the table. */
  plotHeight: number;
}

const PLOT_H = 320;

export const INITIAL_FRONTIER_VIEW: FrontierViewState = {
  hidden: new Set(), refId: null, sortKey: "throughput", sortAsc: false, listWidth: null, plotHeight: PLOT_H,
};

interface Props {
  data: FrontierResponse | null;
  loading: boolean;
  /** `data` belongs to the previous workload: shown dimmed and inert until the new one arrives. */
  stale: boolean;
  error: string | null;
  onRetry: () => void;
  view: FrontierViewState;
  onView: (patch: Partial<FrontierViewState> | ((v: FrontierViewState) => Partial<FrontierViewState>)) => void;
  scrollRef: MutableRefObject<number>;
  /** Color slots handed out so far, so a design keeps its color while others come and go. */
  slotsRef: MutableRefObject<ReadonlyMap<string, number>>;
  phase: string;
  /** List every design at this batch instead of the one where its throughput peaks. */
  batch: number | null;
  presets: HardwarePreset[];
  activeChips: string[];
  /** Name of a design that has no result yet. */
  nameOf: (id: string) => string;
  onAddChip: (id: string) => void;
  onRemoveChip: (id: string) => void;
  lens: CompareLens;
  onChangeLens: (l: CompareLens) => void;
  yMetric: MetricId;
  onChangeYMetric: (id: MetricId) => void;
  pinnedMetrics: MetricId[];
  customMetrics: MetricDef[];
  onPinMetric: (id: MetricId) => void;
  onUnpinMetric: (id: MetricId) => void;
  /** Keep a formula the user wrote, then plot it or add it as a column. */
  onAddFormula: (m: MetricDef, use: "plot" | "column") => void;
  onInspectChip: (pt: FrontierPoint, targetTab?: StageTab) => void;
}

/** `draws` are the table columns a lens shows as bars, so their numbers move to the bars instead of appearing twice. */
const LENSES: Array<{ id: CompareLens; label: string; inspectTab: StageTab; draws: string[] }> = [
  { id: "performance", label: "Performance", inspectTab: "bottleneck", draws: [] },
  { id: "area", label: "Area", inspectTab: "package", draws: ["area"] },
  { id: "power_thermal", label: "Power & Thermal", inspectTab: "thermal", draws: ["power"] },
  { id: "memory", label: "Memory", inspectTab: "memory", draws: ["memBw", "memCap"] },
];

/**
 * Overview. One row per design on the left says what it is and what it does; the figure on the right shows how the
 * designs differ, and the lens picks the figure. The rows are the figure's legend: they carry its colors, hide and
 * highlight its curves, and list the point drawn solid on each one. Adding designs makes rows shorter, never the figure.
 */
export function FrontierView(p: Props) {
  const { hidden, refId, sortKey, sortAsc } = p.view;
  const [hoverChip, setHoverChip] = useState<string | null>(null);
  const [paneRef, pane] = useElementSize<HTMLDivElement>({ width: 1200, height: 700 });
  const scrollerRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (scrollerRef.current) scrollerRef.current.scrollTop = p.scrollRef.current;
  }, []);

  const lens = LENSES.find((l) => l.id === p.lens) ?? LENSES[0];
  const barLens = lens.id === "performance" ? null : lens.id;
  // Numbers on screen are read under the workload they were computed for.
  const phase = p.data?.phase ?? p.phase;
  const series = p.data?.series ?? [];

  const ids = [...new Set([...p.activeChips, ...series.map((s) => s.id)])].join("\n");
  const slots = useMemo(() => (p.slotsRef.current = assignSlots(p.slotsRef.current, ids.split("\n"))), [ids]);
  const colorIndex = useCallback((id: string) => slots.get(id) ?? 0, [slots]);

  const listed = useMemo(
    () => compareColumns({ phase, plotted: p.yMetric, pinned: p.pinnedMetrics, custom: p.customMetrics }),
    [phase, p.yMetric, p.pinnedMetrics, p.customMetrics],
  );
  // The plotted metric is listed for as long as it is plotted, and what a lens draws leaves the table.
  const columns = listed.filter((c) => (barLens ? !lens.draws.includes(c.id) && (c.id !== p.yMetric || c.pinned) : true));
  const sideBySide = pane.width >= SIDE_BY_SIDE_MIN;
  // Sized for every column whatever the lens, so the tabs above the figure stay put when one is clicked.
  const tableW = sideBySide ? listWidth(pane.width, p.view.listWidth, listed)
    : barLens ? pane.width - Math.round(Math.max(150, pane.width * 0.42)) : pane.width;
  const shown = visibleColumns(columns, columnRoom(tableW));
  const nameWidth = tableW - ACTIONS_W - shown.reduce((w, c) => w + c.width, 0);

  const evaluated = useMemo(
    () => sortDesigns(series.map((s) => ({ s, sum: summarizeSeries(s, p.batch) })), sortKey, sortAsc, listed),
    [series, p.batch, sortKey, sortAsc, listed],
  );
  const removable = (id: string) => p.activeChips.length > 1 && p.activeChips.includes(id);
  const rows: CompareRow[] = [
    ...evaluated.map(({ s, sum }) => ({ id: s.id, name: s.name, short: s.short, idx: colorIndex(s.id), sum, removable: removable(s.id) })),
    // Added designs appear at once, so the click that added them is answered before the evaluation is.
    ...p.activeChips.filter((id) => !series.some((s) => s.id === id))
      .map((id) => ({ id, name: p.nameOf(id), short: p.nameOf(id), idx: colorIndex(id), sum: null, removable: removable(id) })),
  ];
  const batchOf = new Map(evaluated.map(({ s, sum }) => [s.id, sum.batch]));

  const plotH = Math.max(200, Math.min(Math.max(240, pane.height - 220), p.view.plotHeight));
  const above = sideBySide ? 0 : HEAD_H + (barLens ? 0 : plotH + 1);
  const rowH = rowHeight(pane.height - above - HEAD_H - FOOT_H, rows.length);

  const metrics = useMemo(() => [...METRIC_CATALOG, ...p.customMetrics], [p.customMetrics]);
  const addable = useMemo(
    () => presetGroups(p.presets.filter((h) => h.llm_ready !== false && !p.activeChips.includes(h.id))),
    [p.presets, p.activeChips],
  );
  const inactive = p.stale && "pointer-events-none opacity-50";

  const tabs = (
    <UnderlineTabs<CompareLens> ariaLabel="Compare lens" className={cn("h-9 px-4", !sideBySide && "border-b")} value={p.lens} onChange={p.onChangeLens} tabs={LENSES} />
  );
  const chart = barLens ? null : !series.length ? (
    // Before there is a result, or without one, nothing can be said about any design. A failure has its banner.
    <div className="grid h-full place-items-center">
      {p.loading && <BusyPane title="Evaluating designs" subtitle="Batches 1 · 4 · 16 · 64 on each chip…" />}
    </div>
  ) : (
    <EdaScalingPlot
      series={series}
      hidden={hidden}
      hoverChip={hoverChip}
      onHoverChip={setHoverChip}
      onInspectChip={(pt) => p.onInspectChip(pt, "bottleneck")}
      metric={metricById(p.yMetric, p.customMetrics)}
      phase={phase}
      colorIndex={colorIndex}
      shownBatch={(id) => batchOf.get(id) ?? null}
      axisMenu={
        <MetricPicker
          ariaLabel="Chart metric"
          value={p.yMetric}
          metrics={metrics}
          onPick={p.onChangeYMetric}
          onFormula={(m) => p.onAddFormula(m, "plot")}
          trigger={metricById(p.yMetric, p.customMetrics).label}
          className="h-7 shrink-0 border-transparent bg-transparent text-[12px] font-medium hover:border-transparent hover:bg-hover"
        />
      }
    />
  );

  return (
    <div ref={paneRef} className="relative flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-bg">
      <LinearProgress active={p.loading && series.length > 0} className="absolute inset-x-0 top-0 z-20" />
      {p.error && <ErrorBanner message={p.error} onRetry={p.onRetry} />}
      {!sideBySide && tabs}

      <div className="relative flex min-h-0 flex-1">
        <div
          ref={scrollerRef}
          onScroll={(e) => { p.scrollRef.current = e.currentTarget.scrollTop; }}
          aria-busy={p.loading || undefined}
          className="min-w-0 overflow-x-hidden overflow-y-auto"
          style={{ width: sideBySide && !barLens ? tableW : "100%" }}
        >
          {!sideBySide && chart && (
            <>
              <div style={{ height: plotH }} className={cn("transition-opacity", inactive)}>{chart}</div>
              <ResizeHandle
                direction="vertical"
                ariaLabel="Resize the chart"
                value={(plotH / Math.max(1, pane.height)) * 100}
                onDelta={(dy) => p.onView((v) => ({ plotHeight: Math.max(200, Math.min(Math.max(240, pane.height - 220), v.plotHeight + dy)) }))}
                onReset={() => p.onView({ plotHeight: PLOT_H })}
              />
            </>
          )}
          <div className={cn("transition-opacity", inactive)}>
            <CompareTable
              rows={rows}
              columns={shown}
              rowHeight={rowH}
              nameWidth={nameWidth}
              lens={barLens ? (r) => <LensBar lens={barLens} row={r} scale={rows.filter((o) => !hidden.has(o.id))} /> : undefined}
              baselineId={refId}
              hidden={hidden}
              hoverId={hoverChip}
              sortKey={sortKey}
              sortAsc={sortAsc}
              busy={p.loading}
              onSort={(k) => p.onView(sortKey === k ? { sortAsc: !sortAsc } : { sortKey: k, sortAsc: k === "name" || listed.find((c) => c.id === k)?.better === "low" })}
              onHover={setHoverChip}
              onToggle={(id) => p.onView((v) => {
                const next = new Set(v.hidden);
                if (!next.delete(id)) next.add(id);
                return { hidden: next };
              })}
              onBaseline={(id) => p.onView({ refId: id })}
              onRemove={p.onRemoveChip}
              onInspect={(r) => {
                if (r.sum?.op) p.onInspectChip(r.sum.op, lens.inspectTab);
                // Of the analyses, only a sweep has something to show for a design that cannot run: which settings would.
                else if (r.sum?.refused) p.onInspectChip(r.sum.refused, "sweep");
              }}
              onRemoveColumn={p.onUnpinMetric}
              addColumn={
                <MetricPicker
                  ariaLabel="Add a column"
                  metrics={metrics.filter((m) => !listsMetric(shown, m.id))}
                  onPick={p.onPinMetric}
                  onFormula={(m) => p.onAddFormula(m, "column")}
                  trigger={<Plus className="h-3.5 w-3.5" aria-hidden />}
                  bare
                  align="end"
                  className="h-7 w-7 justify-center border-transparent bg-transparent p-0 text-ink-3 hover:border-transparent hover:bg-hover hover:text-ink"
                />
              }
            />
          </div>
          <div className="sticky bottom-0 z-[2] flex items-center justify-between gap-4 bg-bg pr-4 pl-1.5" style={{ height: FOOT_H }}>
            {addable.length > 0 ? (
              <MenuSelect
                ariaLabel="Add chip"
                value=""
                onChange={(id) => { if (id) p.onAddChip(id); }}
                groups={addable}
                searchable
                bare
                triggerLabel={<span className="inline-flex items-center gap-1.5"><Plus className="h-3.5 w-3.5" aria-hidden /> Add chip</span>}
                className="h-7 border-transparent bg-transparent text-[12px] font-medium text-accent hover:border-transparent hover:bg-hover"
              />
            ) : <span />}
            {/* Under the bars it explains, clear of the divider. */}
            {barLens && <LensLegend lens={barLens} rows={rows} maxWidth={sideBySide ? pane.width - tableW - 32 : undefined} />}
          </div>
        </div>

        {sideBySide && (
          <>
            {/* The lens tabs head the figure, level with the table's own header. */}
            <div className="absolute top-0 right-0 z-[3] bg-bg" style={{ left: tableW + 1 }}>{tabs}</div>
            {chart && (
              <div className={cn("absolute right-0 bottom-0 transition-opacity", inactive)} style={{ left: tableW + 1, top: HEAD_H }}>{chart}</div>
            )}
            <div className="absolute inset-y-0 z-10 flex" style={{ left: tableW }}>
              <ResizeHandle
                direction="horizontal"
                ariaLabel="Resize the table and the chart"
                value={(tableW / pane.width) * 100}
                onDelta={(dx) => p.onView((v) => ({ listWidth: listWidth(pane.width, (v.listWidth ?? tableW) + dx, listed) }))}
                onReset={() => p.onView({ listWidth: null })}
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/* ---------------- the lenses that are read row by row ---------------- */

const AREA_PARTS = [
  { key: "compute_mm2", label: "Compute", color: "var(--s1)" },
  { key: "sram_mm2", label: "On-die SRAM", color: "var(--s3)" },
  { key: "other_mm2", label: "Other", color: "var(--rule-strong)" },
] as const;

/** A die whose regions are not reported: hatched, so it reads as none of the region colors. */
const UNREPORTED_REGIONS = "repeating-linear-gradient(135deg, var(--rule-strong) 0 2px, transparent 2px 6px)";

const areaParts = (sum: SeriesSummary) => AREA_PARTS.flatMap((a) => {
  const v = sum.areaBreakdown?.[a.key];
  return v ? [{ ...a, v }] : [];
});

const totalArea = (sum: SeriesSummary) => sum.area ?? (areaParts(sum).reduce((t, a) => t + a.v, 0) || null);

/** Share of its cooling limit a chip uses, where a limit is stated. */
const limitRatio = (sum: SeriesSummary) => (sum.powerDensity != null && sum.maxWmm2 ? sum.powerDensity / sum.maxWmm2 : null);

/** Power with no stated limit to judge it against is gray, so it reads as none of the bands. */
const NO_LIMIT = "color-mix(in oklab, var(--ink-3) 72%, var(--bg))";
const limitColor = (ratio: number | null) => (ratio == null ? NO_LIMIT : ratio > 0.85 ? "var(--danger)" : ratio > 0.6 ? "var(--s4)" : "var(--s3)");

const BAR_VALUE: Record<BarLens, (sum: SeriesSummary) => number | null> = { area: totalArea, power_thermal: (s) => s.chipPower, memory: (s) => s.memBw };

const MISSING: Record<BarLens, string> = { area: "Die area not reported", power_thermal: "Power not reported", memory: "Memory bandwidth not reported" };

/** What the end of a bar says: its value, and what goes with it. */
function barLabel(lens: BarLens, sum: SeriesSummary, value: number): { main: string; aside?: string; more?: string } {
  const line = (parts: Array<string | false>, by = " · ") => parts.filter(Boolean).join(by);
  if (lens === "area") return { main: `${fmtNum(value, 0)} mm²` };
  if (lens === "memory") return { main: fmtBw(value), more: line([sum.memCap != null && fmtCap(sum.memCap), sum.memTech != null && memoryName(sum.memTech)], " ") };
  const ratio = limitRatio(sum), installed = sum.op?.installed_chips ?? 1;
  return {
    main: `${fmtNum(value, 1)} W`,
    // The bar is one chip, which is what a cooling limit applies to.
    aside: installed > 1 && sum.systemPower != null ? `${fmtNum(sum.systemPower, 0)} W for ${installed} chips` : undefined,
    more: line([sum.powerDensity != null && `${fmtNum(sum.powerDensity, 2)} W/mm²`, ratio != null && `${Math.round(ratio * 100)}% of limit`]),
  };
}

/** One design's bar, on the scale of the longest one shown, with its value at the end. A hidden design keeps the value only. */
function LensBar({ lens, row, scale }: { lens: BarLens; row: CompareRow; scale: CompareRow[] }) {
  const sum = row.sum;
  if (!sum?.feasible) return null;
  const value = BAR_VALUE[lens](sum);
  if (value == null) return <span className="text-[11.5px] text-ink-3">{MISSING[lens]}</span>;
  const max = Math.max(...scale.map((r) => (r.sum?.feasible ? BAR_VALUE[lens](r.sum) ?? 0 : 0)));
  const parts = lens === "area" ? areaParts(sum) : [];
  const { main, aside, more } = barLabel(lens, sum, value);
  return (
    <div className="flex items-center gap-2.5">
      {/* The label's room is set aside first, so the longest bar and its label both fit. */}
      {scale.includes(row) && <div className="h-5 min-w-0 shrink overflow-hidden rounded-r-[4px]" style={{ width: `calc((100% - ${lens === "area" ? 76 : 168}px) * ${value / max})`, minWidth: 2 }}>
        {lens === "area" ? (
          parts.length ? (
            <div className="flex h-full gap-[2px]">
              {parts.map((a) => <div key={a.key} className="h-full" style={{ flex: `${a.v} 0 0`, background: a.color }} title={`${a.label}: ${fmtNum(a.v, 1)} mm²`} />)}
            </div>
          ) : <div className="h-full bg-hover" style={{ backgroundImage: UNREPORTED_REGIONS }} title="Regions not reported" />
        ) : <div className="h-full" style={{ background: lens === "memory" ? seriesColor(row.idx) : limitColor(limitRatio(sum)) }} />}
      </div>}
      <div className="shrink-0 whitespace-nowrap">
        <span className="num text-[12px] text-ink">{main}</span>
        {aside && <span className="ml-2 text-[11px] text-ink-3">{aside}</span>}
        {more && <span className="block text-[11px] leading-[14px] text-ink-3">{more}</span>}
      </div>
    </div>
  );
}

/** What the bars measure, and what their colors mean. */
function LensLegend({ lens, rows, maxWidth }: { lens: BarLens; rows: CompareRow[]; maxWidth?: number }) {
  const sums = rows.flatMap((r) => (r.sum?.feasible ? [r.sum] : []));
  const key = (color: string, label: string, image?: string): ReactNode => (
    <span key={label} className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-[2px]" style={{ background: color, backgroundImage: image }} />{label}</span>
  );
  return (
    <div className="flex min-w-0 flex-wrap items-center justify-end gap-x-3 text-[11px] leading-4 text-ink-2" style={{ maxWidth }}>
      <span className="text-ink-3">{lens === "area" ? "Die area of one chip" : lens === "power_thermal" ? "Power of one active chip" : "Installed memory bandwidth"}</span>
      {lens === "area" && AREA_PARTS.map((a) => key(a.color, a.label))}
      {lens === "area" && sums.some((s) => totalArea(s) != null && !areaParts(s).length) && key("var(--hover)", "Regions not reported", UNREPORTED_REGIONS)}
      {lens === "power_thermal" && [key("var(--s3)", "Under 60% of cooling limit"), key("var(--s4)", "60–85%"), key("var(--danger)", "Over 85%")]}
      {lens === "power_thermal" && sums.some((s) => s.chipPower != null && limitRatio(s) == null) && key(NO_LIMIT, "No limit stated")}
    </div>
  );
}
