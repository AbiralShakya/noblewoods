import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, Copy, Flame, Pencil, Plus, X } from "lucide-react";
import type { Assumption, BindingSegment, EnergyRow, EvaluateResponse, ExtractResponse, MemoryRow, ModelEntry, ProvenanceRow, SweepPoint, SweepResponse, SweepValue } from "../types";
import { computeDieCount, memoryName } from "../archClassifier";
import { coerce, editText, fmtBw, fmtCap, fmtNum, fmtSmall, formatValue, yamlProblem } from "../config";
import { cleanReason, limitOf } from "../feasibility";
import { hubLookup } from "../hub";
import { memoryLevelName, operandIngressLabel, partName } from "../labels";
import { SWEEP_METRICS, cleanLabel, currentValue, isCategorical, isChipSpec, sweepMenu, valueName, type Names, type SweepMetric } from "../parameters";
import { modelFacts, modelGroups } from "../presetGroups";
import { asNum, asRec, bindingRole, dieArea, fmtShare, lensTop, samePart, segmentDetail, tierFocus, type Focus, type StageLens } from "../parts";
import { thermalSolver, thermalStatus } from "../thermal";
import { copyText, useElementSize, useMediaQuery } from "../util";
import { Bar, BusyPane, Button, Elapsed, Delta, EmptyNote, IconButton, MenuSelect, ResizeHandle, STALE, Segmented, UiPopover, UnderlineTabs, cn, pressable } from "./ui/primitives";
import { LimitBadge } from "./Banners";
import { Downloads } from "./Downloads";
import { CategorySweep } from "./CategorySweep";
import { EdaSweepPlot } from "./EdaWaveformPlot";
import { PackagePlan } from "./PackagePlan";

export type StageTab =
  | "sweep" | "bottleneck" | "energy" | "package" | "floorplan" | "thermal" | "memory" | "provenance" | "extraction" | "yaml";

export const VALID_STAGE_TABS: StageTab[] = ["sweep", "bottleneck", "energy", "package", "floorplan", "thermal", "memory", "provenance", "extraction", "yaml"];

type TabId = Exclude<StageTab, "floorplan">;

/**
 * The five views of the drawing first, then what changes the design, then where its numbers come from. A `beside` tab
 * has a figure of its own, so it shows the drawing only where there is room next to it.
 */
const TABS: Array<{ id: TabId; label: string; lens?: StageLens; beside?: boolean }> = [
  { id: "bottleneck", label: "Bottleneck", lens: "bottleneck" },
  { id: "energy", label: "Energy", lens: "energy" },
  { id: "package", label: "Area", lens: "floorplan" },
  { id: "thermal", label: "Thermal", lens: "thermal" },
  { id: "memory", label: "Memory", lens: "memory" },
  { id: "sweep", label: "Sweep", lens: "bottleneck", beside: true },
  { id: "provenance", label: "Sources" },
  { id: "extraction", label: "Extraction" },
  { id: "yaml", label: "Chip file" },
];

interface Props {
  tab: StageTab;
  setTab: (t: StageTab) => void;
  result: EvaluateResponse | null;
  evaluating?: boolean;
  /** The evaluation failed: there is no result, and the reason is shown above. */
  failed?: boolean;
  hardwareLabel?: string;
  sweep: SweepResponse | null;
  /** The points on screen are from before the last edit. */
  sweepStale?: boolean;
  sweepLoading: boolean;
  sweepError: string | null;
  /** The setting being swept. */
  sweepParam?: string | null;
  onSweep: (a: Assumption) => void;
  /** Sweep the same setting over other values. */
  onSweepValues: (param: string, values: SweepValue[]) => void;
  /** Make a swept value the design's own. */
  onUseValue: (param: string, value: SweepValue) => void;
  names: Names;
  models: ModelEntry[];
  /** Bring a model in from Hugging Face; resolves to its id. */
  onImportModel: (source: string) => Promise<string>;
  /** Name of the design a sweep is compared to. */
  baselineName?: string | null;
  selectedSegment: string | null;
  onSelectSegment: (id: string | null) => void;
  effectiveYaml: string;
  onApplyYaml: (yaml: string) => void;
  /** Unapplied editor text of this design, kept with the design so it can never be applied to another. */
  yamlDraft: string | null;
  onYamlDraft: (draft: string | null) => void;
  onAssert: (path: string, v: unknown, src: string) => void;
  extraction: ExtractResponse | null;
  onAttach: () => void;
  onSavePreset: (name: string, kind: string, yaml: string) => Promise<void>;
  onTryHardware: (yaml: string, label: string) => void;
  hosted: boolean;
  hotspotAvailable?: boolean;
  verifying?: boolean;
  verifyNote?: string | null;
  onVerify?: () => void;
  toast: (msg: string) => void;
  /** Every table of the step, unrounded. */
  onExportData?: () => void;
}

/** From this width the drawing stands beside the numbers it explains. In a narrower pane it goes above them. */
const BESIDE_MIN = 860;
const TABS_H = 36;

/**
 * One design. A tab picks the question; the drawing and the numbers below it are two answers about the same parts: the
 * part a table puts first is lit in the drawing, and pointing at either one marks it in the other.
 */
export function PrimaryStage(p: Props) {
  const active: TabId = p.tab === "floorplan" ? "package" : p.tab;
  const visibleTabs = TABS.filter((t) => t.id !== "extraction" || p.extraction !== null || active === "extraction");
  const { lens: tabLens, beside: besideOnly } = TABS.find((t) => t.id === active)!;
  // Tabs that are not about a part of the chip leave the drawing as it is.
  const lensRef = useRef<StageLens>("bottleneck"), bodyRef = useRef<HTMLDivElement>(null);
  if (tabLens) lensRef.current = tabLens;
  const lens = lensRef.current;

  const [paneRef, pane] = useElementSize<HTMLDivElement>({ width: 1200, height: 700 });
  const busyFirst = Boolean(p.evaluating && !p.result);
  const limit = p.result?.feasible === false ? limitOf(p.result) : null;
  const notEvaluated = Boolean(p.failed || (limit && !limit.ruledOut));
  // A configuration that cannot be built has no drawing, and leaves no room for one.
  const drawable = !p.failed && !limit;
  const beside = drawable && pane.width >= BESIDE_MIN;
  const [stageWidth, setStageWidth] = useState<number | null>(null);
  const stageW = Math.round(Math.max(320, Math.min(pane.width - 460, stageWidth ?? pane.width * 0.44)));
  const [stageHeight, setStageHeight] = useState<number | null>(null);
  // Above the numbers, the drawing takes a third of the window so that the numbers keep the larger share.
  const stageH = stageHeight ?? Math.round(Math.max(200, Math.min(320, window.innerHeight / 3)));
  const showStage = beside || (drawable && tabLens != null && !besideOnly);
  // In a narrow window the page scrolls and this pane is as tall as what is in it, so its height says nothing.
  const room = useMediaQuery("(max-width: 900px)") ? null : pane.height - TABS_H;
  // Panes without a result say why, rather than report every value as missing from the design.
  const pending = busyFirst ? (showStage ? <></> : <Busy title={`Evaluating ${p.hardwareLabel || "design"}`} />)
    : notEvaluated ? <EmptyNote>Not evaluated. The message above says why.</EmptyNote>
    : limit ? <EmptyNote>No results: this design does not run. The message above says why.</EmptyNote> : null;

  // The row or block under the pointer, else the row that was clicked.
  const [pointed, setPointed] = useState<Focus | null>(null);
  useEffect(() => setPointed(null), [active]);
  const chain = p.result?.binding_chain ?? [];
  const picked = useMemo(() => {
    const seg = active === "bottleneck" ? chain.find((s) => s.id === p.selectedSegment) : undefined;
    return seg ? timeFocus(seg) : null;
  }, [active, chain, p.selectedSegment]);
  const focus = pointed ?? picked;
  const lit = focus ?? lensTop(lens, p.result);

  // While a change is evaluated, what is on screen is from before it. A sweep keeps its own numbers, and says so itself.
  const dimmed = p.evaluating && p.result ? `opacity-60 ${STALE}` : undefined;
  const stage = busyFirst ? (
    <div className="grid h-full place-items-center"><BusyPane title={<Elapsed>{`Running the engine on ${p.hardwareLabel || "this design"}`}</Elapsed>} subtitle="Timing every operation of one step on this chip. Up to two minutes for our own designs" /></div>
  ) : (
    <PackagePlan lens={lens} result={p.result} focus={focus} onPoint={setPointed} />
  );

  return (
    <div ref={paneRef} className="flex min-h-0 min-w-0 flex-1 flex-col bg-bg narrow:flex-none">
      <UnderlineTabs<TabId>
        className="narrow:sticky narrow:top-0 narrow:z-20"
        ariaLabel="Analysis"
        value={active}
        onChange={(t) => p.setTab(t)}
        tabs={visibleTabs}
        right={drawable && p.result && active !== "yaml" && active !== "extraction" ? (
          <Downloads page={bodyRef} name={() => `${p.hardwareLabel ?? "design"}_${visibleTabs.find((t) => t.id === active)!.label}`}
            data={p.onExportData ? { label: "All numbers of this step", sub: "ZIP: every table as CSV and JSON, unrounded", save: p.onExportData } : null} />
        ) : undefined}
      />

      <div ref={bodyRef} className="flex min-h-0 flex-1 narrow:flex-none">
        {beside && (
          <>
            <div style={{ width: stageW }} className={cn("shrink-0 overflow-hidden bg-bg transition-opacity duration-150 narrow:min-h-[320px]", dimmed)}>{stage}</div>
            <ResizeHandle
              direction="horizontal"
              ariaLabel="Resize the drawing and the numbers"
              value={(stageW / pane.width) * 100}
              onDelta={(dx) => setStageWidth((w) => Math.max(320, Math.min(pane.width - 460, (w ?? stageW) + dx)))}
              onReset={() => setStageWidth(null)}
            />
          </>
        )}

        <div className={cn("@container min-h-0 min-w-0 flex-1 overflow-auto [scrollbar-gutter:stable] transition-opacity duration-150 narrow:overflow-visible", active !== "sweep" && dimmed)}>
          {!beside && showStage && (
            <>
              <div style={{ height: stageH }} className="shrink-0 overflow-hidden bg-bg">{stage}</div>
              <ResizeHandle
                direction="vertical"
                ariaLabel="Resize the drawing and the numbers"
                onDelta={(dy) => setStageHeight((h) => Math.max(180, Math.min(640, (h ?? stageH) + dy)))}
                onReset={() => setStageHeight(null)}
              />
            </>
          )}

          {active === "thermal" && (
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-b border-rule px-4 py-2">
              <span className="text-[12px] text-ink-2">Solver <span className="text-ink">{thermalSolver(p.result)}</span></span>
              {p.hotspotAvailable && p.onVerify ? (
                <Button size="sm" variant="primary" disabled={!!p.verifying} onClick={p.onVerify}>
                  <Flame className="h-3 w-3" /> {p.verifying ? (p.verifyNote || "Running HotSpot…") : "Verify with HotSpot"}
                </Button>
              ) : <InstallHotSpot toast={p.toast} />}
            </div>
          )}

          {active === "sweep" && <SweepView p={p} room={room} onPoint={setPointed} />}

          {active === "bottleneck" && (pending ?? <BottleneckView chain={chain} fixedRanks={isChipSpec(p.effectiveYaml)} lit={lit} selected={p.selectedSegment} onSelect={p.onSelectSegment} onPoint={setPointed} />)}

          {active === "energy" && (pending ?? <EnergyView rows={p.result?.energy_breakdown ?? []} lit={lit} onPoint={setPointed} />)}

          {active === "package" && (pending ?? <AreaView result={p.result} lit={lit} onPoint={setPointed} />)}

          {active === "thermal" && (pending ?? <ThermalView result={p.result} hotspotAvailable={!!p.hotspotAvailable} />)}

          {active === "memory" && (p.result?.memory_table?.length ? <MemoryTable rows={p.result.memory_table} lit={lit} onPoint={setPointed} /> : pending ?? <EmptyNote>No memory hierarchy reported.</EmptyNote>)}

          {active === "provenance" && (pending ?? <SourcesView rows={p.result?.provenance ?? []} onAssert={p.onAssert} toast={p.toast} />)}

          {active === "extraction" && (
            <ExtractionView extraction={p.extraction} onAttach={p.onAttach} onSavePreset={p.onSavePreset} onTryHardware={p.onTryHardware} hosted={p.hosted} />
          )}

          {active === "yaml" && <YamlView effectiveYaml={p.effectiveYaml} resolvedYaml={p.result?.resolved_yaml ?? ""} draft={p.yamlDraft} onDraft={p.onYamlDraft} onApply={p.onApplyYaml} />}
        </div>
      </div>
    </div>
  );
}

const Busy = ({ title }: { title: string }) => <div className="grid h-[220px] place-items-center"><BusyPane title={title} /></div>;

function InstallHotSpot({ toast }: { toast: (msg: string) => void }) {
  return (
    <UiPopover
      width="w-[340px]"
      trigger={
        <button
          type="button"
          className="inline-flex items-center gap-1.5 rounded border border-rule bg-shell px-2 py-1 text-[11px] text-ink-2 transition-colors hover:border-rule-strong hover:text-ink"
        >
          <Flame className="h-3 w-3 text-ink-3" />
          <span>Install HotSpot</span>
        </button>
      }
    >
      <div className="flex flex-col gap-2 p-2 text-[11.5px]">
        <div className="font-medium text-ink">HotSpot 7.0 not installed on this server</div>
        <p className="leading-relaxed text-ink-2">
          Fast power-density and board-power screening is active. Install HotSpot to solve 3D steady-state die &amp; HBM junction temperatures (°C).
        </p>
        <div className="flex items-center justify-between gap-2 rounded border border-rule bg-shell px-2 py-1.5">
          <code className="num truncate text-[11px] text-ink">bash third_party/hotspot/install.sh</code>
          <button
            type="button"
            onClick={() => void copyText("bash third_party/hotspot/install.sh").then(() => toast("Copied install command"))}
            className="hit inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-accent hover:underline"
          >
            <Copy className="h-3 w-3" /> Copy
          </button>
        </div>
      </div>
    </UiPopover>
  );
}

/* ---------------- shared table bits ---------------- */

const ROW_H = 32;

function Th({ children, right, className }: { children: ReactNode; right?: boolean; className?: string }) {
  return <th className={cn("h-8 px-3 text-[11px] font-medium whitespace-nowrap text-ink-3", right ? "text-right" : "text-left", className)}>{children}</th>;
}

function Td({ children, right, mono, className, title }: { children: ReactNode; right?: boolean; mono?: boolean; className?: string; title?: string }) {
  return <td title={title} className={cn("h-8 px-3 text-[12px] text-ink", right && "text-right", mono && "num whitespace-nowrap tabular-nums", className)}>{children}</td>;
}

/** On a narrow window the table scrolls sideways by itself; `wide` keeps its text columns readable there. */
function Table({ head, children, wide }: { head: ReactNode; children: ReactNode; wide?: boolean }) {
  return (
    <div className="narrow:overflow-x-auto">
      <table className={cn("w-full border-collapse", wide && "narrow:min-w-[620px]")}>
        <thead className="sticky top-0 z-[1] bg-bg narrow:static"><tr className="border-b border-rule">{head}</tr></thead>
        <tbody className="[&>tr]:border-b [&>tr]:border-rule">{children}</tbody>
      </table>
    </div>
  );
}

function ShareBar({ pct, color, faded }: { pct: number; color: string; faded?: boolean }) {
  return (
    <div className="h-2 w-full overflow-hidden rounded-sm bg-hover">
      <div className="h-full rounded-sm transition-[width] duration-300" style={{ width: `${Math.max(0, Math.min(100, pct))}%`, background: color, opacity: faded ? 0.35 : 1 }} />
    </div>
  );
}

type Point = (f: Focus | null) => void;

/** Pointing at a row lights its part of the drawing. */
const pointAt = (focus: Focus, onPoint: Point) => ({ onMouseEnter: () => onPoint(focus), onMouseLeave: () => onPoint(null) });

/** Whether a row is lit: it is the one pointed at, or its part is. */
const isLit = (row: Focus, lit: Focus | null) => (lit?.row != null && lit.row.label === row.row?.label) || samePart(lit?.role, row.role);

/* ---------------- Sweep ---------------- */

/** One setting against the results. The setting is picked here, so sweeping needs nothing outside this tab. */
function SweepView({ p, room, onPoint }: {
  p: Props;
  /** Height for the plot, its controls and the table under it. Null when the page scrolls. */
  room: number | null;
  onPoint: Point;
}) {
  const [metric, setMetric] = useState<SweepMetric>("tokens_per_s");
  const [cursor, setCursor] = useState<number | null>(null);
  const settings = p.result?.assumptions_card ?? [];
  const menu = useMemo(() => sweepMenu(settings), [settings]);
  const { sweep, sweepParam: param } = p;
  const label = param ? cleanLabel(param, sweep?.param_label ?? param) : "";
  const title = (
    <span className="inline-flex max-w-full items-center gap-1.5 font-normal text-ink-2">
      {/* The tab says it too, so a narrow pane keeps the room for the setting's name. */}
      <span className="@max-[620px]:sr-only">Sweep</span>
      <MenuSelect
        ariaLabel="Setting to sweep"
        value={param ?? ""}
        groups={menu}
        loading={!menu.length}
        onChange={(path) => { const a = settings.find((x) => x.path === path); if (a) p.onSweep(a); }}
        triggerLabel={label || undefined}
        className="h-7 text-[12px] font-medium"
      />
    </span>
  );
  const values = sweep?.points.map((pt) => pt.value) ?? [];
  const byName = isCategorical(values);
  if (!sweep || !param || (!byName && sweep.points.every((pt) => pt.pending))) {
    return (
      <div className="px-4 py-3">
        <div className="flex min-h-9 items-center pb-2 text-[12px]">{title}</div>
        {p.sweepError ? <div className="rounded-md bg-danger-soft px-3 py-2 text-[12px] text-danger" role="alert">{cleanReason(p.sweepError)}</div>
          : <div className="grid h-[300px] place-items-center">{p.failed ? <EmptyNote>Not evaluated. The message above says why.</EmptyNote> : <BusyPane title={<Elapsed>Running the engine for each value</Elapsed>} subtitle="A value appears as soon as it is done" />}</div>}
      </div>
    );
  }

  const nameOf = (v: SweepValue) => valueName(param, v, p.names);
  const now = currentValue(param, p.effectiveYaml, p.names, settings);
  // Choosing another preset means opening it, which is done from its own tab.
  const use = param === "hardware.extends" ? undefined : (v: SweepValue) => p.onUseValue(param, v);
  // One operating point, wherever it is pointed at: the drawing lights what limits it.
  const light = (pt: SweepPoint | null) =>
    onPoint(pt?.binding_label ? { role: bindingRole(pt.binding_label), row: { label: pt.binding_label, note: `${label} ${nameOf(pt.value)}` } } : null);
  // Where no value runs there is nothing to compare, and the rows say why for each, unless the banner has said it.
  const runs = sweep.points.some((pt) => pt.feasible !== false);
  const said = p.result?.feasible === false ? limitOf(p.result).reason : null;
  const repeats = !runs && said != null && sweep.points.every((pt) => limitOf(pt).reason === said);
  const same = <EmptyNote>The same holds at every value: {values.map(nameOf).join(", ")}.</EmptyNote>;
  const frame = (figure: ReactNode) => <div className={cn("transition-opacity", p.sweepStale && ["opacity-40", STALE])} aria-busy={p.sweepLoading || undefined}>{figure}</div>;
  const toolbar = <div className="flex h-12 items-center border-b border-rule px-4 text-[12px]">{title}</div>;
  if (repeats) return frame(<>{toolbar}{same}</>);

  if (byName) {
    const ofModels = param === "workload.model";
    const facts = (v: SweepValue) => { const m = p.models.find((x) => x.id === v); return m && modelFacts(m); };
    return frame(
      <CategorySweep
        sweep={sweep}
        title={title}
        current={now}
        nameOf={nameOf}
        factsOf={ofModels ? facts : undefined}
        ranked={ofModels || param === "hardware.extends"}
        baseline={p.baselineName}
        onCursor={light}
        onUse={use}
        onRemove={ofModels ? (v) => p.onSweepValues(param, values.filter((x) => x !== v)) : undefined}
        add={ofModels && (
          <MenuSelect
            ariaLabel="Add model"
            value=""
            onChange={(id) => p.onSweepValues(param, [...values.filter((v) => v !== id), id])}
            groups={modelGroups(p.models.filter((m) => !values.includes(m.id)))}
            searchable
            bare
            lookup={hubLookup(p.onImportModel)}
            triggerLabel={<span className="inline-flex items-center gap-1.5"><Plus className="h-3.5 w-3.5" aria-hidden /> Add model</span>}
            className="h-7 border-transparent bg-transparent text-[12px] font-medium text-accent hover:border-transparent hover:bg-hover"
          />
        )}
      />,
    );
  }

  const current = values.findIndex((v) => String(v) === String(now));
  const point = (i: number | null) => { setCursor(i); light(i != null ? sweep.points[i] : null); };
  const useAt = use && ((i: number) => use(values[i]));
  return frame(
    <>
      {runs ? (
        <div className="border-b border-rule px-4 pt-3 pb-2">
          <EdaSweepPlot
            sweep={sweep}
            metric={metric}
            unit={SWEEP_METRICS.find((m) => m.id === metric)!.unit}
            title={title}
            baseline={p.baselineName}
            current={current}
            cursor={cursor}
            onCursor={point}
            onUse={useAt}
            nameOf={nameOf}
            height={room == null ? 240 : Math.max(180, Math.min(340, room - 104 - ROW_H * (sweep.points.length + 1)))}
            toolbar={<Segmented<SweepMetric> ariaLabel="Sweep metric" mono value={metric} onChange={setMetric} options={SWEEP_METRICS.map((m) => ({ value: m.id, label: m.label }))} />}
          />
        </div>
      ) : toolbar}
      <SweepTable sweep={sweep} metric={metric} current={current} cursor={cursor} onCursor={point} onUse={useAt} nameOf={nameOf} />
    </>,
  );
}

function SweepTable({ sweep, metric, current, cursor, onCursor, onUse, nameOf }: {
  sweep: SweepResponse;
  metric: SweepMetric;
  current: number;
  cursor: number | null;
  onCursor: (i: number | null) => void;
  onUse?: (i: number) => void;
  nameOf: (v: SweepValue) => string;
}) {
  const base = new Map((sweep.compare_points ?? []).filter((c) => c.feasible !== false && !c.pending).map((c) => [String(c.value), c]));
  return (
    <Table head={<><Th>{cleanLabel(sweep.param, sweep.param_label ?? sweep.param)}</Th>{SWEEP_METRICS.map((m) => <Th key={m.id} right className={cn(m.id === metric && "text-ink")}>{m.label}</Th>)}<Th className="w-[34%]">Limited by</Th></>}>
      {sweep.points.map((pt, i) => {
        const limit = pt.feasible === false ? limitOf(pt) : null;
        const use = onUse && i !== current ? () => onUse(i) : undefined;
        return (
          <tr
            key={i}
            aria-current={i === current || undefined}
            title={use && !limit ? `Click to use ${nameOf(pt.value)}` : undefined}
            onMouseEnter={() => onCursor(i)}
            onMouseLeave={() => onCursor(null)}
            onClick={use}
            {...(use ? pressable(use) : {})}
            className={cn(cursor === i && "bg-shell", i === current && "font-medium", use && "cursor-pointer")}
          >
            <Td mono>{nameOf(pt.value)}{i === current && <span className="ml-2 font-sans text-[11px] font-normal text-accent">current</span>}</Td>
            {limit ? (
              <td colSpan={4} className="px-3 py-1.5 text-[12px] leading-[17px] font-normal text-ink-2">
                <LimitBadge limit={limit} className="mr-1.5 align-[1px]" />{limit.reason}
              </td>
            ) : pt.pending ? (
              <td colSpan={4} className="h-8 px-3 text-[12px] font-normal text-ink-3">Evaluating…</td>
            ) : (
              <>
                {SWEEP_METRICS.map((m) => (
                  <Td key={m.id} right mono>
                    {m.id === metric && base.has(String(pt.value)) && <span className="mr-2 text-[11px] font-normal"><Delta cur={pt[m.id]} base={base.get(String(pt.value))![m.id]} better={m.better} /></span>}
                    {fmtNum(pt[m.id], m.digits)}
                  </Td>
                ))}
                <Td className="font-normal text-ink-2">{pt.binding_label ? partName(pt.binding_label) : "—"}</Td>
              </>
            )}
          </tr>
        );
      })}
    </Table>
  );
}

/* ---------------- Where the time, the energy and the area go ---------------- */

interface Share { id: string; label: string; role: string | null; pct: number; amount?: number | null; cells: ReactNode; title?: string }

/** A total by part, largest first. Blue is what the drawing shows blue: every row spent in the part that is lit. */
function Breakdown({ head, of, rows, foot, lit, selected, onSelect, onPoint }: {
  head: [string, ReactNode];
  /** What the shares add up to: "step", "energy" or "die". */
  of: string;
  rows: Share[];
  foot?: ReactNode;
  lit: Focus | null;
  selected?: string | null;
  onSelect?: (id: string | null) => void;
  onPoint: Point;
}) {
  const max = Math.max(...rows.map((r) => r.pct), 1e-6);
  return (
    <Table head={<><Th className="w-[34%] @[760px]:w-[27%]">{head[0]}</Th><Th className="w-[26%] @[760px]:w-[23%]">Share</Th><Th right>{""}</Th>{head[1]}</>}>
      {rows.map((r) => {
        const row: Focus = { role: r.role, row: { label: r.label, note: `${fmtShare(r.pct, r.amount)} of ${of}` } };
        const on = isLit(row, lit);
        const picked = selected != null && selected === r.id;
        const pick = onSelect && (() => onSelect(picked ? null : r.id));
        return (
          <tr
            key={r.id}
            title={[r.label, r.title].filter(Boolean).join("\n")}
            {...pointAt(row, onPoint)}
            onClick={pick}
            {...(pick ? pressable(pick) : {})}
            aria-selected={onSelect ? picked : undefined}
            className={cn(pick && "cursor-pointer", picked ? "bg-accent-soft" : "hover:bg-shell")}
          >
            <Td className={cn("max-w-0 truncate", on && "font-medium")}>{partName(r.label)}</Td>
            <Td><Bar of={r.pct / max} on={on} /></Td>
            <Td right mono>{fmtShare(r.pct, r.amount)}</Td>
            {r.cells}
          </tr>
        );
      })}
      {foot}
    </Table>
  );
}

const timeFocus = (s: BindingSegment): Focus => ({ role: bindingRole(s.label), row: { label: s.label, note: `${fmtShare(s.share_pct, s.time_ms)} of step` } });

function BottleneckView({ chain, fixedRanks, lit, selected, onSelect, onPoint }: {
  chain: BindingSegment[];
  /** The design runs as the one chip its spec states, so it has no TP or PP to set. */
  fixedRanks: boolean;
  lit: Focus | null;
  selected: string | null;
  onSelect: (id: string | null) => void;
  onPoint: Point;
}) {
  if (!chain.length) return <EmptyNote>No step-time breakdown for this configuration.</EmptyNote>;
  return (
    <Breakdown
      head={["Step time in", <><Th right>ms</Th><Th className="hidden w-[34%] @[760px]:table-cell">Detail</Th></>]}
      of="step"
      rows={[...chain].sort((a, b) => b.share_pct - a.share_pct).map((s) => ({ s, detail: segmentDetail(s), knobs: (s.related_knobs ?? []).filter((k) => !fixedRanks || !k.startsWith("workload.parallelism.")) })).map(({ s, detail, knobs }) => ({
        id: s.id, label: s.label, role: bindingRole(s.label), pct: s.share_pct, amount: s.time_ms,
        title: [detail, knobs.length ? `Set by ${knobs.join(", ")}` : ""].filter(Boolean).join(". ") || undefined,
        cells: (
          <>
            <Td right mono>{fmtSmall(s.time_ms, 3)}</Td>
            <Td className="hidden max-w-0 truncate text-ink-2 @[760px]:table-cell">{detail ?? s.category ?? "—"}</Td>
          </>
        ),
      }))}
      lit={lit} selected={selected} onSelect={onSelect} onPoint={onPoint}
    />
  );
}

function EnergyView({ rows, lit, onPoint }: { rows: EnergyRow[]; lit: Focus | null; onPoint: Point }) {
  if (!rows.length) return <EmptyNote>No energy breakdown reported.</EmptyNote>;
  const total = rows.reduce((s, r) => s + (r.mj_per_token ?? 0), 0);
  const showBytes = rows.some((r) => r.bytes_per_token);
  return (
    <Breakdown
      head={["Energy in", <><Th right>mJ/tok</Th>{showBytes && <Th right>MB/tok</Th>}</>]}
      of="energy"
      rows={rows.map((r) => ({
        id: r.label, label: r.label, role: bindingRole(r.label), pct: r.share_pct ?? (total > 0 ? (r.mj_per_token / total) * 100 : 0), amount: r.mj_per_token,
        cells: (
          <>
            <Td right mono>{fmtSmall(r.mj_per_token, 3)}</Td>
            {showBytes && <Td right mono>{r.bytes_per_token ? fmtSmall(r.bytes_per_token / 1e6, 3) : "—"}</Td>}
          </>
        ),
      }))}
      lit={lit}
      onPoint={onPoint}
    />
  );
}

function AreaView({ result, lit, onPoint }: { result: EvaluateResponse | null; lit: Focus | null; onPoint: Point }) {
  const { regions, total, offDieMemory } = dieArea(result);
  // The area is the package's compute silicon, however many dies it is on.
  const dies = computeDieCount(result);
  if (!regions.length || !total) {
    const mm2 = <span className="num text-ink">{fmtNum(total, 0)} mm²</span>;
    return (
      <EmptyNote>
        {!total ? "Die area not reported for this design."
          : <>{dies > 1 ? <>The package has {mm2} of compute silicon across {dies} compute dies.</> : <>One die is {mm2}.</>} How it is divided is not reported.</>}
      </EmptyNote>
    );
  }
  const beside: Focus = { role: "memory", row: { label: "Memory", note: `${fmtNum(offDieMemory, 0)} mm² off the compute ${dies > 1 ? "dies" : "die"}` } };
  return (
    <Breakdown
      head={["Die area in", <Th right>mm²</Th>]}
      of={dies > 1 ? "compute silicon" : "die"}
      rows={regions.map((r) => ({ id: r.label, label: r.label, role: r.role, pct: (r.mm2 / total) * 100, amount: r.mm2, cells: <Td right mono>{fmtNum(r.mm2, 1)}</Td> }))}
      foot={
        <>
          <tr>
            <Td className="font-medium">{dies > 1 ? `All ${dies} compute dies` : "One die"}</Td><Td>{""}</Td><Td>{""}</Td>
            <Td right mono className="font-medium">{fmtNum(total, 0)}</Td>
          </tr>
          {(offDieMemory ?? 0) > 0 && (
            <tr {...pointAt(beside, onPoint)} className="hover:bg-shell">
              <Td className={isLit(beside, lit) ? "font-medium" : "text-ink-2"}>Memory off the compute {dies > 1 ? "dies" : "die"}</Td><Td>{""}</Td><Td>{""}</Td>
              <Td right mono>{fmtNum(offDieMemory, 1)}</Td>
            </tr>
          )}
        </>
      }
      lit={lit}
      onPoint={onPoint}
    />
  );
}

/* ---------------- Memory ---------------- */

function MemoryTable({ rows, lit, onPoint }: { rows: MemoryRow[]; lit: Focus | null; onPoint: Point }) {
  const maxBw = Math.max(...rows.map((r) => r.bandwidth_gb_s ?? 0), 1);
  return (
    <Table head={<><Th>Level</Th><Th>Technology</Th><Th right>Capacity</Th><Th right>Bandwidth</Th><Th className="hidden w-full min-w-[80px] @[600px]:table-cell">{""}</Th><Th right>pJ/bit</Th></>}>
      {rows.map((r, i) => {
        const row = tierFocus(r);
        const on = isLit(row, lit);
        return (
          <tr key={`${r.tier}-${i}`} className="hover:bg-shell" {...pointAt(row, onPoint)}>
            <Td className={cn("@[600px]:whitespace-nowrap", on && "font-medium")} title={`${r.tier} in the chip file`}>{memoryLevelName(r.tier)}</Td>
            <Td className="text-ink-2 @[600px]:whitespace-nowrap">{r.technology != null ? memoryName(String(r.technology)) : "—"}</Td>
            <Td right mono>{fmtCap(r.capacity_gb)}</Td>
            <Td right mono>{fmtBw(r.bandwidth_gb_s)}</Td>
            <Td className="hidden @[600px]:table-cell">{r.bandwidth_gb_s != null && <Bar of={r.bandwidth_gb_s / maxBw} on={on} />}</Td>
            <Td right mono>{r.energy_pj_per_bit != null ? fmtNum(r.energy_pj_per_bit, 2) : "—"}</Td>
          </tr>
        );
      })}
    </Table>
  );
}

/* ---------------- Thermal ---------------- */

function ThermalView({ result, hotspotAvailable }: { result: EvaluateResponse | null; hotspotAvailable: boolean }) {
  const raw = asRec(result?.raw_summary);
  const th = asRec(raw.thermal);
  const snap = asRec(raw.snapshot);
  const density = asNum(th.w_per_mm2) ?? asNum(raw.power_density_w_mm2) ?? asNum(snap.power_density_w_mm2);
  // Only limits the hardware states — never a placeholder budget.
  const maxD = asNum(th.max_w_per_mm2) ?? asNum(raw.max_w_per_mm2) ?? asNum(snap.max_w_per_mm2);
  const onDieW = asNum(raw.power_on_die_w) ?? asNum(th.power_on_die_w) ?? asNum(snap.power_on_die_w);
  const limitC = asNum(th.limit_c) ?? asNum(th.cooling_limit_c) ?? asNum(raw.cooling_limit_c) ?? asNum(snap.cooling_limit_c);
  const throttle = asNum(raw.throttle_factor) ?? asNum(th.throttle_factor) ?? asNum(snap.throttle_factor);
  const peakC = result?.headline?.peak_temp_c ?? asNum(th.peak_temp_c);
  const dieArea = result?.headline?.die_area_mm2 ?? asNum(th.area_mm2);
  const dies = computeDieCount(result);
  const packageW = result?.headline?.power_w ?? asNum(raw.power_w);
  const boardW = th.board_limit_status === "checked" ? asNum(th.board_limit_w) : null;
  const unscreened = th.status === "unchecked" && density == null;
  const whyNot = typeof th.unchecked_reason === "string" && th.unchecked_reason ? th.unchecked_reason : null;
  const vendorScope = typeof th.unchecked_detail === "string" && th.unchecked_detail ? th.unchecked_detail : null;
  const ratio = density != null && maxD && maxD > 0 ? density / maxD : null;
  const boardRatio = ratio == null && packageW != null && boardW && boardW > 0 ? packageW / boardW : null;
  const layers = Array.isArray(th.layer_temperatures_c)
    ? (th.layer_temperatures_c as Array<{ name: string; peak_c: number; mean_c?: number }>)
    : [];
  const notScreened = <span className="text-ink-3">Not screened</span>;
  const coolingParts = [maxD != null ? `${fmtNum(maxD, 2)} W/mm²` : null, limitC != null ? `${fmtNum(limitC, 0)} °C junction` : null].filter(Boolean);
  // Without the numbers of the bar above.
  const rows: Array<[string, ReactNode]> = [
    ...(boardRatio == null ? [["Package power", <span className="num">{packageW != null ? `${fmtNum(packageW, 1)} W` : "—"}</span>] as [string, ReactNode]] : []),
    ...(boardW != null && boardRatio == null ? [["Board power limit", <span className="num">{fmtNum(boardW, 0)} W per chip</span>] as [string, ReactNode]] : []),
    ["On-die power", onDieW != null ? <span className="num">{fmtNum(onDieW, 1)} W</span> : unscreened ? notScreened : <span className="num">—</span>],
    [dies > 1 ? `Die area, ${dies} compute dies` : "Die area", <span className="num">{dieArea != null ? `${fmtNum(dieArea, 0)} mm²` : "—"}</span>],
    ["Power density", density != null ? <span className="num">{fmtNum(density, 3)} W/mm²</span> : unscreened ? notScreened : <span className="num">—</span>],
    ["Cooling limit", coolingParts.length ? <span className="num">{coolingParts.join(" · ")}</span> : <span className="text-ink-3">Not stated for this hardware</span>],
    ["Peak junction", peakC != null ? <span className="num">{fmtNum(peakC, 1)} °C</span> : <span className="text-ink-3">{hotspotAvailable ? "Not solved. Verify with HotSpot." : "Not solved"}</span>],
    ["Throttle factor", <span className="num">{throttle != null ? fmtNum(throttle, 3) : "—"}</span>],
    ["Status", (
      <span className="flex flex-col gap-0.5">
        <span>{String(thermalStatus(result) ?? (whyNot ? `Thermal screen not run: ${whyNot}` : "—"))}</span>
        {vendorScope && <span className="text-[11px] text-ink-3">Vendor disclosure: {vendorScope}</span>}
      </span>
    )],
  ];
  return (
    <div className="flex flex-col">
      {ratio != null && (
        <div className="border-b border-rule px-4 py-3">
          <div className="mb-1.5 flex justify-between text-[11px] text-ink-3">
            <span>On-die power density vs cooling limit</span>
            <span className="num">{fmtNum(density, 3)} / {fmtNum(maxD, 2)} W/mm² ({fmtNum(ratio * 100, 1)}%)</span>
          </div>
          <ShareBar pct={Math.max(ratio * 100, 1.5)} color={ratio > 0.85 ? "var(--danger)" : ratio > 0.6 ? "var(--s4)" : "var(--s1)"} />
        </div>
      )}
      {boardRatio != null && (
        <div className="border-b border-rule px-4 py-3">
          <div className="mb-1.5 flex justify-between text-[11px] text-ink-3">
            <span>Package power vs board power limit</span>
            <span className="num">{fmtNum(packageW, 0)} / {fmtNum(boardW, 0)} W ({fmtNum(boardRatio * 100, 1)}%)</span>
          </div>
          <ShareBar pct={Math.min(100, Math.max(boardRatio * 100, 1.5))} color={boardRatio > 0.95 ? "var(--danger)" : boardRatio > 0.75 ? "var(--s4)" : "var(--s1)"} />
        </div>
      )}
      <Table head={<><Th className="w-[40%]">Quantity</Th><Th>Value</Th></>}>
        {rows.map(([k, v]) => (
          // A vendor note may hold a link, which has no space to break at and would push the table under its neighbor.
          <tr key={k} className="hover:bg-shell"><Td className="text-ink-2">{k}</Td><Td className="py-1.5 [overflow-wrap:anywhere]">{v}</Td></tr>
        ))}
      </Table>
      {layers.length > 0 && (
        <div className="border-t border-rule">
          <div className="px-4 pt-3 pb-1 text-[11px] text-ink-3">HotSpot layer temperatures</div>
          <Table head={<><Th className="w-[40%]">Layer</Th><Th right>Peak (°C)</Th><Th right>Mean (°C)</Th></>}>
            {layers.slice(0, 6).map((ly) => (
              <tr key={ly.name} className="hover:bg-shell">
                <Td className="text-ink-2">{ly.name}</Td>
                <Td right mono>{fmtNum(ly.peak_c, 1)}</Td>
                <Td right mono>{ly.mean_c != null ? fmtNum(ly.mean_c, 1) : "—"}</Td>
              </tr>
            ))}
          </Table>
        </div>
      )}
    </div>
  );
}

/* ---------------- Sources (grouped plain-English provenance with inline override) ---------------- */

const PROV_FRIENDLY: Record<string, { name: string; unit?: string }> = {
  "hardware.logic.fold_pipelining": { name: "Fold pipelining" },
  "hardware.logic.weight_load_mode": { name: "Weight load mode" },
  "hardware.logic.weight_load_rows_per_cycle": { name: "Weight rows / cycle" },
  "hardware.logic.partial_sum_unit": { name: "Partial-sum unit" },
  "hardware.logic.vector_banks_per_array": { name: "Vector banks / array" },
  "hardware.logic.split_reduction": { name: "Split reduction" },
  "hardware.logic.meshes.int8": { name: "INT8 64×64 mesh energy", unit: "pJ/MAC" },
  "hardware.logic.meshes.bf16": { name: "BF16 64×32 mesh energy", unit: "pJ/MAC" },
  "hardware.compute.mxu.area_mm2": { name: "Core area", unit: "mm²" },
  "hardware.compute.mxu.count": { name: "Array count" },
  "hardware.compute.mxu.freq_ghz": { name: "Clock frequency", unit: "GHz" },
  "hardware.compute.mxu.rate_ceiling_ghz": { name: "Max clock", unit: "GHz" },
  "hardware.compute.mxu.leakage_w": { name: "Leakage power", unit: "W" },
  "hardware.compute.mxu.energy_pj_per_mac.bf16": { name: "BF16 energy / MAC", unit: "pJ" },
  "hardware.compute.mxu.energy_pj_per_mac.int8": { name: "INT8 energy / MAC", unit: "pJ" },
  "hardware.compute.mxu.emulates.fp32.passes": { name: "FP32 emulation passes" },
  "hardware.compute.vpu.area_mm2": { name: "Vector area", unit: "mm²" },
  "hardware.compute.vpu.count": { name: "Vector banks" },
  "hardware.compute.vpu.energy_pj_per_flop": { name: "Energy / FLOP", unit: "pJ" },
};

const PLAIN_DEFAULTS: Record<string, string> = {
  "hardware.logic.fold_pipelining": "Loads weights before each tile starts (no compute overlap)",
  "hardware.logic.weight_load_mode": "Shifts weights row-by-row through the array",
  "hardware.logic.weight_load_rows_per_cycle": "Loads one weight row per clock cycle",
  "hardware.logic.partial_sum_unit": "Accumulates partial sums on the vector unit",
  "hardware.logic.vector_banks_per_array": "One vector bank paired with each matrix array",
  "hardware.logic.split_reduction": "Runs each matrix reduction on a single array",
};

function cleanProvLabel(path: string, label: string): { name: string; unit?: string } {
  if (PROV_FRIENDLY[path]) return PROV_FRIENDLY[path];
  if (path.includes("energy_pj_per_vector_op.")) {
    const op = path.split("energy_pj_per_vector_op.")[1].replace(/_/g, " ");
    return { name: `${op.charAt(0).toUpperCase() + op.slice(1)} energy`, unit: "pJ/op" };
  }
  if (path.includes("peak_macs_per_s.")) {
    const fmt = path.split("peak_macs_per_s.")[1].toUpperCase();
    return { name: `Peak ${fmt} throughput`, unit: "MAC/s" };
  }
  if (path.includes("operand_ingress_bytes_per_s")) {
    return { name: operandIngressLabel(path), unit: "B/s" };
  }
  if (!label.includes(".") && !label.includes("_")) return { name: label };
  const parts = label.replace(/\./g, " ").replace(/_/g, " ").split(/\s+/).filter(Boolean);
  const cleaned = parts.filter((w) => !["compute", "hardware", "mxu", "vpu", "memory", "system", "logic"].includes(w.toLowerCase()));
  const text = (cleaned.length ? cleaned : parts).join(" ");
  return { name: text.charAt(0).toUpperCase() + text.slice(1) };
}

function provGroup(path: string): string {
  if (path.startsWith("hardware.logic.")) return "Defaults";
  if (path.startsWith("hardware.compute.mxu.")) return "Matrix Array";
  if (path.startsWith("hardware.compute.vpu.")) return "Vector Unit";
  return "Memory & System";
}

function formatProvVal(val: unknown, unit?: string): string {
  if (typeof val === "number") {
    if (Math.abs(val) >= 1e9) return `${fmtNum(val / 1e9, 2)} G${unit || ""}`.trim();
    const num = Math.abs(val) >= 100 ? fmtNum(val, 0) : fmtNum(val, 2);
    return unit ? `${num} ${unit}` : num;
  }
  return formatValue(val);
}

function shortSource(path: string, src?: string | null): string {
  if (PLAIN_DEFAULTS[path]) return PLAIN_DEFAULTS[path];
  if (!src) return "45 nm physical baseline";
  const clean = src
    .replace(/https?:\/\/\S+/g, "")
    .replace(/NanGate45 routed Gemmini baseline/gi, "45 nm systolic array baseline")
    .replace(/\s+/g, " ")
    .trim();
  const first = clean.split(/(?<=[.!?])\s+/)[0] || clean;
  return first;     // the cell truncates to the width it has
}

function SourcesView({ rows, onAssert, toast }: { rows: ProvenanceRow[]; onAssert: (path: string, v: unknown, src: string) => void; toast: (m: string) => void }) {
  const [openGroup, setOpenGroup] = useState<string>("Defaults");
  const [filter, setFilter] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [srcRef, setSrcRef] = useState("");

  const groups = useMemo(() => {
    const map = new Map<string, ProvenanceRow[]>();
    for (const r of rows) {
      if (r.path.includes("internal_energy_fraction") || r.path.includes(".shape.")) continue;
      const g = provGroup(r.path);
      if (!map.has(g)) map.set(g, []);
      map.get(g)!.push(r);
    }
    return ["Defaults", "Matrix Array", "Vector Unit", "Memory & System"]
      .filter((g) => map.has(g))
      .map((g) => ({ name: g, items: map.get(g)! }));
  }, [rows]);

  if (!groups.length) return <EmptyNote>No source records reported.</EmptyNote>;

  const activeGroup = groups.find((g) => g.name === openGroup) ?? groups[0];
  const q = filter.trim().toLowerCase();
  const shown = q
    ? activeGroup.items.filter((r) => `${cleanProvLabel(r.path, r.label).name} ${r.path} ${r.source ?? ""} ${r.status ?? ""}`.toLowerCase().includes(q))
    : activeGroup.items;

  const commit = (r: ProvenanceRow) => {
    onAssert(r.path, coerce(draft, r.value), srcRef.trim() || "user override");
    toast(`Asserted ${cleanProvLabel(r.path, r.label).name}`);
    setEditing(null);
  };

  return (
    <div className="flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-2">
        <div className="flex flex-wrap items-center gap-1">
          {groups.map((g) => (
            <button
              key={g.name}
              type="button"
              onClick={() => { setOpenGroup(g.name); setEditing(null); }}
              className={cn(
                "inline-flex h-6 items-center gap-1.5 rounded-[5px] border px-2 text-[11.5px] transition-colors",
                activeGroup.name === g.name
                  ? "border-accent bg-accent-soft font-medium text-accent"
                  : "border-rule bg-raised text-ink-2 hover:border-rule-strong hover:text-ink",
              )}
            >
              <span>{g.name}</span>
              <span className="num text-[10.5px]">{g.items.length}</span>
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter parameters…"
            className="h-6 w-48 rounded-[5px] border border-rule bg-raised px-2 text-[11.5px] outline-none focus:border-accent"
          />
          <span className="num text-[11px] text-ink-3">{shown.length} / {activeGroup.items.length}</span>
        </div>
      </div>
      <Table wide head={<><Th>Parameter</Th><Th>Value</Th><Th>Status</Th><Th>Source reference</Th></>}>
        {shown.map((r, i) => {
          const key = `${r.path}-${i}`;
          const isEdit = editing === key;
          const meta = cleanProvLabel(r.path, r.label);
          return (
            <tr key={key} className="group hover:bg-shell">
              <Td className="max-w-[240px] truncate text-[12px] font-medium text-ink"><span title={r.path}>{meta.name}</span></Td>
              <Td mono className="text-[11.5px]">
                {isEdit ? (
                  <span className="inline-flex flex-wrap items-center gap-1">
                    <input
                      autoFocus
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      onKeyDown={(e) => { if (e.key === "Enter") commit(r); if (e.key === "Escape") setEditing(null); }}
                      className="num h-6 w-24 rounded-[5px] border border-accent bg-raised px-1.5 text-[11.5px] outline-none"
                    />
                    <input
                      value={srcRef}
                      onChange={(e) => setSrcRef(e.target.value)}
                      onKeyDown={(e) => { if (e.key === "Enter") commit(r); if (e.key === "Escape") setEditing(null); }}
                      placeholder="Source reference"
                      className="h-6 w-36 rounded-[5px] border border-rule bg-raised px-1.5 text-[11px] outline-none focus:border-accent"
                    />
                    <span className="flex">
                      <IconButton label="Save" onClick={() => commit(r)} className="text-ok hover:text-ok"><Check className="h-3.5 w-3.5" /></IconButton>
                      <IconButton label="Cancel" onClick={() => setEditing(null)}><X className="h-3.5 w-3.5" /></IconButton>
                    </span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5">
                    {formatProvVal(r.value, meta.unit) || "—"}
                    {r.overridable_as_asserted !== false && (
                      <IconButton
                        reveal
                        label={`Override ${meta.name} with an asserted value`}
                        onClick={() => { setEditing(key); setDraft(editText(r.value)); setSrcRef(""); }}
                        className="-my-1 -mx-1 hover:text-accent"
                      >
                        <Pencil className="h-3 w-3" />
                      </IconButton>
                    )}
                  </span>
                )}
              </Td>
              <Td><StatusPill status={r.status} /></Td>
              <Td className="w-1/2 max-w-0 truncate text-ink-2"><span title={r.source ?? undefined}>{shortSource(r.path, r.source)}</span></Td>
            </tr>
          );
        })}
      </Table>
    </div>
  );
}

function StatusPill({ status }: { status?: string }) {
  if (!status) return <span className="text-ink-3">—</span>;
  const s = status.toLowerCase();
  const tone = /measured|datasheet|cited|verified|explicit/.test(s) ? "ok" : /assum|default|infer|estimate|proxy/.test(s) ? "warn" : /assert/.test(s) ? "accent" : "neutral";
  return (
    <span
      className={cn(
        "rounded-full px-2 py-px text-[11px]",
        tone === "ok" && "bg-ok-soft text-ok",
        tone === "warn" && "bg-warn-soft text-warn",
        tone === "accent" && "bg-accent-soft text-accent",
        tone === "neutral" && "bg-hover text-ink-2",
      )}
    >
      {status}
    </span>
  );
}

/* ---------------- Extraction ---------------- */

function ExtractionView({
  extraction, onAttach, onSavePreset, onTryHardware, hosted,
}: {
  extraction: ExtractResponse | null;
  onAttach: () => void;
  onSavePreset: (name: string, kind: string, yaml: string) => Promise<void>;
  onTryHardware: (yaml: string, label: string) => void;
  hosted: boolean;
}) {
  const [name, setName] = useState(extraction?.suggested_name ?? "");
  useEffect(() => { setName(extraction?.suggested_name ?? ""); }, [extraction]);
  if (!extraction) {
    return <EmptyNote><Button size="sm" onClick={onAttach}>Attach a source</Button></EmptyNote>;
  }
  const kind = extraction.detected_kind ?? "hardware";
  const yaml = extraction.config_yaml ?? "";
  return (
    <div className="flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-2">
        <span className="text-[12px] text-ink-2">Detected <span className="font-medium text-ink">{kind}</span></span>
        <div className="flex items-center gap-1.5">
          {yaml && kind === "hardware" && <Button size="sm" variant="primary" onClick={() => onTryHardware(yaml, name || "extracted")}>Use as hardware</Button>}
          {yaml && !hosted && (
            <>
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="preset name" className="num h-6 w-36 rounded-[5px] border border-rule bg-raised px-2 text-[11.5px] outline-none focus:border-accent" />
              <Button size="sm" disabled={!name.trim()} onClick={() => void onSavePreset(name.trim(), kind, yaml)}>Save preset</Button>
            </>
          )}
          <Button size="sm" variant="ghost" onClick={onAttach}>Attach another</Button>
        </div>
      </div>
      {(extraction.extractions?.length ?? 0) > 0 && (
        <Table wide head={<><Th>Field</Th><Th>Value</Th><Th>Status</Th><Th>Citation</Th></>}>
          {extraction.extractions!.map((e, i) => (
            <tr key={`${e.field}-${i}`} className="hover:bg-shell">
              <Td>{e.label ?? e.field}</Td>
              <Td mono className="text-[11.5px]">{formatValue(e.value)}</Td>
              <Td><StatusPill status={e.status} /></Td>
              <Td className="max-w-[360px] truncate text-ink-2">{e.citation ?? e.formula ?? "—"}</Td>
            </tr>
          ))}
        </Table>
      )}
      {(extraction.gaps?.length ?? 0) > 0 && (
        <div className="px-4 py-3">
          <div className="mb-1.5 text-[11px] text-ink-3">Gaps filled with defaults</div>
          <ul className="flex flex-col gap-1 text-[12px]">
            {extraction.gaps!.map((g, i) => (
              <li key={`${g.field}-${i}`} className="flex justify-between gap-3">
                <span className="text-ink-2">{g.label ?? g.field}{g.reason ? ` — ${g.reason}` : ""}</span>
                <span className="num shrink-0 text-ink">{formatValue(g.default_value)}{g.impact_label ? ` · ${g.impact_label}` : ""}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {(extraction.unmodeled_notes?.length ?? 0) > 0 && (
        <ul className="border-t border-rule px-4 py-3 text-[12px] text-warn">
          {extraction.unmodeled_notes!.map((n, i) => <li key={i}>{n}</li>)}
        </ul>
      )}
      {yaml && <pre className="num m-0 overflow-auto border-t border-rule bg-shell px-4 py-3 text-[11.5px] leading-relaxed text-ink">{yaml}</pre>}
    </div>
  );
}

/* ---------------- Chip (YAML) ---------------- */

function YamlView({ effectiveYaml, resolvedYaml, draft, onDraft, onApply }: {
  effectiveYaml: string;
  resolvedYaml: string;
  draft: string | null;
  onDraft: (draft: string | null) => void;
  onApply: (y: string) => void;
}) {
  const [mode, setMode] = useState<"editable" | "resolved">("editable");
  const dirty = draft !== null;
  const problem = useMemo(() => (draft !== null ? yamlProblem(draft) : null), [draft]);
  const editable = mode === "editable";

  return (
    <div className="flex h-full min-h-[360px] flex-col narrow:h-[70vh]">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-b border-rule px-4 py-2">
        <Segmented
          ariaLabel="YAML mode"
          value={mode}
          onChange={setMode}
          options={[{ value: "editable", label: "Editable" }, { value: "resolved", label: "Resolved" }]}
        />
        {editable && (
          <div className="flex items-center gap-2">
            {dirty && <span className="text-[11px] text-ink-3" title="Results are for the applied configuration">Unapplied edits</span>}
            {dirty && <Button size="sm" variant="ghost" onClick={() => onDraft(null)}>Revert</Button>}
            <Button size="sm" variant="primary" disabled={!dirty || problem !== null} onClick={() => onApply(draft!)}>Apply</Button>
          </div>
        )}
      </div>
      {editable && problem && (
        <div id="yaml-problem" role="alert" className="border-b border-rule bg-danger-soft px-4 py-1.5 text-[12px] text-danger">{problem}</div>
      )}
      <textarea
        aria-label={editable ? "Editable configuration" : "Resolved configuration"}
        aria-invalid={(editable && problem !== null) || undefined}
        aria-describedby={editable && problem ? "yaml-problem" : undefined}
        value={editable ? draft ?? effectiveYaml : resolvedYaml || "# Resolved configuration appears after evaluation"}
        readOnly={!editable}
        onChange={(e) => onDraft(e.target.value === effectiveYaml ? null : e.target.value)}
        spellCheck={false}
        className={cn("num min-h-0 w-full flex-1 resize-none bg-bg px-4 py-3 text-[12px] leading-relaxed text-ink outline-none", !editable && "text-ink-2")}
      />
    </div>
  );
}
