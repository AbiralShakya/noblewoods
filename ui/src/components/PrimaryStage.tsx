import { useEffect, useMemo, useRef, useState, type MutableRefObject, type ReactNode } from "react";
import { Check, Copy, Flame, Pencil, X } from "lucide-react";
import type { BindingSegment, EnergyRow, EvaluateResponse, ExtractResponse, MemoryRow, ProvenanceRow, SweepResponse } from "../types";
import { coerce, editText, fmtNum, fmtSmall, formatValue, yamlProblem } from "../config";
import { operandIngressLabel } from "../labels";
import { thermalSolver, thermalStatus } from "../thermal";
import { copyText } from "../util";
import { BusyPane, Button, EmptyNote, ResizeHandle, Segmented, UiPopover, UnderlineTabs, cn, pressable } from "./ui/primitives";
import { cleanReason, isRejected } from "./Banners";
import { EdaSweepPlot, seriesColor } from "./EdaWaveformPlot";
import { HardwareStage3D, INITIAL_STAGE_VIEW, type StageLens, type StageMotion, type StageView } from "./HardwareStage3D";

export type StageTab =
  | "sweep" | "bottleneck" | "energy" | "package" | "floorplan" | "thermal" | "memory" | "provenance" | "extraction" | "yaml";

export const VALID_STAGE_TABS: StageTab[] = ["sweep", "bottleneck", "energy", "package", "floorplan", "thermal", "memory", "provenance", "extraction", "yaml"];

type Metric = "tokens_per_s" | "energy_mj_per_token" | "system_power_w";
type TabId = Exclude<StageTab, "floorplan">;

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "sweep", label: "Sweep" },
  { id: "bottleneck", label: "Bottleneck" },
  { id: "energy", label: "Energy" },
  { id: "package", label: "Package" },
  { id: "thermal", label: "Thermal" },
  { id: "memory", label: "Memory" },
  { id: "provenance", label: "Sources" },
  { id: "extraction", label: "Extraction" },
  { id: "yaml", label: "Chip Config" },
];

const METRICS: Array<{ id: Metric; label: string; unit: string }> = [
  { id: "tokens_per_s", label: "tok/s", unit: "tok/s" },
  { id: "energy_mj_per_token", label: "mJ/tok", unit: "mJ/tok" },
  { id: "system_power_w", label: "System W", unit: "W (system)" },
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
  sweepLoading: boolean;
  sweepError: string | null;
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
}

type Rec = Record<string, unknown>;
const asRec = (v: unknown): Rec => (v && typeof v === "object" && !Array.isArray(v) ? (v as Rec) : {});
const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function PrimaryStage(p: Props) {
  const [metric, setMetric] = useState<Metric>("tokens_per_s");
  const [packageLens, setPackageLens] = useState<StageLens>(p.tab === "floorplan" ? "floorplan" : "bottleneck");
  useEffect(() => {
    if (p.tab === "floorplan") setPackageLens("floorplan");
  }, [p.tab]);
  const active: TabId = p.tab === "floorplan" ? "package" : p.tab;
  const visibleTabs = TABS.filter((t) => t.id !== "extraction" || p.extraction !== null || active === "extraction");
  const busyFirst = Boolean(p.evaluating && !p.result);
  const notEvaluated = Boolean(p.failed || (p.result?.feasible === false && isRejected(p.result.refusal_reason)));
  // Panes without a result say why, rather than report every value as missing from the design.
  const pending = busyFirst ? <Busy title={`Evaluating ${p.hardwareLabel || "design"}`} />
    : notEvaluated ? <EmptyNote>Not evaluated. The message above says why.</EmptyNote>
    : p.result?.feasible === false ? <EmptyNote>No results: this configuration is infeasible.</EmptyNote> : null;
  const showStage = active === "bottleneck" || active === "energy" || active === "package" || active === "thermal" || active === "memory";
  const activeStageLens: StageLens = active === "package" ? packageLens : (active as StageLens);
  // Kept here because tabs without a stage unmount it.
  const [stageView, setStageView] = useState<StageView>(INITIAL_STAGE_VIEW);
  const [stageHeight, setStageHeight] = useState(DEFAULT_STAGE_HEIGHT);
  const stageMotionRef = useRef<StageMotion | null>(null);

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col bg-bg narrow:flex-none">
      <UnderlineTabs<TabId>
        className="narrow:sticky narrow:top-0 narrow:z-20"
        ariaLabel="Analysis"
        value={active}
        onChange={(t) => p.setTab(t)}
        tabs={visibleTabs}
        right={
          active === "sweep" && p.sweep?.points?.length ? undefined : p.result?.elapsed_ms != null ? (
            <span className="num text-[11px] text-ink-3 @max-[700px]:hidden">{fmtNum(p.result.elapsed_ms, 0)} ms solve</span>
          ) : undefined
        }
      />

      <div className="min-h-0 flex-1 overflow-auto narrow:flex-none narrow:overflow-visible">
        {/* Single persistent 3D CAD stage shared across hardware-lens tabs for smooth camera & color transitions */}
        {showStage && (
          <StageViewport
            lens={activeStageLens}
            result={p.result}
            busy={busyFirst}
            failed={notEvaluated}
            hardwareLabel={p.hardwareLabel}
            selectedSegment={p.selectedSegment}
            height={stageHeight}
            onHeight={setStageHeight}
            view={stageView}
            onView={(patch) => setStageView((v) => ({ ...v, ...patch }))}
            motionRef={stageMotionRef}
          />
        )}

        {/* Lens controls sit under the stage, so the stage keeps its place on every tab */}
        {active === "package" && (
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-b border-rule px-4 py-2">
            <span className="truncate text-[12px] text-ink-2">{p.hardwareLabel || "Design"} · package view</span>
            <Segmented<StageLens> ariaLabel="Package lens" value={packageLens} onChange={setPackageLens} options={LENSES} />
          </div>
        )}

        {active === "thermal" && (
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-b border-rule px-4 py-2">
            <span className="text-[12px] text-ink-2">Solver <span className="text-ink">{thermalSolver(p.result)}</span></span>
            {p.hotspotAvailable && p.onVerify ? (
              <Button size="sm" variant="primary" disabled={!!p.verifying} onClick={p.onVerify}>
                <Flame className="h-3 w-3" /> {p.verifying ? (p.verifyNote || "Running HotSpot…") : "Verify with HotSpot"}
              </Button>
            ) : (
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
                      onClick={() => void copyText("bash third_party/hotspot/install.sh").then(() => p.toast("Copied install command"))}
                      className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-accent hover:underline"
                    >
                      <Copy className="h-3 w-3" /> Copy
                    </button>
                  </div>
                </div>
              </UiPopover>
            )}
          </div>
        )}

        {active === "sweep" && (
          <div className="px-4 py-3">
            {p.sweepLoading && !p.sweep ? (
              <div className="grid h-[300px] place-items-center"><BusyPane title="Running sweep" subtitle="Evaluating operating points…" /></div>
            ) : p.sweepError ? (
              <div className="rounded-md bg-danger-soft px-3 py-2 text-[12px] text-danger" role="alert">{cleanReason(p.sweepError)}</div>
            ) : p.sweep?.points?.length ? (
              <div className={cn("transition-opacity", p.sweepLoading && "opacity-40")} aria-busy={p.sweepLoading || undefined}>
                <EdaSweepPlot
                  sweep={p.sweep}
                  metric={metric}
                  unit={METRICS.find((m) => m.id === metric)!.unit}
                  toolbar={
                    <Segmented<Metric> ariaLabel="Sweep metric" mono value={metric} onChange={setMetric} options={METRICS.map((m) => ({ value: m.id, label: m.label }))} />
                  }
                />
                <SweepTable sweep={p.sweep} />
              </div>
            ) : (
              <EmptyNote>Pick the sweep icon next to any parameter in the right rail, or ask “sweep batch 1 to 64”.</EmptyNote>
            )}
          </div>
        )}

        {active === "bottleneck" && (pending ?? (
          <BottleneckView
            chain={p.result?.binding_chain ?? []}
            selected={p.selectedSegment}
            onSelect={p.onSelectSegment}
          />
        ))}

        {active === "energy" && (pending ?? <EnergyView rows={p.result?.energy_breakdown ?? []} />)}

        {active === "package" && (pending ?? <PackageView result={p.result} />)}

        {active === "thermal" && (pending ?? <ThermalView result={p.result} hotspotAvailable={!!p.hotspotAvailable} />)}

        {active === "memory" && (p.result?.memory_table?.length ? <MemoryTable rows={p.result.memory_table} bars /> : pending ?? <MemoryTable rows={[]} bars />)}

        {active === "provenance" && (pending ?? <SourcesView rows={p.result?.provenance ?? []} onAssert={p.onAssert} toast={p.toast} />)}

        {active === "extraction" && (
          <ExtractionView extraction={p.extraction} onAttach={p.onAttach} onSavePreset={p.onSavePreset} onTryHardware={p.onTryHardware} hosted={p.hosted} />
        )}

        {active === "yaml" && <YamlView effectiveYaml={p.effectiveYaml} resolvedYaml={p.result?.resolved_yaml ?? ""} draft={p.yamlDraft} onDraft={p.onYamlDraft} onApply={p.onApplyYaml} />}
      </div>
    </div>
  );
}

const Busy = ({ title }: { title: string }) => <div className="grid h-[220px] place-items-center"><BusyPane title={title} /></div>;

const DEFAULT_STAGE_HEIGHT = 320;

function StageViewport({
  lens, result, busy, failed, hardwareLabel, selectedSegment, height, onHeight, view, onView, motionRef,
}: {
  lens: StageLens;
  result: EvaluateResponse | null;
  busy: boolean;
  failed: boolean;
  hardwareLabel?: string;
  selectedSegment?: string | null;
  height: number;
  onHeight: (next: number | ((h: number) => number)) => void;
  view: StageView;
  onView: (patch: Partial<StageView>) => void;
  motionRef: MutableRefObject<StageMotion | null>;
}) {
  const [hoverRole, setHoverRole] = useState<string | null>(null);
  return (
    <>
      <div style={{ height }} className="shrink-0 overflow-hidden bg-shell narrow:min-h-[260px]">
        {busy ? (
          <div className="grid h-full place-items-center"><BusyPane title={`Evaluating ${hardwareLabel || "design"}`} subtitle="Solving roofline and package layout…" /></div>
        ) : failed || result?.feasible === false ? (
          <div className="grid h-full place-items-center px-6 text-center text-[12px] text-ink-3">{failed ? "No 3D hardware view: this configuration was not evaluated." : "3D hardware view is unavailable while the configuration is infeasible."}</div>
        ) : (
          <HardwareStage3D lens={lens} result={result} view={view} onView={onView} motionRef={motionRef} selectedRole={hoverRole ?? selectedSegment ?? null} onHoverRole={setHoverRole} />
        )}
      </div>
      <ResizeHandle
        direction="vertical"
        ariaLabel="Resize 3D hardware stage"
        onDelta={(dy) => onHeight((h) => Math.max(180, Math.min(640, h + dy)))}
        onReset={() => onHeight(DEFAULT_STAGE_HEIGHT)}
      />
    </>
  );
}

/* ---------------- shared table bits ---------------- */

function Th({ children, right, className }: { children: ReactNode; right?: boolean; className?: string }) {
  return <th className={cn("h-8 px-3 text-[11px] font-medium whitespace-nowrap text-ink-3", right ? "text-right" : "text-left", className)}>{children}</th>;
}

function Td({ children, right, mono, className }: { children: ReactNode; right?: boolean; mono?: boolean; className?: string }) {
  return <td className={cn("h-8 px-3 text-[12px] text-ink", right && "text-right", mono && "num whitespace-nowrap tabular-nums", className)}>{children}</td>;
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

/* ---------------- Sweep table ---------------- */

function SweepTable({ sweep }: { sweep: SweepResponse }) {
  return (
    <div className="mt-4">
      <Table wide head={<><Th>{sweep.param_label || sweep.param}</Th><Th right>Throughput (tok/s)</Th><Th right>Energy (mJ/tok)</Th><Th right>System power (W)</Th><Th>Bound by</Th></>}>
        {sweep.points.map((pt, i) => (
          <tr key={i} className="hover:bg-shell">
            <Td mono>{String(pt.value)}</Td>
            {pt.feasible === false ? (
              <td colSpan={4} className="h-8 px-3 text-[12px] text-danger">Infeasible{pt.refusal_reason ?? pt.error ? `: ${cleanReason((pt.refusal_reason ?? pt.error)!)}` : " at this point"}</td>
            ) : (
              <>
                <Td right mono>{fmtNum(pt.tokens_per_s, 1)}</Td>
                <Td right mono>{fmtNum(pt.energy_mj_per_token, 2)}</Td>
                <Td right mono>{fmtNum(pt.system_power_w, 1)}</Td>
                <Td className="text-ink-2">{pt.binding_label ?? "—"}</Td>
              </>
            )}
          </tr>
        ))}
      </Table>
    </div>
  );
}

/* ---------------- Bottleneck ---------------- */

function BottleneckView({
  chain, selected, onSelect,
}: {
  chain: BindingSegment[];
  selected: string | null;
  onSelect: (id: string | null) => void;
}) {
  const sorted = useMemo(() => [...chain].sort((a, b) => b.share_pct - a.share_pct), [chain]);
  const total = useMemo(() => sorted.reduce((s, x) => s + (x.time_ms ?? 0), 0), [sorted]);
  const max = Math.max(...sorted.map((s) => s.share_pct), 1);

  return (
    <div className="flex flex-col">
      {!sorted.length ? <EmptyNote>No step-time breakdown for this configuration.</EmptyNote> : (
        <>
          <div className="border-b border-rule px-4 py-3">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-ink-3">
              <span>Step composition</span>
              <span className="num">{total > 0 ? `${fmtNum(total, 3)} ms total` : ""}</span>
            </div>
            <div className="flex h-3 w-full overflow-hidden rounded-sm bg-hover">
              {sorted.map((seg, i) => (
                <button
                  key={seg.id}
                  type="button"
                  onClick={() => onSelect(selected === seg.id ? null : seg.id)}
                  title={`${seg.label}: ${fmtNum(seg.share_pct, 1)}%`}
                  aria-label={`${seg.label}: ${fmtNum(seg.share_pct, 1)}% of step`}
                  className="h-full border-r border-bg last:border-r-0"
                  style={{ width: `${Math.max(seg.share_pct, 0.3)}%`, background: seriesColor(i), opacity: selected && selected !== seg.id ? 0.3 : 1 }}
                />
              ))}
            </div>
          </div>
          <Table wide head={<><Th className="w-[30%]">Component</Th><Th className="w-[24%]">Share of step</Th><Th right>Time (ms)</Th><Th right>Share</Th><Th>Detail</Th></>}>
            {sorted.map((seg, i) => {
              const isSel = selected === seg.id;
              return (
                <tr
                  key={seg.id}
                  onClick={() => onSelect(isSel ? null : seg.id)}
                  {...pressable(() => onSelect(isSel ? null : seg.id))}
                  aria-selected={isSel}
                  className={cn("cursor-pointer", isSel ? "bg-accent-soft" : "hover:bg-shell")}
                  title={seg.related_knobs?.length ? `Highlights: ${seg.related_knobs.join(", ")}` : undefined}
                >
                  <Td>
                    <span className="inline-flex items-center gap-2">
                      <span className="h-2 w-2 shrink-0 rounded-sm" style={{ background: seriesColor(i) }} />
                      <span className={cn(isSel && "font-medium")}>{seg.label}</span>
                    </span>
                  </Td>
                  <Td><ShareBar pct={(seg.share_pct / max) * 100} color={seriesColor(i)} faded={!!selected && !isSel} /></Td>
                  <Td right mono>{fmtSmall(seg.time_ms, 3)}</Td>
                  <Td right mono>{fmtShare(seg.share_pct, seg.time_ms)}</Td>
                  <Td className="w-[30%] max-w-0 truncate text-ink-2"><span title={seg.detail}>{seg.detail ?? seg.category ?? "—"}</span></Td>
                </tr>
              );
            })}
          </Table>
        </>
      )}
    </div>
  );
}

/** The server rounds shares to 0.01%, so a real but tiny part arrives as 0. */
function fmtShare(pct: number, amount?: number | null): string {
  return `${pct === 0 && (amount ?? 0) > 0 ? "<0.01" : fmtSmall(pct, 1, 0.01)}%`;
}

/* ---------------- Energy ---------------- */

function EnergyView({ rows }: { rows: EnergyRow[] }) {
  const total = rows.reduce((s, r) => s + (r.mj_per_token ?? 0), 0);
  const shares = rows.map((r) => r.share_pct ?? (total > 0 ? (r.mj_per_token / total) * 100 : 0));
  const max = Math.max(...shares, 1);
  const showBytes = rows.some((r) => r.bytes_per_token);
  return (
    <div className="flex flex-col">
      {!rows.length ? <EmptyNote>No energy breakdown reported.</EmptyNote> : (
        <>
          <div className="border-b border-rule px-4 py-3">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-ink-3">
              <span>Energy per token</span>
              <span className="num">{fmtNum(total, 2)} mJ/tok</span>
            </div>
            <div className="flex h-3 w-full overflow-hidden rounded-sm bg-hover">
              {rows.map((r, i) => (
                <div key={r.label} className="h-full border-r border-bg last:border-r-0" title={`${r.label}: ${fmtNum(shares[i], 1)}%`} style={{ width: `${Math.max(shares[i], 0.3)}%`, background: seriesColor(i) }} />
              ))}
            </div>
          </div>
          <Table head={<><Th className="w-[34%]">Subsystem</Th><Th className="w-[30%]">Share</Th>{showBytes && <Th right>MB/tok</Th>}<Th right>mJ/tok</Th><Th right>Share</Th></>}>
            {rows.map((r, i) => (
              <tr key={r.label} className="hover:bg-shell">
                <Td>
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 shrink-0 rounded-sm" style={{ background: seriesColor(i) }} />
                    {r.label}
                  </span>
                </Td>
                <Td><ShareBar pct={(shares[i] / max) * 100} color={seriesColor(i)} /></Td>
                {showBytes && <Td right mono>{r.bytes_per_token ? fmtSmall(r.bytes_per_token / 1e6, 3) : "—"}</Td>}
                <Td right mono>{fmtSmall(r.mj_per_token, 3)}</Td>
                <Td right mono>{fmtShare(shares[i], r.mj_per_token)}</Td>
              </tr>
            ))}
          </Table>
        </>
      )}
    </div>
  );
}

/* ---------------- Package ---------------- */

const LENSES: Array<{ value: StageLens; label: string }> = [
  { value: "bottleneck", label: "Bottleneck" },
  { value: "energy", label: "Energy" },
  { value: "thermal", label: "Thermal" },
  { value: "floorplan", label: "Floorplan" },
  { value: "memory", label: "Memory" },
];

function PackageView({ result }: { result: EvaluateResponse | null }) {
  const snap = asRec(asRec(result?.raw_summary).snapshot);
  const ab = asRec(snap.area_breakdown);
  const total = asNum(ab.total_die_mm2) ?? result?.headline?.die_area_mm2 ?? null;
  const areaRows: Array<[string, number | null]> = [
    ["Compute (matrix + vector)", asNum(ab.compute_mm2)],
    ["On-die SRAM", asNum(ab.sram_mm2)],
    ["Other / uncore", asNum(ab.other_mm2)],
  ];
  const offDieMemory = asNum(ab.off_die_memory_mm2);
  const anyArea = areaRows.some(([, v]) => v != null);

  return (
    <div className="@container flex flex-col">
      <div className="grid grid-cols-1 gap-0 @[860px]:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] @[860px]:divide-x @[860px]:divide-rule">
        <div className="overflow-x-auto border-b border-rule @[860px]:border-b-0">
          <div className="px-4 pt-3 pb-1 text-[11px] text-ink-3">Die area</div>
          {anyArea ? (
            <Table head={<><Th>Region</Th><Th right>mm²</Th><Th right>Share</Th></>}>
              {areaRows.map(([lbl, mm2]) => (
                <tr key={lbl} className="hover:bg-shell">
                  <Td>{lbl}</Td>
                  <Td right mono>{mm2 != null ? fmtNum(mm2, 1) : "—"}</Td>
                  <Td right mono>{mm2 != null && total ? `${fmtNum((mm2 / total) * 100, 1)}%` : "—"}</Td>
                </tr>
              ))}
              <tr>
                <Td className="font-medium">Total die</Td>
                <Td right mono className="font-medium">{total != null ? fmtNum(total, 0) : "—"}</Td>
                <Td right>{""}</Td>
              </tr>
              {offDieMemory != null && offDieMemory > 0 && (
                <tr>
                  <Td className="text-ink-2">Memory off the compute die</Td>
                  <Td right mono>{fmtNum(offDieMemory, 1)}</Td>
                  <Td right>{""}</Td>
                </tr>
              )}
            </Table>
          ) : (
            <div className="px-4 pb-4 text-[12px] text-ink-3">
              {total != null ? <>Total die <span className="num text-ink">{fmtNum(total, 0)} mm²</span> · region breakdown not reported.</> : "Die area not reported in preset."}
            </div>
          )}
        </div>
        <div className="overflow-x-auto">
          <div className="px-4 pt-3 pb-1 text-[11px] text-ink-3">Memory levels</div>
          <MemoryTable rows={result?.memory_table ?? []} />
        </div>
      </div>
    </div>
  );
}

/* ---------------- Memory ---------------- */

function MemoryTable({ rows, bars }: { rows: MemoryRow[]; bars?: boolean }) {
  if (!rows.length) return <EmptyNote className="py-5">No memory hierarchy reported.</EmptyNote>;
  const maxBw = Math.max(...rows.map((r) => r.bandwidth_gb_s ?? 0), 1);
  return (
    <Table
      head={<><Th>Level</Th><Th>Technology</Th><Th right>Capacity</Th><Th right>Bandwidth</Th>{bars && <Th className="w-[22%]">{""}</Th>}<Th right>pJ/bit</Th></>}
    >
      {rows.map((r, i) => (
        <tr key={`${r.tier}-${i}`} className="hover:bg-shell">
          <Td className="font-medium">{r.tier}</Td>
          <Td className="text-ink-2">{r.technology != null ? String(r.technology).replace(/_/g, " ") : "—"}</Td>
          <Td right mono>{fmtCap(r.capacity_gb)}</Td>
          <Td right mono>{fmtBw(r.bandwidth_gb_s)}</Td>
          {bars && <Td>{r.bandwidth_gb_s != null ? <ShareBar pct={(Math.log10(1 + r.bandwidth_gb_s) / Math.log10(1 + maxBw)) * 100} color={seriesColor(0)} /> : null}</Td>}
          <Td right mono>{r.energy_pj_per_bit != null ? fmtNum(r.energy_pj_per_bit, 2) : "—"}</Td>
        </tr>
      ))}
    </Table>
  );
}

export function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps)) return "—";
  if (gbps >= 1000) return `${fmtNum(gbps / 1000, 2)} TB/s`;
  return `${fmtNum(gbps, gbps >= 10 ? 0 : 2)} GB/s`;
}

export function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb)) return "—";
  if (gb >= 1024) return `${fmtNum(gb / 1024, 2)} TB`;
  if (gb >= 1) return `${fmtNum(gb, gb >= 100 ? 0 : 1)} GB`;
  const mb = gb * 1024;
  if (mb >= 1) return `${fmtNum(mb, mb >= 100 ? 0 : 1)} MB`;
  return `${fmtNum(mb * 1024, 0)} KB`;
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
  const rows: Array<[string, ReactNode]> = [
    ["Package power", <span className="num">{packageW != null ? `${fmtNum(packageW, 1)} W` : "—"}</span>],
    ...(boardW != null ? [["Board power limit", <span className="num">{fmtNum(boardW, 0)} W per chip</span>] as [string, ReactNode]] : []),
    ["On-die power", onDieW != null ? <span className="num">{fmtNum(onDieW, 1)} W</span> : unscreened ? notScreened : <span className="num">—</span>],
    ["Die area", <span className="num">{dieArea != null ? `${fmtNum(dieArea, 0)} mm²` : "—"}</span>],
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
          <tr key={k} className="hover:bg-shell"><Td className="text-ink-2">{k}</Td><Td>{v}</Td></tr>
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
                "inline-flex items-center gap-1.5 rounded-[5px] border px-2 py-0.5 text-[11.5px] transition-colors",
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
                    <button type="button" onClick={() => commit(r)} className="text-ok" aria-label="Save"><Check className="h-3.5 w-3.5" /></button>
                    <button type="button" onClick={() => setEditing(null)} className="text-ink-3" aria-label="Cancel"><X className="h-3.5 w-3.5" /></button>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5">
                    {formatProvVal(r.value, meta.unit) || "—"}
                    {r.overridable_as_asserted !== false && (
                      <button
                        type="button"
                        onClick={() => { setEditing(key); setDraft(editText(r.value)); setSrcRef(""); }}
                        className="text-ink-3 opacity-0 group-hover:opacity-100 hover:text-accent focus-visible:opacity-100 touch:opacity-100"
                        title="Override with an asserted value"
                        aria-label={`Override ${meta.name} with an asserted value`}
                      >
                        <Pencil className="h-3 w-3" />
                      </button>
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
