import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Copy, Flame, Maximize2, Minus, Paperclip, Plus } from "lucide-react";
import type { BindingSegment, EnergyRow, EvaluateResponse, ExtractResponse, MemoryRow, SweepResponse } from "../types";
import { coerce, fmtNum, formatValue } from "../config";
import { copyText, sanitizeSvg } from "../util";
import { Button, Card, Input, InstrumentLoader, LiveScanBar, cn } from "./ui/primitives";
import { HardwareStage3D, type StageLens } from "./HardwareStage3D";
import { InstrumentSweepChart } from "./InstrumentCharts";

export type StageTab = "sweep" | "bottleneck" | "energy" | "thermal" | "floorplan" | "memory" | "provenance" | "extraction" | "yaml";
type Metric = "tokens_per_s" | "energy_mj_per_token" | "power_w";

const TONES = ["#C2532A", "#DC7D48", "#E9B38A", "#C9B9A6", "#E2D8CC"];

const TABS: Array<{ id: StageTab; label: string }> = [
  { id: "sweep", label: "Sweep" },
  { id: "bottleneck", label: "Bottleneck" },
  { id: "energy", label: "Energy" },
  { id: "thermal", label: "Thermal" },
  { id: "floorplan", label: "Floorplan" },
  { id: "memory", label: "Memory" },
  { id: "provenance", label: "Sources" },
  { id: "extraction", label: "Spec" },
];

const METRICS: Array<{ id: Metric; label: string; title: string; unit: string }> = [
  { id: "tokens_per_s", label: "tok/s", title: "Throughput", unit: "tok/s" },
  { id: "energy_mj_per_token", label: "mJ/tok", title: "Energy per token", unit: "mJ/tok" },
  { id: "power_w", label: "W", title: "Package power", unit: "W" },
];

interface Props {
  tab: StageTab;
  setTab: (t: StageTab) => void;
  result: EvaluateResponse | null;
  evaluating?: boolean;
  hardwareLabel?: string;
  sweep: SweepResponse | null;
  sweepLoading: boolean;
  sweepError: string | null;
  selectedSegment: string | null;
  onSelectSegment: (id: string | null) => void;
  effectiveYaml: string;
  onApplyYaml: (y: string) => void;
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

export function PrimaryStage(p: Props) {
  const [metric, setMetric] = useState<Metric>("tokens_per_s");
  const [hoverRole, setHoverRole] = useState<string | null>(null);
  const visibleTabs = TABS.filter((t) => t.id !== "extraction" || p.extraction !== null || p.tab === "extraction");

  return (
    <Card className="relative flex flex-col overflow-hidden p-6">
      <LiveScanBar active={Boolean(p.evaluating || p.sweepLoading)} className="absolute top-0 right-0 left-0" />
      {/* Hardware-instrument segmented tab bar */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b-[1.5px] border-dashed border-border-strong pb-4">
        <nav className="inline-flex flex-wrap items-center gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]" aria-label="Views">
          {visibleTabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => p.setTab(t.id)}
              className={cn(
                "rounded-lg border px-2.5 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-wide transition",
                p.tab === t.id
                  ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                  : "border-transparent text-ink-muted hover:bg-surface/60 hover:text-ink",
              )}
            >
              {t.label}
            </button>
          ))}
        </nav>

        {p.tab === "sweep" && (
          <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
            {METRICS.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMetric(m.id)}
                className={cn(
                  "rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                  metric === m.id ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]" : "border-transparent text-ink-muted hover:text-ink",
                )}
              >
                {m.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Shared 3D Pixel-Wire Hardware Stage across hardware inspection lenses */}
      {(p.tab === "bottleneck" || p.tab === "energy" || p.tab === "thermal" || p.tab === "floorplan" || p.tab === "memory") && (
        <div className="mb-5">
          {p.evaluating && !p.result ? (
            <div className="grid h-[340px] place-items-center rounded-2xl border-[1.5px] border-ink bg-[#FCFBF9] bg-dot-grid shadow-[3px_3px_0_#E4DACB]">
              <InstrumentLoader
                title={`Evaluating ${p.hardwareLabel || "design"}`}
                subtitle="Running physical roofline & memory hierarchy model"
              />
            </div>
          ) : (
            <div className="animate-widget">
              <HardwareStage3D lens={p.tab as StageLens} result={p.result} selectedRole={hoverRole} onHoverRole={setHoverRole} />
            </div>
          )}
        </div>
      )}

      {/* Active View */}
      <div key={`${p.tab}-${p.result?.cache_key ?? "pending"}`} className="animate-widget min-h-[320px]">
        {p.tab === "sweep" && (
          p.sweepLoading ? (
            <div className="grid h-[300px] place-items-center rounded-xl border-[1.5px] border-ink bg-[#FCFBF9] bg-dot-grid">
              <InstrumentLoader title="Evaluating sweep points" subtitle="Solving physical operating curve" />
            </div>
          ) : p.sweepError ? (
            <div className="rounded-xl border-[1.5px] border-ink bg-bad-soft px-4 py-3 font-mono text-xs text-bad shadow-[3px_3px_0_#E4DACB]" role="alert">
              {p.sweepError}
            </div>
          ) : p.sweep?.points?.length ? (
            <SweepView sweep={p.sweep} metric={metric} />
          ) : (
            <BottleneckView chain={p.result?.binding_chain ?? []} evaluating={Boolean(p.evaluating && !p.result)} hardwareLabel={p.hardwareLabel} selected={p.selectedSegment} onSelect={p.onSelectSegment} />
          )
        )}

        {p.tab === "bottleneck" && (
          <BottleneckView chain={p.result?.binding_chain ?? []} evaluating={Boolean(p.evaluating && !p.result)} hardwareLabel={p.hardwareLabel} selected={p.selectedSegment} onSelect={p.onSelectSegment} />
        )}

        {p.tab === "energy" && <EnergyView rows={p.result?.energy_breakdown ?? []} evaluating={Boolean(p.evaluating && !p.result)} />}
        {p.tab === "thermal" && (
          <ThermalView
            result={p.result}
            evaluating={Boolean(p.evaluating && !p.result)}
            hotspotAvailable={!!p.hotspotAvailable}
            verifying={!!p.verifying}
            verifyNote={p.verifyNote ?? null}
            onVerify={p.onVerify}
            toast={p.toast}
          />
        )}
        {p.tab === "floorplan" && <FloorplanView result={p.result} evaluating={Boolean(p.evaluating && !p.result)} />}
        {p.tab === "memory" && <MemoryView rows={p.result?.memory_table ?? []} evaluating={Boolean(p.evaluating && !p.result)} />}
        {p.tab === "provenance" && <ProvenanceView rows={p.result?.provenance ?? []} evaluating={Boolean(p.evaluating && !p.result)} onAssert={p.onAssert} />}
        {p.tab === "extraction" && (
          <ExtractionView
            data={p.extraction}
            onAttach={p.onAttach}
            onSavePreset={p.onSavePreset}
            onTryHardware={p.onTryHardware}
            hosted={p.hosted}
          />
        )}
        {p.tab === "yaml" && (
          <YamlView
            effectiveYaml={p.effectiveYaml}
            resolvedYaml={p.result?.resolved_yaml ?? ""}
            onApplyYaml={p.onApplyYaml}
            toast={p.toast}
          />
        )}
      </div>
    </Card>
  );
}

function SweepView({ sweep, metric }: { sweep: SweepResponse; metric: Metric }) {
  const mMeta = METRICS.find((m) => m.id === metric)!;
  return <InstrumentSweepChart sweep={sweep} metric={metric} unit={mMeta.unit} />;
}

function BottleneckView({
  chain, evaluating, hardwareLabel, selected, onSelect,
}: {
  chain: BindingSegment[];
  evaluating?: boolean;
  hardwareLabel?: string;
  selected: string | null;
  onSelect: (id: string | null) => void;
}) {
  if (evaluating) {
    return (
      <div className="grid h-[180px] place-items-center">
        <InstrumentLoader title={`Evaluating ${hardwareLabel || "design"}`} subtitle="Computing component bottleneck breakdown" />
      </div>
    );
  }
  if (!chain.length) return <div className="grid h-[180px] place-items-center font-mono text-xs text-ink-subtle">No breakdown reported for this configuration.</div>;

  const sorted = [...chain].sort((a, b) => b.share_pct - a.share_pct);
  const major: BindingSegment[] = [];
  let tailShare = 0;
  let tailMs = 0;
  for (const s of sorted) {
    if (major.length < 5 && s.share_pct >= 1.0) major.push(s);
    else { tailShare += s.share_pct; tailMs += s.time_ms ?? 0; }
  }
  if (tailShare > 0.1) major.push({ id: "__other", label: "Other", detail: "Remaining sub-1% operations", share_pct: Number(tailShare.toFixed(1)), time_ms: tailMs });

  const top = major[0];
  const totalMs = chain.reduce((acc, c) => acc + (c.time_ms ?? 0), 0);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 font-mono text-xs">
        <div className="text-ink-muted">
          BOUND BY <strong className="font-bold text-rust">{top.label}</strong> ({fmtNum(top.share_pct, 1)}%)
        </div>
        {totalMs > 0 && <span className="text-ink-subtle">{fmtNum(totalMs, 1)} ms step</span>}
      </div>

      <div className="flex flex-col gap-2">
        {major.map((seg, i) => {
          const active = selected === seg.id;
          const hot = i === 0;
          return (
            <button
              key={seg.id}
              type="button"
              onClick={() => onSelect(active ? null : seg.id)}
              className={cn(
                "flex flex-col gap-1.5 rounded-lg border px-2.5 py-2 text-left transition",
                active
                  ? "border-rust bg-rust-soft"
                  : "border-transparent hover:border-rust hover:bg-rust-soft/50",
              )}
            >
              <div className="flex items-baseline justify-between gap-2 font-mono text-xs">
                <div className="min-w-0">
                  <span className="font-semibold text-ink">{seg.label}</span>
                  {seg.detail && <div className="truncate text-[10px] font-normal text-ink-subtle">{seg.detail}</div>}
                </div>
                <span className="shrink-0 font-mono font-semibold text-ink tabular-nums">
                  {fmtNum(seg.share_pct, 1)}%
                  {seg.time_ms ? <span className="ml-1.5 text-ink-subtle">· {fmtNum(seg.time_ms, 1)} ms</span> : null}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
                <div
                  className="h-full transition-all"
                  style={{
                    width: `${Math.max(seg.share_pct, 1.5)}%`,
                    background: hot
                      ? "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)"
                      : "repeating-linear-gradient(45deg, #C9B9A6, #C9B9A6 3px, #DDD2C4 3px, #DDD2C4 5px)",
                  }}
                />
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function EnergyView({ rows, evaluating }: { rows: EnergyRow[]; evaluating?: boolean }) {
  if (evaluating) return <InstrumentLoader title="Evaluating energy breakdown" className="h-[180px]" />;
  if (!rows.length) return <div className="grid h-[180px] place-items-center font-mono text-xs text-ink-subtle">No energy breakdown reported.</div>;
  const maxVal = Math.max(...rows.map((r) => r.mj_per_token), 1e-6);
  const total = rows.reduce((acc, r) => acc + r.mj_per_token, 0);
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-baseline justify-between font-mono text-xs">
        <span className="font-bold uppercase tracking-wider text-ink-muted">Energy Breakdown</span>
        <span className="font-semibold text-ink">{fmtNum(total, 1)} mJ/tok total</span>
      </div>
      <div className="flex flex-col gap-2">
        {rows.slice(0, 8).map((r, i) => {
          const pct = Math.max(2, (r.mj_per_token / maxVal) * 100);
          const hot = i === 0;
          return (
            <div key={r.label} className="flex flex-col gap-1.5 rounded-lg border border-transparent px-2 py-1.5 transition hover:border-rust hover:bg-rust-soft/50">
              <div className="flex items-baseline justify-between gap-2 font-mono text-xs">
                <span className="font-semibold text-ink">{r.label}</span>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {fmtNum(r.mj_per_token, 1)} mJ/tok
                  {r.share_pct != null ? <span className="ml-1.5 text-ink-subtle">({fmtNum(r.share_pct, 0)}%)</span> : null}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
                <div
                  className="h-full transition-all"
                  style={{
                    width: `${pct}%`,
                    background: hot
                      ? "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)"
                      : "repeating-linear-gradient(45deg, #C9B9A6, #C9B9A6 3px, #DDD2C4 3px, #DDD2C4 5px)",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}


function ThermalView({
  result, evaluating, hotspotAvailable, verifying, verifyNote, onVerify, toast,
}: {
  result: EvaluateResponse | null;
  evaluating?: boolean;
  hotspotAvailable: boolean;
  verifying: boolean;
  verifyNote: string | null;
  onVerify?: () => void;
  toast: (m: string) => void;
}) {
  const h = result?.headline;
  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const th = (raw.thermal ?? {}) as Record<string, unknown>;
  const wPerMm2 = Number(th.w_per_mm2 ?? raw.power_density_w_mm2 ?? 0);
  const maxWPerMm2 = Number(th.max_w_per_mm2 ?? 0.5);
  const onDieW = raw.power_on_die_w != null ? Number(raw.power_on_die_w) : null;
  const totalW = h?.power_w ?? null;
  const area = h?.die_area_mm2 ?? (th.area_mm2 != null ? Number(th.area_mm2) : null);
  const peakC = h?.peak_temp_c ?? (th.peak_temp_c != null ? Number(th.peak_temp_c) : null);
  const pct = maxWPerMm2 > 0 ? Math.min((wPerMm2 / maxWPerMm2) * 100, 100) : 0;
  const over = maxWPerMm2 > 0 && wPerMm2 > maxWPerMm2;
  const dockerCmd = "docker build --target full -t vlsr:full . && docker run --rm -p 8000:8000 vlsr:full ui";

  if (evaluating) return <InstrumentLoader title="Evaluating thermal profile" className="h-[220px]" />;
  if (!result) return <div className="grid h-[260px] place-items-center font-mono text-xs text-ink-subtle">No thermal data for this configuration.</div>;

  return (
    <div className="flex flex-col gap-5 font-mono">
      {/* Power Density Bar */}
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-[11px] font-bold uppercase tracking-wider text-ink">On-Die Power Density</span>
          <span className={cn("text-xs font-semibold tabular-nums", over ? "text-bad" : "text-rust")}>
            {fmtNum(wPerMm2, 3)} W/mm² / {fmtNum(maxWPerMm2, 2)} W/mm² limit ({fmtNum(pct, 1)}%)
          </span>
        </div>
        <div className="h-3 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
          <div
            className="h-full transition-all"
            style={{
              width: `${Math.max(pct, 2)}%`,
              background: over
                ? "repeating-linear-gradient(45deg, #B8382B, #B8382B 3px, #D25346 3px, #D25346 5px)"
                : "repeating-linear-gradient(45deg, #C2532A, #C2532A 3px, #D66B42 3px, #D66B42 5px)",
            }}
          />
        </div>
      </div>

      {/* Key Thermal Metrics */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Peak Junction</span>
          <span className="text-base font-bold text-ink tabular-nums">
            {peakC != null ? `${fmtNum(peakC, 1)} °C` : "Screen OK"}
          </span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">On-Die Power</span>
          <span className="text-base font-bold text-ink tabular-nums">
            {onDieW != null ? `${fmtNum(onDieW, 1)} W` : "—"}
          </span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Package Power</span>
          <span className="text-base font-bold text-ink tabular-nums">
            {totalW != null ? `${fmtNum(totalW, 1)} W` : "—"}
          </span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Die Area</span>
          <span className="text-base font-bold text-ink tabular-nums">
            {area != null ? `${fmtNum(area, 0)} mm²` : "—"}
          </span>
        </div>
      </div>

      {/* Solved Per-Layer & Hottest Blocks */}
      {Array.isArray(th.layer_temperatures_c) && (th.layer_temperatures_c as Array<{ name: string; peak_c: number; mean_c?: number }>).length > 0 && (
        <div className="divide-y divide-dashed divide-border-strong">
          {(th.layer_temperatures_c as Array<{ name: string; peak_c: number; mean_c?: number }>).slice(0, 6).map((ly) => (
            <div key={ly.name} className="flex items-center justify-between py-2 text-xs">
              <span className="font-semibold text-ink">{ly.name}</span>
              <span className="text-ink-muted tabular-nums">
                peak <strong className="text-rust">{fmtNum(ly.peak_c, 1)} °C</strong>
                {ly.mean_c != null ? ` · mean ${fmtNum(ly.mean_c, 1)} °C` : ""}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* HotSpot 7.0 Junction Solver Action */}
      <div className="flex flex-col gap-3 rounded-xl border-[1.5px] border-ink bg-canvas p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[11px] font-bold uppercase tracking-wider text-ink">
              {peakC != null ? "HotSpot 7.0 junction solve complete" : "HotSpot 7.0 junction solver"}
            </div>
            <div className="mt-1 text-[11px] text-ink-muted">
              {verifyNote
                ? verifyNote
                : hotspotAvailable
                  ? "Solves 3D steady-state die and HBM stack temperatures with temperature-dependent leakage."
                  : "HotSpot is not installed in this Python environment. Fast power-density screening is active."}
            </div>
          </div>
          {hotspotAvailable && onVerify && (
            <Button size="sm" variant="primary" disabled={verifying} onClick={onVerify}>
              <Flame className="h-3.5 w-3.5" /> {verifying ? "Solving…" : peakC != null ? "Re-run HotSpot" : "Run HotSpot"}
            </Button>
          )}
        </div>

        {!hotspotAvailable && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-border-strong bg-surface px-3 py-2 text-[10.5px] text-ink-muted">
            <span className="truncate">{dockerCmd}</span>
            <button type="button" onClick={() => void copyText(dockerCmd).then(() => toast("Copied"))} className="shrink-0 font-bold uppercase text-rust hover:underline">
              Copy
            </button>
          </div>
        )}
      </div>
    </div>
  );
}


function FloorplanView({ result, evaluating }: { result: EvaluateResponse | null; evaluating?: boolean }) {
  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const hasRealFloorplan = Boolean(raw.has_floorplan && result?.floorplan_svg);
  const snap = (raw.snapshot ?? {}) as {
    freq_ghz?: number | null;
    area_breakdown?: {
      compute_mm2?: number | null;
      sram_mm2?: number | null;
      memory_io_mm2?: number | null;
      other_mm2?: number | null;
      total_die_mm2?: number | null;
      array_count?: number | null;
      vpu_count?: number | null;
    } | null;
  };
  const dist = snap.area_breakdown;
  const totalDie = dist?.total_die_mm2 ?? result?.headline?.die_area_mm2 ?? null;
  const sideMm = totalDie ? Math.sqrt(totalDie) : null;

  const clean = useMemo(() => sanitizeSvg(hasRealFloorplan ? (result?.floorplan_svg ?? "") : ""), [hasRealFloorplan, result?.floorplan_svg]);
  const box = useRef<HTMLDivElement | null>(null);
  const inner = useRef<HTMLDivElement | null>(null);
  const [t, setT] = useState({ x: 24, y: 20, k: 0.75 });
  const drag = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null);

  const fit = () => {
    const b = box.current;
    const s = inner.current?.querySelector("svg");
    if (!b || !s) return;
    const k = Math.min((b.clientWidth - 40) / (s.viewBox?.baseVal?.width || 600), (b.clientHeight - 40) / (s.viewBox?.baseVal?.height || 400), 1.4);
    setT({ x: (b.clientWidth - (s.viewBox?.baseVal?.width || 600) * k) / 2, y: (b.clientHeight - (s.viewBox?.baseVal?.height || 400) * k) / 2, k });
  };

  useEffect(() => { if (clean) window.setTimeout(fit, 30); }, [clean]);
  if (evaluating) return <InstrumentLoader title="Evaluating die area & elements" className="h-[220px]" />;
  if (!result) return <div className="grid h-[220px] place-items-center font-mono text-xs text-ink-subtle">No floorplan data for this design.</div>;

  const zoom = (f: number) => setT((cur) => ({ ...cur, k: Math.max(0.2, Math.min(4, cur.k * f)) }));

  const elements = [
    { label: "Compute (Matrix & Vector)", mm2: dist?.compute_mm2 ?? null, color: "#C2532A", sub: dist?.array_count ? `${dist.array_count}× MXU${dist.vpu_count ? ` · ${dist.vpu_count}× VPU` : ""}` : undefined },
    { label: "On-Die SRAM & Local Buffers", mm2: dist?.sram_mm2 ?? null, color: "#1F1A17", sub: "Scratchpad & shared SRAM banks" },
    { label: "Routing, Controllers & Margin", mm2: dist?.other_mm2 ?? null, color: "#C9B9A6", sub: "NoC, clock tree, and PHY overhead" },
  ].filter((e) => e.mm2 != null && e.mm2 > 0);

  return (
    <div className="flex flex-col gap-5 font-mono">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Logic Die Area</span>
          <span className="text-base font-bold text-ink tabular-nums">{totalDie ? `${fmtNum(totalDie, 0)} mm²` : "—"}</span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Die Footprint</span>
          <span className="text-base font-bold text-ink tabular-nums">{sideMm ? `${sideMm.toFixed(1)} × ${sideMm.toFixed(1)} mm` : "—"}</span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Compute Arrays</span>
          <span className="text-base font-bold text-rust tabular-nums">{dist?.array_count ? `${dist.array_count}× MXU` : "—"}</span>
        </div>
        <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-canvas px-3 py-2.5">
          <span className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-subtle">Clock Frequency</span>
          <span className="text-base font-bold text-ink tabular-nums">
            {snap.freq_ghz ? (snap.freq_ghz < 1 ? `${Math.round(snap.freq_ghz * 1000)} MHz` : `${snap.freq_ghz.toFixed(2)} GHz`) : "—"}
          </span>
        </div>
      </div>

      {elements.length > 0 && totalDie && (
        <div className="flex flex-col gap-2.5">
          <div className="flex items-baseline justify-between text-xs">
            <span className="font-bold uppercase tracking-wider text-ink-muted">Silicon Element Distribution</span>
            <span className="text-ink-subtle">{fmtNum(totalDie, 0)} mm² total</span>
          </div>
          <div className="flex h-3 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
            {elements.map((el) => (
              <div key={el.label} style={{ width: `${Math.max(2, ((el.mm2 ?? 0) / totalDie) * 100)}%`, background: el.color }} />
            ))}
          </div>
          <div className="divide-y divide-dashed divide-border-strong">
            {elements.map((el) => {
              const pct = ((el.mm2 ?? 0) / totalDie) * 100;
              return (
                <div key={el.label} className="flex items-center justify-between gap-3 py-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 shrink-0 rounded-sm border border-ink" style={{ background: el.color }} />
                    <div>
                      <div className="font-semibold text-ink">{el.label}</div>
                      {el.sub && <div className="text-[10px] text-ink-subtle">{el.sub}</div>}
                    </div>
                  </div>
                  <div className="shrink-0 text-right tabular-nums">
                    <span className="font-bold text-ink">{fmtNum(el.mm2, 1)} mm²</span>
                    <span className="ml-1.5 text-ink-subtle">({fmtNum(pct, 1)}%)</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {clean && (
        <div
          ref={box}
          onDoubleClick={fit}
          onWheel={(e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15); }}
          onMouseDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, tx: t.x, ty: t.y }; }}
          onMouseMove={(e) => { if (drag.current) setT((cur) => ({ ...cur, x: drag.current!.tx + e.clientX - drag.current!.x, y: drag.current!.ty + e.clientY - drag.current!.y })); }}
          onMouseUp={() => { drag.current = null; }}
          onMouseLeave={() => { drag.current = null; }}
          className="bg-dot-grid relative h-[320px] touch-none cursor-grab overflow-hidden rounded-2xl border-[1.5px] border-ink active:cursor-grabbing"
        >
          <div className="absolute top-3 right-3 z-10 flex gap-1" onMouseDown={(e) => e.stopPropagation()}>
            <Button size="icon" onClick={() => zoom(1.25)}><Plus className="h-3.5 w-3.5" /></Button>
            <Button size="icon" onClick={() => zoom(1 / 1.25)}><Minus className="h-3.5 w-3.5" /></Button>
            <Button size="icon" onClick={fit}><Maximize2 className="h-3.5 w-3.5" /></Button>
          </div>
          <div ref={inner} className="inline-block origin-top-left" style={{ transform: `translate(${t.x}px, ${t.y}px) scale(${t.k})` }} dangerouslySetInnerHTML={{ __html: clean }} />
        </div>
      )}
    </div>
  );
}

function MemoryView({ rows, evaluating }: { rows: MemoryRow[]; evaluating?: boolean }) {
  if (evaluating) return <InstrumentLoader title="Evaluating memory hierarchy" className="h-[220px]" />;
  if (!rows.length) return <div className="grid h-[260px] place-items-center font-mono text-xs text-ink-subtle">No memory hierarchy reported.</div>;
  const maxBw = Math.max(...rows.map((r) => Number(r.bandwidth_gb_s ?? 0)), 1);
  const prettyTier = (t: string) => ({
    local: "On-Die Local Buffer",
    sram: "On-Die SRAM",
    hbm: "Package HBM",
    dram: "Direct-Bonded DRAM",
    lpddr: "Board LPDDR",
  }[t.toLowerCase()] ?? t.replace(/_/g, " "));

  const fmtMemCap = (gb?: number | null) => {
    if (gb == null || !Number.isFinite(gb) || gb <= 0) return null;
    if (gb >= 1) return `${fmtNum(gb, 1)} GB`;
    const mb = gb * 1024;
    if (mb >= 1) return `${fmtNum(mb, 0)} MB`;
    return `${fmtNum(mb * 1024, 0)} KB`;
  };

  return (
    <div className="flex flex-col gap-4">
      {rows.map((r, i) => {
        const bw = Number(r.bandwidth_gb_s ?? 0);
        const pct = Math.max((bw / maxBw) * 100, 4);
        const capStr = fmtMemCap(r.capacity_gb);
        return (
          <div key={i} className="flex flex-col gap-2 border-b border-dashed border-border-strong pb-4 last:border-0 last:pb-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2 font-mono">
              <span className="text-xs font-bold uppercase tracking-wide text-ink">{prettyTier(r.tier)}</span>
              <div className="flex items-center gap-4 text-xs tabular-nums text-ink-muted">
                {capStr && <span>{capStr}</span>}
                {r.bandwidth_gb_s != null && <span className="font-semibold text-rust">{fmtNum(r.bandwidth_gb_s, 0)} GB/s</span>}
                {r.energy_pj_per_bit != null && <span>{fmtNum(r.energy_pj_per_bit, 2)} pJ/b</span>}
              </div>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-sm border border-ink bg-canvas-subtle">
              <div className="h-full transition-all" style={{ width: `${pct}%`, background: TONES[i % TONES.length] }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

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
    return { name: "Operand ingress", unit: "B/s" };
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

const PLAIN_DEFAULTS: Record<string, string> = {
  "hardware.logic.fold_pipelining": "Loads weights before each tile starts (no compute overlap)",
  "hardware.logic.weight_load_mode": "Shifts weights row-by-row through the array",
  "hardware.logic.weight_load_rows_per_cycle": "Loads one weight row per clock cycle",
  "hardware.logic.partial_sum_unit": "Accumulates partial sums on the vector unit",
  "hardware.logic.vector_banks_per_array": "One vector bank paired with each matrix array",
  "hardware.logic.split_reduction": "Runs each matrix reduction on a single array",
};

function shortSource(path: string, src?: string | null): string {
  if (PLAIN_DEFAULTS[path]) return PLAIN_DEFAULTS[path];
  if (!src) return "45 nm physical baseline";
  const clean = src
    .replace(/https?:\/\/\S+/g, "")
    .replace(/NanGate45 routed Gemmini baseline/gi, "45 nm systolic array baseline")
    .replace(/\s+/g, " ")
    .trim();
  const first = clean.split(/(?<=[.!?])\s+/)[0] || clean;
  return first.length > 64 ? `${first.slice(0, 61)}…` : first;
}

function ProvenanceView({ rows, evaluating, onAssert }: { rows: EvaluateResponse["provenance"]; evaluating?: boolean; onAssert: (path: string, v: unknown, src: string) => void }) {
  const [openGroup, setOpenGroup] = useState<string>("Defaults");
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const [editingRow, setEditingRow] = useState<string | null>(null);
  const [showAllProv, setShowAllProv] = useState(false);
  const [query, setQuery] = useState("");
  const [val, setVal] = useState("");
  const [src, setSrc] = useState("");

  const groups = useMemo(() => {
    const map = new Map<string, NonNullable<EvaluateResponse["provenance"]>>();
    for (const r of rows ?? []) {
      // Skip low-level internal fractions/shape indices unless user searches
      if (r.path.includes("internal_energy_fraction") || r.path.includes(".shape.")) continue;
      const g = provGroup(r.path);
      if (!map.has(g)) map.set(g, []);
      map.get(g)!.push(r);
    }
    return ["Defaults", "Matrix Array", "Vector Unit", "Memory & System"]
      .filter((g) => map.has(g))
      .map((g) => ({ name: g, items: map.get(g)! }));
  }, [rows]);

  if (evaluating) return <InstrumentLoader title="Loading source provenance" className="h-[220px]" />;
  if (!groups.length) return <div className="grid h-[260px] place-items-center font-mono text-xs text-ink-subtle">No source records for this configuration.</div>;

  const activeGroup = groups.find((g) => g.name === openGroup) ?? groups[0];
  const filtered = query.trim()
    ? activeGroup.items.filter((r) => `${cleanProvLabel(r.path, r.label).name} ${r.path} ${r.source ?? ""}`.toLowerCase().includes(query.toLowerCase()))
    : activeGroup.items;
  const visibleRows = showAllProv || query.trim() ? filtered : filtered.slice(0, 8);

  return (
    <div className="flex flex-col gap-4 font-mono">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1.5">
          {groups.map((g) => (
            <button
              key={g.name}
              type="button"
              onClick={() => { setOpenGroup(g.name); setExpandedRow(null); setShowAllProv(false); }}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg border-[1.5px] px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase transition",
                activeGroup.name === g.name
                  ? "border-ink bg-rust-soft font-bold text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                  : "border-border-strong bg-canvas-subtle text-ink-muted hover:border-ink hover:text-ink",
              )}
            >
              <span>{g.name}</span>
              <span className="font-mono text-[10px] opacity-70">{g.items.length}</span>
            </button>
          ))}
        </div>

        <Input
          className="h-8 max-w-[180px] font-mono text-[11px]"
          placeholder="Filter…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div className="divide-y divide-dashed divide-border-strong">
        {visibleRows.map((r) => {
          const isOpen = expandedRow === r.path;
          const isEdit = editingRow === r.path;
          const meta = cleanProvLabel(r.path, r.label);
          return (
            <div key={r.path} className="py-2.5">
              <button
                type="button"
                onClick={() => setExpandedRow(isOpen ? null : r.path)}
                className="flex w-full items-center justify-between gap-3 text-left font-mono transition hover:text-rust"
              >
                <span className="flex min-w-0 items-center gap-2">
                  {isOpen ? <ChevronDown className="h-3.5 w-3.5 shrink-0 text-ink-subtle" /> : <ChevronRight className="h-3.5 w-3.5 shrink-0 text-ink-subtle" />}
                  <span className="truncate text-[11px] font-semibold text-ink">{meta.name}</span>
                </span>
                <span className="flex shrink-0 items-center gap-3">
                  <span className="hidden max-w-[240px] truncate text-[10.5px] text-ink-subtle sm:inline">{shortSource(r.path, r.source)}</span>
                  <span className={cn("font-mono text-[11px] font-semibold", r.status === "asserted" ? "rounded-md border border-rust bg-rust-soft px-1.5 py-0.5 text-rust" : "text-ink")}>
                    {formatProvVal(r.value, meta.unit)}
                  </span>
                </span>
              </button>

              {isOpen && (
                <div className="mt-2.5 ml-5 flex flex-col gap-2.5 rounded-lg border border-border-strong bg-canvas p-3 font-mono text-[11px]">
                  <div className="text-[10.5px] text-ink-subtle">
                    {r.status === "asserted" ? "User override" : "Default baseline"} · current: <strong className="text-ink">{formatProvVal(r.value, meta.unit)}</strong>
                  </div>
                  <div className="leading-relaxed text-ink-muted">
                    {PLAIN_DEFAULTS[r.path] ? `${PLAIN_DEFAULTS[r.path]}.` : (r.source || "45 nm physical baseline.")}
                  </div>
                  {r.overridable_as_asserted && (
                    isEdit ? (
                      <div className="flex flex-wrap items-center gap-2">
                        <Input className="h-8 w-24 font-mono text-xs" value={val} onChange={(e) => setVal(e.target.value)} />
                        <Input className="h-8 min-w-[160px] flex-1 font-mono text-xs" placeholder="Source reference" value={src} onChange={(e) => setSrc(e.target.value)} />
                        <Button size="sm" variant="primary" onClick={() => { onAssert(r.path, coerce(val, r.value), src || "user override"); setEditingRow(null); }}>
                          Save
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => setEditingRow(null)}>Cancel</Button>
                      </div>
                    ) : (
                      <div>
                        <button
                          type="button"
                          onClick={() => { setEditingRow(r.path); setVal(formatValue(r.value)); setSrc(""); }}
                          className="font-mono text-[11px] font-semibold text-rust hover:underline"
                        >
                          Override this value
                        </button>
                      </div>
                    )
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {filtered.length > 8 && !query.trim() && (
        <button
          type="button"
          onClick={() => setShowAllProv((v) => !v)}
          className="w-full rounded-lg border border-border-strong bg-canvas py-2 font-mono text-[11px] font-semibold uppercase tracking-wide text-ink-muted transition hover:border-ink hover:text-ink"
        >
          {showAllProv ? "Show fewer" : `Show all ${filtered.length} in ${activeGroup.name}`}
        </button>
      )}
    </div>
  );
}

function ExtractionView({
  data, onAttach, onSavePreset, onTryHardware, hosted,
}: {
  data: ExtractResponse | null;
  onAttach: () => void;
  onSavePreset: (name: string, kind: string, yaml: string) => Promise<void>;
  onTryHardware: (yaml: string, label: string) => void;
  hosted: boolean;
}) {
  const [name, setName] = useState(data?.suggested_name ?? "custom_chip");
  useEffect(() => { if (data?.suggested_name) setName(data.suggested_name); }, [data?.suggested_name]);
  if (!data) {
    return (
      <div className="grid h-[260px] place-items-center">
        <Button variant="primary" onClick={onAttach}><Paperclip className="h-4 w-4" /> Attach Spec or Kernel</Button>
      </div>
    );
  }
  return (
    <div className="flex flex-col gap-4 font-mono">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-bold uppercase tracking-wide text-ink">{data.suggested_name}</span>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="primary" onClick={() => onTryHardware(data.config_yaml ?? "", data.suggested_name ?? "custom_chip")}>Evaluate</Button>
          {!hosted && (
            <>
              <Input className="h-8 w-36 font-mono text-xs" value={name} onChange={(e) => setName(e.target.value)} />
              <Button size="sm" onClick={() => void onSavePreset(name, data.detected_kind ?? "hardware", data.config_yaml ?? "")}>Save</Button>
            </>
          )}
        </div>
      </div>
      {(data.extractions?.length ?? 0) > 0 && (
        <div className="divide-y divide-dashed divide-border-strong">
          {data.extractions!.map((e, i) => (
            <div key={i} className="flex flex-wrap items-baseline justify-between gap-2 py-2.5 text-[11px]">
              <span className="font-semibold text-ink">{e.label || e.field}</span>
              <span className="font-bold text-rust">{String(e.value)}</span>
              <span className="w-full text-[10px] text-ink-subtle">{e.citation || e.formula}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function YamlView({
  effectiveYaml, resolvedYaml, onApplyYaml, toast,
}: {
  effectiveYaml: string;
  resolvedYaml: string;
  onApplyYaml: (y: string) => void;
  toast: (m: string) => void;
}) {
  const [mode, setMode] = useState<"edit" | "resolved">("edit");
  const [draft, setDraft] = useState(effectiveYaml);
  useEffect(() => setDraft(effectiveYaml), [effectiveYaml]);
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
          {(["edit", "resolved"] as const).map((m) => (
            <button key={m} type="button" onClick={() => setMode(m)} className={cn("rounded-lg border px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase", mode === m ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]" : "border-transparent text-ink-muted hover:text-ink")}>
              {m === "edit" ? "Editable" : "Resolved"}
            </button>
          ))}
        </div>
        <div className="flex gap-2">
          <Button size="sm" variant="ghost" onClick={() => void copyText(mode === "edit" ? draft : resolvedYaml).then(() => toast("Copied"))}><Copy className="h-3.5 w-3.5" /> Copy</Button>
          {mode === "edit" && <Button size="sm" variant="primary" onClick={() => onApplyYaml(draft)}>Apply</Button>}
        </div>
      </div>
      {mode === "edit" ? (
        <textarea rows={11} value={draft} onChange={(e) => setDraft(e.target.value)} spellCheck={false} className="w-full rounded-xl border-[1.5px] border-ink bg-canvas p-4 font-mono text-xs leading-relaxed text-ink outline-none focus:border-rust focus:bg-surface" />
      ) : (
        <pre className="max-h-[300px] overflow-auto rounded-xl border-[1.5px] border-ink bg-canvas p-4 font-mono text-xs leading-relaxed text-ink">{resolvedYaml || effectiveYaml}</pre>
      )}
    </div>
  );
}
