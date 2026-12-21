import { useMemo, useState } from "react";
import type { BindingSegment, EnergyRow, EvaluateResponse, ExtractResponse, MemoryRow, ProvenanceRow, SweepResponse } from "../types";
import { fmtNum } from "../config";
import { Button, EdaBusyPane, cn } from "./ui/primitives";
import { CadViewport, type CadLens } from "./CadViewport";
import { EdaSweepPlot } from "./EdaWaveformPlot";

export type StageTab = "sweep" | "bottleneck" | "energy" | "thermal" | "floorplan" | "memory" | "provenance" | "extraction" | "yaml";
type Metric = "tokens_per_s" | "energy_mj_per_token" | "power_w";

const TABS: Array<{ id: StageTab; label: string }> = [
  { id: "bottleneck", label: "Bottleneck Trace" },
  { id: "sweep", label: "Parameter Sweep" },
  { id: "energy", label: "Energy Trace" },
  { id: "thermal", label: "Thermal" },
  { id: "floorplan", label: "Floorplan" },
  { id: "memory", label: "Memory Table" },
  { id: "provenance", label: "Provenance" },
  { id: "extraction", label: "Extraction" },
  { id: "yaml", label: "YAML Source" },
];

const METRICS: Array<{ id: Metric; label: string; unit: string }> = [
  { id: "tokens_per_s", label: "tok/s", unit: "tok/s" },
  { id: "energy_mj_per_token", label: "mJ/tok", unit: "mJ/tok" },
  { id: "power_w", label: "W", unit: "W" },
];

const SLICE_COLORS = ["#0B57D0", "#0F766E", "#D97706", "#7C3AED", "#BE123C", "#64748B"];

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
  onApplyYaml: (yaml: string) => void;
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
  const [yamlDraft, setYamlDraft] = useState(p.effectiveYaml);
  const [yamlMode, setYamlMode] = useState<"editable" | "resolved">("editable");

  const visibleTabs = TABS.filter((t) => t.id !== "extraction" || p.extraction !== null || p.tab === "extraction");
  const showCad = p.tab === "bottleneck" || p.tab === "energy" || p.tab === "thermal" || p.tab === "floorplan" || p.tab === "memory";

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-surface">
      {/* Top Half: Virtuoso / Vivado Dark CAD Viewport (when on physical tabs) */}
      {showCad && (
        <>
          <div className="h-[300px] shrink-0">
            {p.evaluating && !p.result ? (
              <div className="grid h-full place-items-center bg-[#0B1017]">
                <EdaBusyPane title={`Evaluating ${p.hardwareLabel || "design"}`} subtitle="Solving roofline & physical layout…" />
              </div>
            ) : p.result?.feasible === false ? (
              <div className="grid h-full place-items-center bg-[#0B1017] px-6 text-center font-mono text-xs text-slate-300">
                CAD layout view unavailable while configuration violates hardware constraints.
              </div>
            ) : (
              <CadViewport lens={p.tab as CadLens} result={p.result} selectedRole={hoverRole} onHoverRole={setHoverRole} />
            )}
          </div>
          {/* Classic 4px Desktop Horizontal Splitter */}
          <div className="h-1 shrink-0 border-y border-border bg-[#DCE0E6]" />
        </>
      )}

      {/* Bottom Half: Classic Rectangular IDE Document Tab Notebook */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex shrink-0 items-center justify-between border-b border-border bg-[#E4E7EC]">
          <nav className="flex flex-wrap items-center" aria-label="Analysis tabs">
            {visibleTabs.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => { p.setTab(t.id); if (t.id === "yaml") setYamlDraft(p.effectiveYaml); }}
                className={cn(
                  "-mb-px border-r border-border px-3 py-1.5 text-[11.5px] transition-colors",
                  p.tab === t.id
                    ? "border-t-2 border-t-rust bg-white font-semibold text-ink"
                    : "border-t-2 border-t-transparent bg-[#E4E7EC] text-ink-muted hover:bg-[#EDF0F4] hover:text-ink",
                )}
              >
                {t.label}
              </button>
            ))}
          </nav>

          {p.tab === "sweep" && (
            <div className="mr-2 flex items-center border border-border-strong bg-white">
              {METRICS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMetric(m.id)}
                  className={cn(
                    "px-2 py-0.5 font-mono text-[10.5px]",
                    metric === m.id ? "bg-rust text-white" : "text-ink-muted hover:text-ink",
                  )}
                >
                  {m.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Active Notebook Content */}
        <div className="min-h-0 flex-1 overflow-auto bg-white">
          {p.tab === "bottleneck" && (
            <PerfettoTraceView
              chain={p.result?.binding_chain ?? []}
              evaluating={Boolean(p.evaluating && !p.result)}
              selected={p.selectedSegment}
              onSelect={p.onSelectSegment}
            />
          )}

          {p.tab === "sweep" && (
            <div className="p-3">
              {p.sweepLoading ? (
                <div className="grid h-[260px] place-items-center">
                  <EdaBusyPane title="Running Parameter Sweep" subtitle="Evaluating operating points…" />
                </div>
              ) : p.sweepError ? (
                <div className="border border-bad/40 bg-bad-soft px-3 py-2 text-xs text-bad">{p.sweepError}</div>
              ) : p.sweep?.points?.length ? (
                <EdaSweepPlot sweep={p.sweep} metric={metric} unit={METRICS.find((m) => m.id === metric)!.unit} />
              ) : (
                <div className="p-6 text-center text-xs text-ink-subtle">Click the sweep icon next to any property in the left inspector to run a sweep.</div>
              )}
            </div>
          )}

          {p.tab === "energy" && (
            <PerfettoEnergyView rows={p.result?.energy_breakdown ?? []} evaluating={Boolean(p.evaluating && !p.result)} />
          )}

          {p.tab === "thermal" && (
            <ThermalTableView
              result={p.result}
              hotspotAvailable={!!p.hotspotAvailable}
              verifying={!!p.verifying}
              verifyNote={p.verifyNote ?? null}
              onVerify={p.onVerify}
            />
          )}

          {p.tab === "floorplan" && <FloorplanTableView result={p.result} />}

          {p.tab === "memory" && <MemoryGridView rows={p.result?.memory_table ?? []} />}

          {p.tab === "provenance" && <ProvenanceGridView rows={p.result?.provenance ?? []} />}

          {p.tab === "extraction" && (
            <div className="p-3 text-xs text-ink-muted">
              {p.extraction ? (
                <pre className="overflow-auto border border-border bg-[#F7F8FA] p-2.5 font-mono text-[11px]">{JSON.stringify(p.extraction, null, 2)}</pre>
              ) : (
                <Button size="sm" onClick={p.onAttach}>Import Specification</Button>
              )}
            </div>
          )}

          {p.tab === "yaml" && (
            <div className="flex h-full flex-col">
              <div className="flex items-center justify-between border-b border-border bg-[#F3F4F6] px-2.5 py-1 text-[11px]">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setYamlMode("editable")}
                    className={cn("px-2 py-0.5", yamlMode === "editable" ? "bg-rust text-white" : "text-ink-muted")}
                  >
                    Editable
                  </button>
                  <button
                    type="button"
                    onClick={() => setYamlMode("resolved")}
                    className={cn("px-2 py-0.5", yamlMode === "resolved" ? "bg-rust text-white" : "text-ink-muted")}
                  >
                    Resolved
                  </button>
                </div>
                {yamlMode === "editable" && (
                  <Button size="sm" variant="primary" onClick={() => p.onApplyYaml(yamlDraft)}>Apply YAML</Button>
                )}
              </div>
              <textarea
                value={yamlMode === "editable" ? yamlDraft : (p.result?.resolved_yaml ?? "")}
                readOnly={yamlMode === "resolved"}
                onChange={(e) => setYamlDraft(e.target.value)}
                spellCheck={false}
                className="min-h-[240px] w-full flex-1 resize-none p-3 font-mono text-[11.5px] leading-relaxed text-ink outline-none"
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/* ---------------- Perfetto-Style Horizontal Execution Timeline + Slice Table ---------------- */

function PerfettoTraceView({
  chain,
  evaluating,
  selected,
  onSelect,
}: {
  chain: BindingSegment[];
  evaluating: boolean;
  selected: string | null;
  onSelect: (id: string | null) => void;
}) {
  const sorted = useMemo(() => [...chain].sort((a, b) => b.share_pct - a.share_pct), [chain]);
  const totalMs = useMemo(() => sorted.reduce((acc, s) => acc + (s.time_ms ?? 0), 0), [sorted]);

  if (evaluating) return <div className="grid h-[180px] place-items-center"><EdaBusyPane title="Solving Step Trace" /></div>;
  if (!sorted.length) return <div className="p-6 text-xs text-ink-subtle">No bottleneck trace available.</div>;

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="flex flex-col">
      {/* Perfetto Time Ruler + Contiguous Stacked Flame Track */}
      <div className="border-b border-border bg-[#F7F8FA] px-3 py-2.5">
        <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-ink-subtle">
          {ticks.map((t) => (
            <span key={t}>{(totalMs * t).toFixed(1)} ms</span>
          ))}
        </div>
        <div className="flex h-7 w-full overflow-hidden border border-border-strong bg-white">
          {sorted.map((seg, i) => {
            const col = SLICE_COLORS[i % SLICE_COLORS.length];
            const active = selected === seg.id;
            return (
              <button
                key={seg.id}
                type="button"
                onClick={() => onSelect(active ? null : seg.id)}
                style={{ width: `${Math.max(seg.share_pct, 0.4)}%`, backgroundColor: col }}
                title={`${seg.label}: ${fmtNum(seg.share_pct, 1)}% (${fmtNum(seg.time_ms, 2)} ms)`}
                className={cn(
                  "flex h-full items-center overflow-hidden border-r border-white/40 px-1.5 text-left font-mono text-[10px] font-medium text-white transition-opacity",
                  selected && !active && "opacity-45",
                )}
              >
                {seg.share_pct >= 10 && <span className="truncate">{seg.label} ({fmtNum(seg.share_pct, 0)}%)</span>}
              </button>
            );
          })}
        </div>
      </div>

      {/* Perfetto Slice Summary Table */}
      <table className="w-full border-collapse text-left text-[11.5px]">
        <thead className="bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
          <tr className="border-b border-border">
            <th className="border-r border-border px-3 py-1">Component</th>
            <th className="border-r border-border px-3 py-1 text-right">Time (ms)</th>
            <th className="border-r border-border px-3 py-1 text-right">Share (%)</th>
            <th className="px-3 py-1">Detail</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[#E5E7EB]">
          {sorted.map((seg, i) => {
            const col = SLICE_COLORS[i % SLICE_COLORS.length];
            const active = selected === seg.id;
            return (
              <tr
                key={seg.id}
                onClick={() => onSelect(active ? null : seg.id)}
                className={cn("cursor-pointer hover:bg-[#E8F0FE]", active && "bg-[#E8F0FE] font-semibold")}
              >
                <td className="border-r border-[#E5E7EB] px-3 py-1.5">
                  <span className="inline-flex items-center gap-2">
                    <span className="inline-block h-2.5 w-2.5 shrink-0" style={{ backgroundColor: col }} />
                    {seg.label}
                  </span>
                </td>
                <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum(seg.time_ms, 2)}</td>
                <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum(seg.share_pct, 1)}%</td>
                <td className="px-3 py-1.5 text-[11px] text-ink-subtle">{seg.detail ?? seg.category ?? "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function PerfettoEnergyView({ rows, evaluating }: { rows: EnergyRow[]; evaluating: boolean }) {
  const total = rows.reduce((acc, r) => acc + (r.mj_per_token ?? 0), 0);
  if (evaluating) return <div className="grid h-[180px] place-items-center"><EdaBusyPane title="Solving Energy Breakdown" /></div>;
  if (!rows.length) return <div className="p-6 text-xs text-ink-subtle">No energy breakdown reported.</div>;

  return (
    <div className="flex flex-col">
      <div className="border-b border-border bg-[#F7F8FA] px-3 py-2.5">
        <div className="flex h-6 w-full overflow-hidden border border-border-strong bg-white">
          {rows.map((r, i) => {
            const pct = r.share_pct ?? (total > 0 ? (r.mj_per_token / total) * 100 : 0);
            const col = SLICE_COLORS[i % SLICE_COLORS.length];
            return (
              <div
                key={r.label}
                style={{ width: `${Math.max(pct, 0.4)}%`, backgroundColor: col }}
                title={`${r.label}: ${fmtNum(r.mj_per_token, 1)} mJ/tok (${fmtNum(pct, 1)}%)`}
                className="flex h-full items-center overflow-hidden border-r border-white/40 px-1.5 font-mono text-[10px] text-white"
              >
                {pct >= 11 && <span className="truncate">{r.label}</span>}
              </div>
            );
          })}
        </div>
      </div>

      <table className="w-full border-collapse text-left text-[11.5px]">
        <thead className="bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
          <tr className="border-b border-border">
            <th className="border-r border-border px-3 py-1">Subsystem</th>
            <th className="border-r border-border px-3 py-1 text-right">Energy (mJ/tok)</th>
            <th className="px-3 py-1 text-right">Share (%)</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[#E5E7EB]">
          {rows.map((r, i) => {
            const pct = r.share_pct ?? (total > 0 ? (r.mj_per_token / total) * 100 : 0);
            return (
              <tr key={r.label} className={i % 2 === 1 ? "bg-[#FAFBFD]" : ""}>
                <td className="border-r border-[#E5E7EB] px-3 py-1.5">
                  <span className="inline-flex items-center gap-2">
                    <span className="inline-block h-2.5 w-2.5 shrink-0" style={{ backgroundColor: SLICE_COLORS[i % SLICE_COLORS.length] }} />
                    {r.label}
                  </span>
                </td>
                <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum(r.mj_per_token, 1)}</td>
                <td className="px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum(pct, 1)}%</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ThermalTableView({
  result,
  hotspotAvailable,
  verifying,
  verifyNote,
  onVerify,
}: {
  result: EvaluateResponse | null;
  hotspotAvailable: boolean;
  verifying: boolean;
  verifyNote: string | null;
  onVerify?: () => void;
}) {
  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const th = (raw.thermal ?? {}) as Record<string, unknown>;
  const snap = (raw.snapshot ?? {}) as Record<string, unknown>;
  return (
    <div className="flex flex-col">
      <div className="flex items-center justify-between border-b border-border bg-[#F7F8FA] px-3 py-1.5 text-[11px]">
        <span>Thermal Solver: <strong className="font-mono">{String(th.model ?? "power_density_screen")}</strong></span>
        {onVerify && (
          <Button size="sm" variant="primary" disabled={verifying || !hotspotAvailable} onClick={onVerify}>
            {verifying ? (verifyNote || "Running HotSpot…") : "Run HotSpot 7.0"}
          </Button>
        )}
      </div>
      <table className="w-full border-collapse text-left text-[11.5px]">
        <tbody className="divide-y divide-[#E5E7EB]">
          {[
            ["Total Package Power", `${fmtNum(result?.headline?.power_w, 1)} W`],
            ["On-Die Power", `${fmtNum(snap.power_on_die_w as number | null, 1)} W`],
            ["Power Density", `${fmtNum(snap.power_density_w_mm2 as number | null, 3)} W/mm²`],
            ["Cooling Limit", `${fmtNum(snap.max_w_per_mm2 as number | null, 2)} W/mm² · ${fmtNum(snap.cooling_limit_c as number | null, 0)} °C`],
            ["Peak Junction Temp", result?.headline?.peak_temp_c != null ? `${fmtNum(result.headline.peak_temp_c, 1)} °C` : "Screen pass (run HotSpot for 3D Tj)"],
            ["Thermal Status", String(result?.headline?.thermal_label ?? th.status ?? "Nominal")],
          ].map(([k, v], i) => (
            <tr key={k} className={i % 2 === 1 ? "bg-[#FAFBFD]" : ""}>
              <td className="w-1/2 border-r border-[#E5E7EB] px-3 py-1.5 font-medium text-ink-muted">{k}</td>
              <td className="px-3 py-1.5 font-mono text-ink">{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function FloorplanTableView({ result }: { result: EvaluateResponse | null }) {
  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const snap = (raw.snapshot ?? {}) as Record<string, unknown>;
  const ab = (snap.area_breakdown ?? {}) as Record<string, number>;
  const area = result?.headline?.die_area_mm2 ?? 0;
  const rows = [
    ["Compute Logic (MXU + VPU)", ab.compute_pct ?? 55],
    ["On-Die SRAM / Scratchpad", ab.sram_pct ?? 28],
    ["Interconnect / Control / I/O", Math.max(0, 100 - (ab.compute_pct ?? 55) - (ab.sram_pct ?? 28))],
  ] as const;

  return (
    <table className="w-full border-collapse text-left text-[11.5px]">
      <thead className="bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
        <tr className="border-b border-border">
          <th className="border-r border-border px-3 py-1">Silicon Region</th>
          <th className="border-r border-border px-3 py-1 text-right">Est. Area (mm²)</th>
          <th className="px-3 py-1 text-right">Die Share (%)</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-[#E5E7EB]">
        {rows.map(([lbl, pct], i) => (
          <tr key={lbl} className={i % 2 === 1 ? "bg-[#FAFBFD]" : ""}>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5">{lbl}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum((area * pct) / 100, 1)}</td>
            <td className="px-3 py-1.5 text-right font-mono tabular-nums">{fmtNum(pct, 1)}%</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function MemoryGridView({ rows }: { rows: MemoryRow[] }) {
  if (!rows.length) return <div className="p-6 text-xs text-ink-subtle">No memory hierarchy rows reported.</div>;
  return (
    <table className="w-full border-collapse text-left text-[11.5px]">
      <thead className="bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
        <tr className="border-b border-border">
          <th className="border-r border-border px-3 py-1">Tier</th>
          <th className="border-r border-border px-3 py-1">Technology</th>
          <th className="border-r border-border px-3 py-1 text-right">Capacity (GB)</th>
          <th className="border-r border-border px-3 py-1 text-right">Bandwidth (GB/s)</th>
          <th className="px-3 py-1 text-right">Energy (pJ/bit)</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-[#E5E7EB] font-mono text-[11px] tabular-nums">
        {rows.map((r, i) => (
          <tr key={`${r.tier}-${i}`} className={i % 2 === 1 ? "bg-[#FAFBFD]" : ""}>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5 font-sans font-medium text-ink">{r.tier}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-ink-muted">{String(r.technology ?? "—")}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right">{r.capacity_gb != null ? fmtNum(r.capacity_gb, 2) : "—"}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1.5 text-right">{r.bandwidth_gb_s != null ? fmtNum(r.bandwidth_gb_s, 0) : "—"}</td>
            <td className="px-3 py-1.5 text-right">{r.energy_pj_per_bit != null ? fmtNum(r.energy_pj_per_bit, 2) : "—"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ProvenanceGridView({ rows }: { rows: ProvenanceRow[] }) {
  if (!rows.length) return <div className="p-6 text-xs text-ink-subtle">No provenance records reported.</div>;
  return (
    <table className="w-full border-collapse text-left text-[11px]">
      <thead className="bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
        <tr className="border-b border-border">
          <th className="border-r border-border px-3 py-1">Parameter</th>
          <th className="border-r border-border px-3 py-1">Value</th>
          <th className="border-r border-border px-3 py-1">Status</th>
          <th className="px-3 py-1">Source / Basis</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-[#E5E7EB]">
        {rows.map((r, i) => (
          <tr key={`${r.path}-${i}`} className={i % 2 === 1 ? "bg-[#FAFBFD]" : ""}>
            <td className="border-r border-[#E5E7EB] px-3 py-1 font-mono text-[10.5px] text-ink">{r.path}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1 font-mono text-[10.5px]">{String(r.value ?? "—")}</td>
            <td className="border-r border-[#E5E7EB] px-3 py-1 text-ink-muted">{r.status ?? "—"}</td>
            <td className="px-3 py-1 text-ink-subtle">{r.source ?? "—"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
