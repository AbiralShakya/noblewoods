import { useMemo, useState } from "react";
import { Activity, ChevronDown, ChevronRight, X } from "lucide-react";
import type { Assumption, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, formatValue } from "../config";
import { ThreeBarSpinner, cn } from "./ui/primitives";

interface Props {
  overrides: Override[];
  onRemoveOverride: (path: string, origin: Override["origin"]) => void;
  onClearOverrides: () => void;
  assumptions: Assumption[];
  provenance: ProvenanceRow[];
  fieldOrigins: Record<string, string>;
  highlight: Set<string> | null;
  evaluating?: boolean;
  onEdit: (path: string, value: unknown) => void;
  onSweep: (a: Assumption) => void;
  onAssert: (path: string, value: unknown, source: string) => void;
  sweepParam: string | null;
}

const FRIENDLY_NAMES: Record<string, string> = {
  "workload.batch": "Batch size",
  "workload.context": "Context length",
  "workload.phase": "Phase",
  "workload.parallelism.tp": "Tensor parallel",
  "workload.parallelism.pp": "Pipeline parallel",
  "hardware.logic.array_count": "Matrix arrays / die",
  "hardware.logic.fold_pipelining": "Fold pipelining",
  "hardware.logic.weight_load_mode": "Weight load mode",
  "hardware.logic.weight_load_rows_per_cycle": "Weight rows / cycle",
  "hardware.logic.partial_sum_unit": "Partial-sum unit",
  "hardware.logic.vector_banks_per_array": "Vector banks / array",
  "hardware.logic.split_reduction": "Split reduction",
  "options.weight_prefetch.speculate_gathers": "Speculative prefetch",
  "options.weight_prefetch.hit_rate": "Prefetch hit rate",
};

function cleanLabel(path: string, label: string) {
  if (FRIENDLY_NAMES[path]) return FRIENDLY_NAMES[path];
  if (!label.includes(".") && !label.includes("_")) return label;
  const tail = label.split(".").slice(-1)[0].replace(/_/g, " ");
  return tail.charAt(0).toUpperCase() + tail.slice(1);
}

function shortDelta(raw?: string | null): { text: string; bad?: boolean; good?: boolean } | null {
  if (!raw) return null;
  if (/infeasible|oom/i.test(raw)) return { text: "OOM", bad: true };
  const m = raw.match(/([+-]\d+%)/);
  if (m) return { text: m[1], good: m[1].startsWith("+") && m[1] !== "+0%", bad: m[1].startsWith("-") };
  return null;
}

function groupFor(path: string): string {
  if (path.startsWith("workload.")) return "Workload";
  if (path.includes("logic.") || path.includes("matrix") || path.includes("vector")) return "Microarchitecture";
  if (path.startsWith("options.weight_prefetch") || path.includes("memory") || path.includes("hbm") || path.includes("sram")) return "Memory & Prefetch";
  return "Other";
}

export function ControlsCard(p: Props) {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({ "Memory & Prefetch": true, Other: true });

  const groups = useMemo(() => {
    const seen = new Set<string>();
    const map = new Map<string, Assumption[]>();
    for (const a of p.assumptions) {
      if (seen.has(a.path) || a.path.includes("clock_handoff") || a.path === "hardware.extends" || a.path === "workload.model") continue;
      seen.add(a.path);
      const g = groupFor(a.path);
      if (!map.has(g)) map.set(g, []);
      map.get(g)!.push(a);
    }
    return ["Workload", "Microarchitecture", "Memory & Prefetch", "Other"]
      .filter((g) => map.has(g))
      .map((name) => ({ name, items: map.get(name)! }));
  }, [p.assumptions]);

  return (
    <div className="flex h-full flex-col bg-[#F3F4F6] text-[11.5px]" aria-label="Cell Properties">
      {/* Vivado Property Window Title Bar */}
      <div className="flex h-6 shrink-0 items-center justify-between border-b border-border bg-[#E4E7EC] px-2">
        <div className="flex items-center gap-1.5 font-semibold text-ink">
          <span>Properties</span>
          {p.evaluating && <ThreeBarSpinner className="h-3 text-rust" />}
        </div>
        {p.overrides.length > 0 && (
          <button type="button" onClick={p.onClearOverrides} className="text-[10.5px] font-medium text-rust hover:underline">
            Reset ({p.overrides.length})
          </button>
        )}
      </div>

      {/* Active Overrides Strip (if any) */}
      {p.overrides.length > 0 && (
        <div className="flex flex-wrap gap-1 border-b border-border bg-[#EEF4FB] px-2 py-1">
          {p.overrides.map((o) => (
            <span key={`${o.origin}:${o.path}`} className="inline-flex items-center gap-1 border border-rust-border bg-white px-1 py-0 font-mono text-[10px] text-rust">
              <span>{cleanLabel(o.path, o.path)}={formatValue(o.value)}</span>
              <button type="button" onClick={() => p.onRemoveOverride(o.path, o.origin)} className="hover:text-bad">
                <X className="h-2.5 w-2.5" />
              </button>
            </span>
          ))}
        </div>
      )}

      {/* Qt / Vivado 2-Column Property Grid */}
      <div className="flex-1 overflow-y-auto bg-white">
        {!groups.length ? (
          <div className="p-3 text-[11px] text-ink-subtle">
            {p.evaluating ? "Loading properties…" : "No editable properties."}
          </div>
        ) : (
          <table className="w-full border-collapse text-left text-[11px]">
            <thead className="sticky top-0 z-10 bg-[#ECEFF3] text-[10.5px] font-semibold text-ink-muted">
              <tr className="border-b border-border">
                <th className="w-[46%] border-r border-border px-2 py-1">Property</th>
                <th className="w-[34%] border-r border-border px-2 py-1">Value</th>
                <th className="w-[20%] px-1.5 py-1 text-right">Δ</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => {
                const isClosed = !!collapsed[g.name];
                return [
                  <tr
                    key={`grp-${g.name}`}
                    onClick={() => setCollapsed((c) => ({ ...c, [g.name]: !c[g.name] }))}
                    className="cursor-pointer border-b border-border bg-[#E8EBF0] font-semibold text-ink select-none hover:bg-[#DFE4EC]"
                  >
                    <td colSpan={3} className="px-1.5 py-1">
                      <span className="inline-flex items-center gap-1">
                        {isClosed ? <ChevronRight className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                        {g.name} ({g.items.length})
                      </span>
                    </td>
                  </tr>,
                  ...(!isClosed
                    ? g.items.map((a, idx) => {
                        const ov = p.overrides.find((o) => o.path === a.path);
                        const val = ov ? ov.value : a.value;
                        const delta = shortDelta(a.impact_label);
                        const isHl = p.highlight?.has(a.path);
                        const isSwp = p.sweepParam === a.path;
                        const opts = a.options ?? [];
                        return (
                          <tr
                            key={a.path}
                            className={cn(
                              "border-b border-[#E5E7EB]",
                              idx % 2 === 1 && "bg-[#FAFBFD]",
                              isHl && "bg-[#FEF7E0]",
                            )}
                          >
                            <td className="border-r border-[#E5E7EB] px-2 py-1 text-ink" title={a.path}>
                              <div className="truncate">{cleanLabel(a.path, a.label)}</div>
                            </td>
                            <td className="border-r border-[#E5E7EB] p-0 font-mono text-[11px]">
                              {opts.length > 0 ? (
                                <select
                                  aria-label={cleanLabel(a.path, a.label)}
                                  value={String(val)}
                                  onChange={(e) => p.onEdit(a.path, coerce(e.target.value, a.value))}
                                  className="h-6 w-full cursor-pointer bg-transparent px-1.5 font-mono text-[11px] text-ink outline-none focus:bg-[#E8F0FE]"
                                >
                                  {opts.map((opt) => (
                                    <option key={String(opt)} value={String(opt)}>
                                      {String(opt)}
                                    </option>
                                  ))}
                                </select>
                              ) : typeof val === "boolean" ? (
                                <label className="flex h-6 cursor-pointer items-center gap-1.5 px-1.5">
                                  <input
                                    type="checkbox"
                                    checked={val}
                                    onChange={(e) => p.onEdit(a.path, e.target.checked)}
                                    className="h-3 w-3 accent-rust"
                                  />
                                  <span>{val ? "true" : "false"}</span>
                                </label>
                              ) : (
                                <input
                                  aria-label={cleanLabel(a.path, a.label)}
                                  defaultValue={formatValue(val)}
                                  onBlur={(e) => {
                                    const next = coerce(e.target.value, a.value);
                                    if (JSON.stringify(next) !== JSON.stringify(val)) p.onEdit(a.path, next);
                                  }}
                                  onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
                                  className="h-6 w-full bg-transparent px-1.5 font-mono text-[11px] text-ink outline-none focus:bg-[#E8F0FE]"
                                />
                              )}
                            </td>
                            <td className="px-1 py-0.5 text-right font-mono text-[10px]">
                              <div className="inline-flex items-center justify-end gap-1">
                                {delta && (
                                  <span
                                    title={a.impact_label ?? undefined}
                                    className={cn(delta.good ? "text-ok" : delta.bad ? "text-bad" : "text-ink-subtle")}
                                  >
                                    {delta.text}
                                  </span>
                                )}
                                {a.sweepable !== false && (opts.length > 1 || typeof a.value === "number") && (
                                  <button
                                    type="button"
                                    onClick={() => p.onSweep(a)}
                                    title={`Sweep ${cleanLabel(a.path, a.label)}`}
                                    className={cn(
                                      "grid h-4 w-4 place-items-center hover:text-rust",
                                      isSwp ? "bg-rust text-white" : "text-ink-subtle",
                                    )}
                                  >
                                    <Activity className="h-2.5 w-2.5" />
                                  </button>
                                )}
                              </div>
                            </td>
                          </tr>
                        );
                      })
                    : []),
                ];
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
