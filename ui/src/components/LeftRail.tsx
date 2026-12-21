import { useMemo, useState } from "react";
import { Activity, ChevronDown, ChevronRight, ShieldAlert, X } from "lucide-react";
import type { Assumption, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, formatValue } from "../config";
import { Button, Card, Input, Select, UiPopover, cn } from "./ui/primitives";

interface Props {
  overrides: Override[];
  onRemoveOverride: (path: string, origin: Override["origin"]) => void;
  onClearOverrides: () => void;
  assumptions: Assumption[];
  provenance: ProvenanceRow[];
  fieldOrigins: Record<string, string>;
  highlight: Set<string> | null;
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
  "hardware.extends": "Architecture",
  "hardware.logic.fold_pipelining": "Fold pipelining",
  "hardware.logic.weight_load_mode": "Weight load mode",
  "hardware.logic.weight_load_rows_per_cycle": "Weight rows / cycle",
  "hardware.logic.partial_sum_unit": "Partial-sum unit",
  "hardware.logic.vector_banks_per_array": "Vector banks / array",
  "hardware.logic.split_reduction": "Split reduction",
  "options.weight_prefetch.speculate_gathers": "Speculative prefetch",
  "options.weight_prefetch.hit_rate": "Prefetch hit rate",
  "options.weight_prefetch.speculation": "Prefetch mode",
};

function cleanLabel(path: string, label: string) {
  if (FRIENDLY_NAMES[path]) return FRIENDLY_NAMES[path];
  if (!label.includes(".") && !label.includes("_")) return label;
  const tail = label.split(".").slice(-1)[0].replace(/_/g, " ");
  return tail.charAt(0).toUpperCase() + tail.slice(1);
}

function cleanImpact(raw?: string | null) {
  if (!raw) return null;
  return raw.replace(/\s*\(fixed plan\)/i, "").replace(/^[^:]+:\s*/, "").trim();
}

function groupFor(path: string): string {
  if (path.startsWith("workload.")) return "Workload";
  if (path.startsWith("options.weight_prefetch") || path.includes("memory") || path.includes("hbm") || path.includes("sram")) return "Memory & Prefetch";
  if (path.includes("logic.") || path.includes("matrix") || path.includes("vector") || path === "hardware.extends") return "Compute Array";
  return "Advanced";
}

export function ControlsCard(p: Props) {
  const [expanded, setExpanded] = useState(false);
  const [openGroup, setOpenGroup] = useState<string | null>("Workload");

  const assertable = useMemo(
    () => new Set(p.provenance.filter((r) => r.overridable_as_asserted).map((r) => r.path)),
    [p.provenance],
  );

  const sorted = useMemo(() => {
    const rank = (a: Assumption) => (p.highlight?.has(a.path) ? 10000 : 0) + Math.abs(a.impact_pct ?? 0);
    const seen = new Set<string>();
    return [...p.assumptions]
      .filter((a) => !a.path.includes("clock_handoff") && !a.path.includes("estimate_range") && a.path !== "hardware.extends" && a.path !== "workload.model")
      .filter((a) => {
        const lbl = cleanLabel(a.path, a.label);
        if (seen.has(lbl)) return false;
        seen.add(lbl);
        return true;
      })
      .sort((a, b) => rank(b) - rank(a));
  }, [p.assumptions, p.highlight]);

  const primary = useMemo(
    () => sorted.filter((a) => !a.path.includes("clock_handoff") && a.path !== "hardware.extends" && a.path !== "workload.model"),
    [sorted],
  );
  const topFive = (primary.length >= 3 ? primary : sorted).slice(0, 5);
  const topSet = new Set(topFive.map((a) => a.path));

  const extraGroups = useMemo(() => {
    const map = new Map<string, Assumption[]>();
    for (const a of sorted) {
      if (topSet.has(a.path)) continue;
      const g = groupFor(a.path);
      if (!map.has(g)) map.set(g, []);
      map.get(g)!.push(a);
    }
    return ["Workload", "Compute Array", "Memory & Prefetch", "Advanced"]
      .filter((g) => map.has(g))
      .map((g) => ({ name: g, items: map.get(g)! }));
  }, [sorted, topFive]);

  const renderRow = (a: Assumption) => (
    <ParamRow
      key={a.path}
      a={a}
      origin={p.overrides.find((o) => o.path === a.path)?.origin ?? p.fieldOrigins[a.path] ?? a.origin ?? "preset"}
      hl={p.highlight ? (p.highlight.has(a.path) ? "hl" : "dim") : ""}
      onEdit={(v) => p.onEdit(a.path, v)}
      onSweep={() => p.onSweep(a)}
      canAssert={assertable.has(a.path) || /estimat|default|derived/i.test(a.provenance ?? "")}
      onAssert={(v, src) => p.onAssert(a.path, v, src)}
      sweeping={p.sweepParam === a.path}
    />
  );

  return (
    <Card className="p-6" aria-label="Parameters">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="font-mono text-xs font-bold uppercase tracking-wider text-ink">Parameters</h2>
        {p.overrides.length > 0 && (
          <button type="button" onClick={p.onClearOverrides} className="text-xs font-medium text-rust hover:underline">
            Reset ({p.overrides.length})
          </button>
        )}
      </div>

      {p.overrides.length > 0 && (
        <div className="mb-4 flex flex-wrap gap-1.5">
          {p.overrides.map((o) => (
            <span
              key={`${o.origin}:${o.path}`}
              className="inline-flex items-center gap-1 rounded-md border border-rust bg-rust-soft py-0.5 pr-1.5 pl-2 font-mono text-[10.5px] font-semibold text-rust"
            >
              <span>{cleanLabel(o.path, o.path)}={formatValue(o.value)}</span>
              <button
                type="button"
                aria-label={`Remove ${o.path}`}
                onClick={() => p.onRemoveOverride(o.path, o.origin)}
                className="grid h-4 w-4 place-items-center rounded-full hover:bg-rust/15"
              >
                <X className="h-3 w-3" />
              </button>
            </span>
          ))}
        </div>
      )}

      {sorted.length === 0 ? (
        <div className="py-10 text-center text-xs text-ink-subtle">Loading…</div>
      ) : (
        <>
          <div className="divide-y divide-dashed divide-border-strong">
            {(p.highlight ? sorted.filter((a) => p.highlight!.has(a.path)) : topFive).map(renderRow)}
          </div>

          {!p.highlight && extraGroups.length > 0 && (
            <div className="mt-4 border-t border-canvas-subtle pt-3">
              <button
                type="button"
                onClick={() => setExpanded((e) => !e)}
                className="flex w-full items-center justify-between rounded-lg border border-border-strong bg-canvas px-2.5 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-ink-muted transition hover:border-ink hover:text-ink"
              >
                <span>{expanded ? "Hide additional parameters" : `More parameters (${sorted.length - topFive.length})`}</span>
                {expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              </button>

              {expanded && (
                <div className="mt-2 flex flex-col gap-1">
                  {extraGroups.map((g) => {
                    const isOpen = openGroup === g.name;
                    return (
                      <div key={g.name} className="border-t border-canvas-subtle/80 pt-1">
                        <button
                          type="button"
                          onClick={() => setOpenGroup(isOpen ? null : g.name)}
                          className="flex w-full items-center justify-between rounded-lg px-2 py-2 text-xs font-semibold text-ink-muted hover:text-ink"
                        >
                          <span>{g.name}</span>
                          <span className="flex items-center gap-1.5 font-mono text-[11px] font-normal text-ink-subtle">
                            {g.items.length}
                            {isOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                          </span>
                        </button>
                        {isOpen && (
                          <div className="divide-y divide-dashed divide-border-strong pl-2">
                            {g.items.map(renderRow)}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </Card>
  );
}

function ParamRow({
  a, origin, hl, onEdit, onSweep, canAssert, onAssert, sweeping,
}: {
  a: Assumption;
  origin: string;
  hl: string;
  onEdit: (v: unknown) => void;
  onSweep: () => void;
  canAssert: boolean;
  onAssert: (v: unknown, source: string) => void;
  sweeping: boolean;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [assertOpen, setAssertOpen] = useState(false);
  const [aVal, setAVal] = useState("");
  const [aSrc, setASrc] = useState("");

  const label = cleanLabel(a.path, a.label);
  const impact = cleanImpact(a.impact_label);

  let control: JSX.Element;
  if (a.kind === "bool" || typeof a.value === "boolean") {
    control = (
      <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-0.5 shadow-[2px_2px_0_#E4DACB]">
        {[true, false].map((b) => (
          <button
            key={String(b)}
            type="button"
            onClick={() => onEdit(b)}
            className={cn(
              "h-7 rounded-lg border px-2.5 font-mono text-[10.5px] font-semibold uppercase transition",
              a.value === b ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]" : "border-transparent text-ink-muted hover:text-ink",
            )}
          >
            {b ? "On" : "Off"}
          </button>
        ))}
      </div>
    );
  } else if (a.options && a.options.length > 0 && a.options.length <= 3) {
    control = (
      <div className="inline-flex flex-wrap gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-0.5 shadow-[2px_2px_0_#E4DACB]">
        {a.options.map((v) => (
          <button
            key={String(v)}
            type="button"
            onClick={() => onEdit(coerce(String(v), a.options![0]))}
            className={cn(
              "h-7 rounded-lg border px-2 font-mono text-[10.5px] font-semibold uppercase transition",
              a.value === v ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]" : "border-transparent text-ink-muted hover:text-ink",
            )}
          >
            {String(v).replace(/_/g, " ")}
          </button>
        ))}
      </div>
    );
  } else if (a.options && a.options.length > 3) {
    control = (
      <Select value={String(a.value)} onChange={(e) => onEdit(coerce(e.target.value, a.options![0]))}>
        {a.options.map((v) => <option key={String(v)} value={String(v)}>{String(v)}</option>)}
      </Select>
    );
  } else if (editing) {
    control = (
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setEditing(false);
          if (draft.trim() !== "") onEdit(coerce(draft, a.value));
        }}
      >
        <Input
          autoFocus
          className="font-mono text-xs"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => setEditing(false)}
          onKeyDown={(e) => e.key === "Escape" && setEditing(false)}
        />
      </form>
    );
  } else {
    control = (
      <button
        type="button"
        onClick={() => { setDraft(formatValue(a.value)); setEditing(true); }}
        className="h-9 w-full rounded-lg border-[1.5px] border-ink bg-surface px-3 text-left font-mono text-xs font-semibold text-ink shadow-[2px_2px_0_#E4DACB] transition hover:border-rust"
      >
        {formatValue(a.value)}{a.unit ? ` ${a.unit}` : ""}
      </button>
    );
  }

  return (
    <div id={`asm-${a.path}`} className={cn("flex flex-col gap-2 py-3.5 first:pt-0 last:pb-0 transition-opacity", hl === "dim" && "opacity-35")}>
      <div className="flex items-baseline justify-between gap-2">
        <span className={cn("font-mono text-[11px] font-semibold uppercase tracking-wide", hl === "hl" ? "text-rust" : "text-ink")} title={a.path}>
          {label}
          {(origin === "inferred" || origin === "asserted") && (
            <span className="ml-1.5 text-[10px] font-semibold text-rust uppercase">· {origin === "asserted" ? "override" : origin}</span>
          )}
        </span>
        {impact && <span className="shrink-0 font-mono text-[11px] font-medium text-rust">{impact}</span>}
      </div>

      <div className="flex items-center gap-1.5">
        <div className="min-w-0 flex-1">{control}</div>
        {a.sweepable && (
          <Button size="icon" variant={sweeping ? "active" : "ghost"} title={`Sweep ${label}`} onClick={onSweep}>
            <Activity className="h-3.5 w-3.5" />
          </Button>
        )}
        {canAssert && (
          <UiPopover
            open={assertOpen}
            onOpenChange={(o) => {
              if (o) { setAVal(formatValue(a.value)); setASrc(""); }
              setAssertOpen(o);
            }}
            title={`Override ${label}`}
            trigger={
              <Button size="icon" variant="ghost" title="Override value">
                <ShieldAlert className="h-3.5 w-3.5" />
              </Button>
            }
          >
            <Input className="font-mono text-xs" placeholder="Value" value={aVal} onChange={(e) => setAVal(e.target.value)} />
            <Input className="text-xs" placeholder="Source reference" value={aSrc} onChange={(e) => setASrc(e.target.value)} />
            <div className="flex justify-end gap-1.5">
              <Button size="sm" variant="ghost" onClick={() => setAssertOpen(false)}>Cancel</Button>
              <Button
                size="sm"
                variant="primary"
                onClick={() => { onAssert(coerce(aVal, a.value), aSrc.trim() || "user asserted"); setAssertOpen(false); }}
              >
                Apply
              </Button>
            </div>
          </UiPopover>
        )}
      </div>
    </div>
  );
}
