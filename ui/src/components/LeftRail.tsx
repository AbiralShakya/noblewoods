import { useMemo, useState } from "react";
import { Activity, ShieldAlert, X } from "lucide-react";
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

function cleanLabel(label: string) {
  if (!label.includes(".")) return label;
  const last = label.split(".").slice(-1)[0].replace(/_/g, " ");
  return last.charAt(0).toUpperCase() + last.slice(1);
}

function cleanImpact(raw?: string | null) {
  if (!raw) return null;
  return raw.replace(/\s*\(fixed plan\)/i, "").replace(/^[^:]+:\s*/, "").trim();
}

export function ControlsCard(p: Props) {
  const [showAll, setShowAll] = useState(false);

  const assertable = useMemo(
    () => new Set(p.provenance.filter((r) => r.overridable_as_asserted).map((r) => r.path)),
    [p.provenance],
  );

  const sorted = useMemo(() => {
    const rank = (a: Assumption) => (p.highlight?.has(a.path) ? 10000 : 0) + Math.abs(a.impact_pct ?? 0);
    return [...p.assumptions].sort((a, b) => rank(b) - rank(a));
  }, [p.assumptions, p.highlight]);

  const primary = sorted.filter((a) => !a.path.includes("clock_handoff"));
  const visible = showAll || p.highlight ? sorted : (primary.length >= 3 ? primary : sorted).slice(0, 5);

  return (
    <Card className="p-6" aria-label="Controls">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold tracking-tight text-ink">Parameters</h2>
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
              className="inline-flex items-center gap-1 rounded-full bg-rust-soft py-0.5 pr-1.5 pl-2.5 font-mono text-[11px] text-rust"
            >
              <span>{o.path.split(".").slice(-1)[0]}={formatValue(o.value)}</span>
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
        <div className="divide-y divide-canvas-subtle">
          {visible.map((a) => (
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
          ))}
        </div>
      )}

      {sorted.length > 5 && !p.highlight && (
        <button
          type="button"
          onClick={() => setShowAll((s) => !s)}
          className="mt-4 w-full rounded-xl py-2 text-xs font-medium text-ink-muted transition hover:bg-canvas-subtle hover:text-ink"
        >
          {showAll ? "Show fewer" : `Show all ${sorted.length}`}
        </button>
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

  const impact = cleanImpact(a.impact_label);

  let control: JSX.Element;
  if (a.kind === "bool" || typeof a.value === "boolean") {
    control = (
      <div className="inline-flex rounded-xl bg-canvas-subtle p-0.5">
        {[true, false].map((b) => (
          <button
            key={String(b)}
            type="button"
            onClick={() => onEdit(b)}
            className={cn(
              "h-7 rounded-lg px-3 text-xs font-medium transition",
              a.value === b ? "bg-surface text-rust shadow-xs" : "text-ink-muted hover:text-ink",
            )}
          >
            {b ? "On" : "Off"}
          </button>
        ))}
      </div>
    );
  } else if (a.options && a.options.length > 0 && a.options.length <= 3) {
    control = (
      <div className="inline-flex flex-wrap rounded-xl bg-canvas-subtle p-0.5">
        {a.options.map((v) => (
          <button
            key={String(v)}
            type="button"
            onClick={() => onEdit(coerce(String(v), a.options![0]))}
            className={cn(
              "h-7 rounded-lg px-2.5 text-xs font-medium transition",
              a.value === v ? "bg-surface text-rust shadow-xs" : "text-ink-muted hover:text-ink",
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
        className="h-9 w-full rounded-xl border border-border bg-surface-soft px-3 text-left font-mono text-xs text-ink transition hover:border-border-strong hover:bg-surface"
      >
        {formatValue(a.value)}{a.unit ? ` ${a.unit}` : ""}
      </button>
    );
  }

  return (
    <div id={`asm-${a.path}`} className={cn("flex flex-col gap-2 py-3.5 first:pt-0 last:pb-0 transition-opacity", hl === "dim" && "opacity-35")}>
      <div className="flex items-baseline justify-between gap-2">
        <span className={cn("text-xs font-medium", hl === "hl" ? "text-rust font-semibold" : "text-ink")} title={a.path}>
          {cleanLabel(a.label)}
          {(origin === "inferred" || origin === "asserted") && (
            <span className="ml-1.5 text-[10px] font-semibold text-rust uppercase">· {origin}</span>
          )}
        </span>
        {impact && <span className="shrink-0 font-mono text-[11px] font-medium text-rust">{impact}</span>}
      </div>

      <div className="flex items-center gap-1.5">
        <div className="min-w-0 flex-1">{control}</div>
        {a.sweepable && (
          <Button size="icon" variant={sweeping ? "active" : "ghost"} title={`Sweep ${cleanLabel(a.label)}`} onClick={onSweep}>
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
            title={`Assert ${cleanLabel(a.label)}`}
            trigger={
              <Button size="icon" variant="ghost" title="Override value">
                <ShieldAlert className="h-3.5 w-3.5" />
              </Button>
            }
          >
            <Input className="font-mono text-xs" placeholder="Value" value={aVal} onChange={(e) => setAVal(e.target.value)} />
            <Input className="text-xs" placeholder="Source citation" value={aSrc} onChange={(e) => setASrc(e.target.value)} />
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
