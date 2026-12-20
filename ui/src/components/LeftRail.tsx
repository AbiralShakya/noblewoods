import { useMemo, useState } from "react";
import { Activity, ShieldAlert, X } from "lucide-react";
import type { Assumption, PresetsResponse, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, formatValue } from "../config";
import { Badge, Button, Card, CardBody, CardHeader, CardTitle, Input, SegmentedControl, Select, UiPopover, cn } from "./ui/primitives";

interface Props {
  presets: PresetsResponse | null;
  baseHardware: string;
  baseModel: string;
  onBaseHardware: (id: string) => void;
  onBaseModel: (id: string) => void;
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

export function LeftRail(p: Props) {
  const [showAll, setShowAll] = useState(false);

  const assertable = useMemo(
    () => new Set(p.provenance.filter((r) => r.overridable_as_asserted).map((r) => r.path)),
    [p.provenance],
  );

  const sorted = useMemo(() => {
    const rank = (a: Assumption) => (p.highlight?.has(a.path) ? 10000 : 0) + Math.abs(a.impact_pct ?? 0);
    return [...p.assumptions].sort((a, b) => rank(b) - rank(a));
  }, [p.assumptions, p.highlight]);

  const visible = showAll || p.highlight ? sorted : sorted.slice(0, 5);

  return (
    <Card aria-label="Key assumptions">
      <CardHeader>
        <CardTitle>Knobs</CardTitle>
        <div className="flex-1" />
        {p.overrides.length > 0 && (
          <Button size="sm" variant="ghost" onClick={p.onClearOverrides}>
            Reset ({p.overrides.length})
          </Button>
        )}
      </CardHeader>

      <CardBody className="flex flex-col gap-3">
        {p.overrides.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {p.overrides.map((o) => (
              <span
                key={`${o.origin}:${o.path}`}
                className="inline-flex items-center gap-1.5 rounded-full border border-rust-border bg-rust-soft py-1 pr-1.5 pl-2.5 font-mono text-[11px] text-rust"
              >
                <span>{o.origin === "asserted" ? `asserted.${o.path}` : o.path}={formatValue(o.value)}</span>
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
          <div className="py-8 text-center text-xs text-ink-subtle">Evaluating sensitivity across knobs…</div>
        ) : (
          <div className="flex flex-col gap-2.5">
            {visible.map((a) => (
              <AssumptionRow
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
          <Button size="sm" variant="secondary" className="w-full" onClick={() => setShowAll((s) => !s)}>
            {showAll ? "Less" : `All ${sorted.length}`}
          </Button>
        )}
      </CardBody>
    </Card>
  );
}

function AssumptionRow({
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

  const originTone = origin === "inferred" ? "warn" : origin === "explicit" || origin === "clicked" || origin === "asserted" ? "rust" : "neutral";

  let control: JSX.Element;
  if (a.kind === "bool" || typeof a.value === "boolean") {
    control = (
      <SegmentedControl
        value={String(a.value)}
        onChange={(v) => onEdit(v === "true")}
        options={[{ id: "true", label: "On" }, { id: "false", label: "Off" }]}
      />
    );
  } else if (a.options && a.options.length > 0 && a.options.length <= 4) {
    control = (
      <SegmentedControl
        value={String(a.value)}
        onChange={(v) => onEdit(coerce(v, a.options![0]))}
        options={a.options.map((v) => ({ id: String(v), label: String(v) }))}
        className="flex-wrap"
      />
    );
  } else if (a.options && a.options.length > 4) {
    control = (
      <Select value={String(a.value)} onChange={(e) => onEdit(coerce(e.target.value, a.options![0]))} className="h-8 text-xs">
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
          className="h-8 font-mono text-xs"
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
        className="h-8 w-full rounded-xl border border-border bg-surface px-3 text-left font-mono text-xs text-ink transition hover:border-rust"
      >
        {formatValue(a.value)}{a.unit ? ` ${a.unit}` : ""}
      </button>
    );
  }

  return (
    <div
      id={`asm-${a.path}`}
      className={cn(
        "flex flex-col gap-2 rounded-xl border p-3 transition",
        hl === "hl"
          ? "border-rust bg-surface-tint"
          : hl === "dim"
            ? "border-border bg-surface-soft opacity-45"
            : "border-border bg-surface-soft hover:border-border-strong hover:bg-surface",
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-xs font-semibold text-ink" title={a.path}>{a.label.includes(".") ? a.label.split(".").slice(-1)[0].replace(/_/g, " ") : a.label}</span>
        <div className="flex flex-wrap items-center gap-1">
          {(origin === "inferred" || origin === "asserted") && <Badge tone={originTone}>{origin}</Badge>}
          {a.impact_label && <Badge tone="rust" className="font-mono">{a.impact_label.replace(/\s*\(fixed plan\)/i, "").replace(/^[^:]+:\s*/, "")}</Badge>}
        </div>
      </div>

            <div className="flex items-center gap-1.5">
        <div className="min-w-0 flex-1">{control}</div>
        {a.sweepable && (
          <Button
            size="icon"
            variant={sweeping ? "active" : "default"}
            title={`Sweep ${a.label}`}
            onClick={onSweep}
          >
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
            title={`Assert ${a.label}`}
            trigger={
              <Button size="icon" title="Override as asserted value">
                <ShieldAlert className="h-3.5 w-3.5" />
              </Button>
            }
          >
            <Input className="font-mono text-xs" placeholder="Value" value={aVal} onChange={(e) => setAVal(e.target.value)} />
            <Input className="text-xs" placeholder="Source citation (e.g. datasheet p.4)" value={aSrc} onChange={(e) => setASrc(e.target.value)} />
            <div className="flex justify-end gap-1.5">
              <Button size="sm" variant="ghost" onClick={() => setAssertOpen(false)}>Cancel</Button>
              <Button
                size="sm"
                variant="primary"
                onClick={() => {
                  onAssert(coerce(aVal, a.value), aSrc.trim() || "user asserted");
                  setAssertOpen(false);
                }}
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
