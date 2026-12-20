import { useMemo, useState } from "react";
import type { Assumption, PresetsResponse, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, formatValue } from "../config";
import { IconAssert, IconClose, IconSweep } from "../icons";
import { Popover } from "./Popover";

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
    const rank = (a: Assumption) => {
      const hl = p.highlight?.has(a.path) ? 10000 : 0;
      return hl + Math.abs(a.impact_pct ?? 0);
    };
    return [...p.assumptions].sort((a, b) => rank(b) - rank(a));
  }, [p.assumptions, p.highlight]);

  const visible = showAll || p.highlight ? sorted : sorted.slice(0, 5);

  return (
    <section className="card" aria-label="Assumptions and knobs">
      <div className="card-head">
        <span className="card-title">Key Assumptions</span>
        <span className="card-sub">Ranked by impact</span>
        <span className="spacer" />
        {p.overrides.length > 0 && (
          <button type="button" className="btn sm ghost" onClick={p.onClearOverrides}>
            Reset ({p.overrides.length})
          </button>
        )}
      </div>

      <div className="card-body">
        {p.overrides.length > 0 && (
          <div className="ovr-list">
            {p.overrides.map((o) => (
              <span key={`${o.origin}:${o.path}`} className="ovr-chip" title={o.source ? `Source: ${o.source}` : undefined}>
                <span>{o.origin === "asserted" ? `asserted.${o.path}` : o.path}={formatValue(o.value)}</span>
                <button type="button" aria-label={`Remove ${o.path}`} onClick={() => p.onRemoveOverride(o.path, o.origin)}>
                  <IconClose />
                </button>
              </span>
            ))}
          </div>
        )}

        {sorted.length === 0 ? (
          <div className="empty">Evaluating sensitivity across design knobs…</div>
        ) : (
          <div className="asm-list">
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
          <button
            type="button"
            className="btn sm"
            style={{ width: "100%", marginTop: 14 }}
            onClick={() => setShowAll((s) => !s)}
          >
            {showAll ? "Show top 5 assumptions" : `Show all ${sorted.length} knobs`}
          </button>
        )}
      </div>
    </section>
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

  let control: JSX.Element;
  if (a.kind === "bool" || typeof a.value === "boolean") {
    control = (
      <div className="seg-ctrl">
        {[true, false].map((b) => (
          <button key={String(b)} type="button" className={a.value === b ? "on" : ""} onClick={() => onEdit(b)}>
            {b ? "On" : "Off"}
          </button>
        ))}
      </div>
    );
  } else if (a.options && a.options.length > 0 && a.options.length <= 5) {
    control = (
      <div className="seg-ctrl" style={{ flexWrap: "wrap" }}>
        {a.options.map((v) => (
          <button key={String(v)} type="button" className={a.value === v ? "on" : ""} onClick={() => onEdit(v)}>
            {String(v)}
          </button>
        ))}
      </div>
    );
  } else if (a.options && a.options.length > 5) {
    control = (
      <select className="select" value={String(a.value)} onChange={(e) => onEdit(coerce(e.target.value, a.options![0]))}>
        {a.options.map((v) => (
          <option key={String(v)} value={String(v)}>{String(v)}</option>
        ))}
      </select>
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
        <input
          className="input mono"
          autoFocus
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => setEditing(false)}
          onKeyDown={(e) => e.key === "Escape" && setEditing(false)}
        />
      </form>
    );
  } else {
    control = (
      <button type="button" className="value-btn" onClick={() => { setDraft(formatValue(a.value)); setEditing(true); }}>
        {formatValue(a.value)}{a.unit ? ` ${a.unit}` : ""}
      </button>
    );
  }

  return (
    <div className={`asm-card ${hl}`} id={`asm-${a.path}`}>
      <div className="asm-top">
        <span className="asm-label">{a.label}</span>
        <div className="row" style={{ gap: 6 }}>
          <span className={`pill ${origin}`}>{origin}</span>
          {a.impact_label && <span className="impact-badge">{a.impact_label}</span>}
        </div>
      </div>
      <div className="asm-path">{a.path}</div>
      <div className="asm-ctrl" style={{ position: "relative" }}>
        <div className="grow">{control}</div>
        {a.sweepable && (
          <button type="button" className={`icon-btn ${sweeping ? "on" : ""}`} title={`Sweep ${a.label}`} onClick={onSweep}>
            <IconSweep />
          </button>
        )}
        {canAssert && (
          <button
            type="button"
            className="icon-btn"
            title="Override as asserted value"
            onClick={() => { setAVal(formatValue(a.value)); setASrc(""); setAssertOpen((o) => !o); }}
          >
            <IconAssert />
          </button>
        )}
        {assertOpen && (
          <Popover onClose={() => setAssertOpen(false)} title={`Assert ${a.label}`}>
            <input className="input mono" placeholder="Value" value={aVal} onChange={(e) => setAVal(e.target.value)} />
            <input className="input" placeholder="Source citation (e.g. datasheet p.4)" value={aSrc} onChange={(e) => setASrc(e.target.value)} />
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="btn sm ghost" onClick={() => setAssertOpen(false)}>Cancel</button>
              <button
                type="button"
                className="btn sm primary"
                onClick={() => {
                  onAssert(coerce(aVal, a.value), aSrc.trim() || "user asserted");
                  setAssertOpen(false);
                }}
              >
                Apply
              </button>
            </div>
          </Popover>
        )}
      </div>
    </div>
  );
}
