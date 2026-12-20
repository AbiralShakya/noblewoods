import { useMemo, useState } from "react";
import type { Assumption, PresetsResponse, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, formatValue } from "../config";
import { IconAssert, IconSweep, IconX } from "../icons";
import { AssertPopover } from "./Popover";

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

const ORIGIN_HELP: Record<string, string> = {
  inferred: "Filled in by the prompt compiler — check it",
  explicit: "Stated in your prompt",
  preset: "From the base hardware or scene preset",
  clicked: "Set by you in the workbench",
  asserted: "User-asserted constant replacing a derived value",
};

function Origin({ o }: { o: string }) {
  return <span className={`pill ${o}`} title={ORIGIN_HELP[o] ?? o}>{o}</span>;
}

export function LeftRail(p: Props) {
  const hw = p.presets?.hardware_presets ?? [];
  const local = (p.presets?.local_presets ?? []).filter((l) => l.kind === "hardware");
  const groups = useMemo(() => {
    const g = new Map<string, typeof hw>();
    for (const h of hw) {
      const k = h.category ?? "other";
      g.set(k, [...(g.get(k) ?? []), h]);
    }
    return [...g.entries()];
  }, [hw]);
  const known = hw.some((h) => h.id === p.baseHardware) || local.some((l) => l.id === p.baseHardware);
  const summary = hw.find((h) => h.id === p.baseHardware)?.summary;

  const sorted = useMemo(
    () => [...p.assumptions].sort((a, b) => Math.abs(b.impact_pct ?? 0) - Math.abs(a.impact_pct ?? 0)),
    [p.assumptions],
  );
  const maxImpact = Math.max(1, ...sorted.map((a) => Math.abs(a.impact_pct ?? 0)));
  const assertable = useMemo(() => {
    const s = new Set<string>();
    for (const r of p.provenance) if (r.overridable_as_asserted) s.add(r.path);
    return s;
  }, [p.provenance]);

  return (
    <aside className="rail">
      <div className="section">
        <div className="section-title">Base hardware</div>
        <select className="select" value={known ? p.baseHardware : "__custom"} onChange={(e) => p.onBaseHardware(e.target.value)}>
          {!known && <option value="__custom">{p.baseHardware ? `${p.baseHardware} (inline)` : "Inline hardware"}</option>}
          {groups.map(([cat, items]) => (
            <optgroup key={cat} label={catLabel(cat)}>
              {items.map((h) => <option key={h.id} value={h.id}>{h.name}</option>)}
            </optgroup>
          ))}
          {local.length > 0 && (
            <optgroup label="Local presets">
              {local.map((l) => <option key={l.id} value={l.id}>{l.name}</option>)}
            </optgroup>
          )}
        </select>
        {summary && <div className="faint" style={{ fontSize: 11.5, marginTop: 6 }}>{summary}</div>}
        {(p.presets?.models.length ?? 0) > 0 && (
          <>
            <div className="section-title" style={{ marginTop: 12 }}>Model</div>
            <select className="select" value={p.presets!.models.some((m) => m.id === p.baseModel || m.path === p.baseModel) ? p.presets!.models.find((m) => m.id === p.baseModel || m.path === p.baseModel)!.id : "__custom"} onChange={(e) => p.onBaseModel(e.target.value)}>
              {!p.presets!.models.some((m) => m.id === p.baseModel || m.path === p.baseModel) && <option value="__custom">{p.baseModel || "Custom workload"}</option>}
              {p.presets!.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}{m.params_b ? ` · ${m.params_b}B` : ""}{m.is_moe ? " · MoE" : ""}
                </option>
              ))}
            </select>
          </>
        )}
      </div>

      <div className="section">
        <div className="section-title">
          <span>Active overrides <span className="count">{p.overrides.length}</span></span>
          {p.overrides.length > 0 && <button className="btn sm ghost" onClick={p.onClearOverrides}>Reset</button>}
        </div>
        {p.overrides.length === 0 ? (
          <div className="faint" style={{ fontSize: 12 }}>None — edit an assumption or knob to override the base.</div>
        ) : (
          p.overrides.map((o) => (
            <div key={`${o.origin}:${o.path}`} className={`ovr ${o.origin === "asserted" ? "asserted" : ""}`} title={o.source ? `Source: ${o.source}` : undefined}>
              <span className="plus">+</span>
              <span className="path">{o.origin === "asserted" ? `asserted.${o.path}` : o.path}</span>
              <span className="val">{formatValue(o.value)}</span>
              <button className="icon-btn" style={{ width: 20, height: 20 }} title="Remove override" onClick={() => p.onRemoveOverride(o.path, o.origin)}>
                <IconX size={12} />
              </button>
            </div>
          ))
        )}
      </div>

      <div className="section" style={{ borderBottom: 0 }}>
        <div className="section-title">
          <span>Assumptions <span className="count">{sorted.length}</span></span>
          <span className="count">by sensitivity</span>
        </div>
        {sorted.length === 0 && <div className="faint" style={{ fontSize: 12 }}>Assumptions appear after the first evaluation.</div>}
        {sorted.map((a) => (
          <AssumptionRow
            key={a.path}
            a={a}
            origin={(p.overrides.find((o) => o.path === a.path)?.origin) ?? p.fieldOrigins[a.path] ?? a.origin ?? "preset"}
            frac={Math.abs(a.impact_pct ?? 0) / maxImpact}
            hl={p.highlight ? (p.highlight.has(a.path) ? "hl" : "dim") : ""}
            onEdit={(v) => p.onEdit(a.path, v)}
            onSweep={() => p.onSweep(a)}
            canAssert={assertable.has(a.path) || /estimat|default|derived/i.test(a.provenance ?? "")}
            onAssert={(v, s) => p.onAssert(a.path, v, s)}
            sweeping={p.sweepParam === a.path}
          />
        ))}
      </div>
    </aside>
  );
}

function catLabel(c: string) {
  const m: Record<string, string> = { fabric: "Design fabrics", real: "Shipping parts", reference: "Reference", other: "Other" };
  return m[c] ?? c.charAt(0).toUpperCase() + c.slice(1);
}

function AssumptionRow({
  a, origin, frac, hl, onEdit, onSweep, canAssert, onAssert, sweeping,
}: {
  a: Assumption;
  origin: string;
  frac: number;
  hl: string;
  onEdit: (v: unknown) => void;
  onSweep: () => void;
  canAssert: boolean;
  onAssert: (v: unknown, src: string) => void;
  sweeping: boolean;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [asserting, setAsserting] = useState(false);
  const opts = a.options ?? [];
  const isBool = a.kind === "bool" || typeof a.value === "boolean";
  const shortEnum = opts.length > 0 && opts.length <= 7 && opts.every((o) => String(o).length <= 6);
  const hi = (a.impact_pct ?? 0) >= 50;

  let control: React.ReactNode;
  if (isBool) {
    control = (
      <div className="seg">
        {[true, false].map((v) => (
          <button key={String(v)} className={a.value === v ? "on" : ""} onClick={() => onEdit(v)}>{String(v)}</button>
        ))}
      </div>
    );
  } else if (opts.length && shortEnum) {
    control = (
      <div className="seg">
        {opts.map((o) => (
          <button key={String(o)} className={String(a.value) === String(o) ? "on" : ""} onClick={() => onEdit(o)}>{String(o)}</button>
        ))}
      </div>
    );
  } else if (opts.length) {
    control = (
      <select className="select grow" value={String(a.value)} onChange={(e) => onEdit(opts.find((o) => String(o) === e.target.value) ?? e.target.value)}>
        {!opts.some((o) => String(o) === String(a.value)) && <option value={String(a.value)}>{formatValue(a.value)}</option>}
        {opts.map((o) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
      </select>
    );
  } else if (editing) {
    control = (
      <form
        className="grow"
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
      <button className="value-btn" title="Click to edit" onClick={() => { setDraft(formatValue(a.value)); setEditing(true); }}>
        {formatValue(a.value)}{a.unit ? ` ${a.unit}` : ""}
      </button>
    );
  }

  return (
    <div className={`asm ${hl}`} id={`asm-${a.path}`}>
      <div className="asm-top">
        <span className="asm-label" title={a.label}>{a.label}</span>
        <Origin o={origin} />
        {a.impact_label && <span className={`impact ${hi ? "hi" : ""}`} title="Change in the headline across this knob's plausible range">{a.impact_label}</span>}
      </div>
      <div className="asm-path" title={a.provenance ? `${a.path} · ${a.provenance}` : a.path}>{a.path}</div>
      <div className="asm-ctrl" style={{ position: "relative" }}>
        <div className="grow" style={{ display: "flex", minWidth: 0, overflowX: "auto" }}>{control}</div>
        {a.sweepable && (
          <button className={`icon-btn ${sweeping ? "on" : ""}`} title={`Sweep ${a.label}`} onClick={onSweep}>
            <IconSweep />
          </button>
        )}
        {canAssert && (
          <button className="icon-btn" title="Override this estimate as an asserted value" onClick={() => setAsserting(true)}>
            <IconAssert />
          </button>
        )}
        {asserting && (
          <AssertPopover
            path={a.path}
            label={a.label}
            current={a.value}
            onAssert={onAssert}
            onClose={() => setAsserting(false)}
            style={{ top: 30, right: 0 }}
          />
        )}
      </div>
      <div className="impact-bar"><div style={{ width: `${Math.max(2, frac * 100)}%` }} /></div>
    </div>
  );
}
