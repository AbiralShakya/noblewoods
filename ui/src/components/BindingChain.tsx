import { useState } from "react";
import type { BindingSegment } from "../types";
import { catColor, knobTag } from "../util";
import { fmtNum } from "../config";
import { KnobPopover } from "./Popover";

interface Props {
  chain: BindingSegment[];
  selected: string | null;
  onSelect: (id: string | null) => void;
  assumptionPaths: Set<string>;
  readValue: (path: string) => unknown;
  onSetKnob: (path: string, value: unknown) => void;
  onFocusAssumption: (path: string) => void;
}

export function BindingChain({ chain, selected, onSelect, assumptionPaths, readValue, onSetKnob, onFocusAssumption }: Props) {
  const [editing, setEditing] = useState<string | null>(null);
  if (!chain.length) return null;
  const total = chain.reduce((s, c) => s + Math.max(0, c.share_pct), 0) || 1;
  const sel = chain.find((c) => c.id === selected) ?? null;
  const totalMs = chain.reduce((s, c) => s + (c.time_ms ?? 0), 0);
  const top = [...chain].sort((a, b) => b.share_pct - a.share_pct)[0];
  return (
    <div className="panel">
      <div className="panel-head">
        <span className="panel-title">Binding chain</span>
        <span className="faint" style={{ fontSize: 12 }}>
          {top && <>Bound by <b style={{ color: "var(--text)", fontWeight: 500 }}>{top.label}</b> ({fmtNum(top.share_pct)}% of step)</>}
          {totalMs > 0 && <> · step {fmtNum(totalMs)} ms</>}
        </span>
        <span className="spacer" />
        {selected && <button className="btn sm ghost" onClick={() => onSelect(null)}>Clear filter</button>}
      </div>
      <div className="panel-body">
        <div className="chain" role="list">
          {chain.map((c) => {
            const w = (Math.max(0, c.share_pct) / total) * 100;
            return (
              <button
                key={c.id}
                role="listitem"
                className={`chain-seg ${selected && selected !== c.id ? "dim" : ""} ${selected === c.id ? "sel" : ""}`}
                style={{ flexGrow: w, flexBasis: 0, background: catColor(c.category) }}
                onClick={() => onSelect(selected === c.id ? null : c.id)}
                title={`${c.label} — ${fmtNum(c.share_pct)}%${c.time_ms != null ? ` · ${fmtNum(c.time_ms)} ms` : ""}. Click to show the knobs that control it.`}
              >
                {w > 9 && <span>{c.label} {fmtNum(c.share_pct)}%</span>}
              </button>
            );
          })}
        </div>
        <div className="chain-legend">
          {chain.map((c) => (
            <button key={c.id} className={selected === c.id ? "sel" : ""} onClick={() => onSelect(selected === c.id ? null : c.id)}>
              <span className="swatch" style={{ background: catColor(c.category) }} />
              {c.label}
              <span className="mono faint">{fmtNum(c.share_pct)}%{c.time_ms != null ? ` · ${fmtNum(c.time_ms)} ms` : ""}</span>
            </button>
          ))}
        </div>
        {sel && (
          <div className="knob-list">
            <span className="faint" style={{ fontSize: 11.5, marginRight: 4 }}>Knobs controlling <b style={{ color: "var(--text)", fontWeight: 500 }}>{sel.label}</b>:</span>
            {(sel.related_knobs ?? []).length === 0 && <span className="faint" style={{ fontSize: 11.5 }}>none reported</span>}
            {(sel.related_knobs ?? []).map((k) => (
              <span key={k} style={{ position: "relative" }}>
                <button
                  className={`knob ${knobTag(k)}`}
                  title={assumptionPaths.has(k) ? "Jump to this assumption" : "Set this knob"}
                  onClick={() => (assumptionPaths.has(k) ? onFocusAssumption(k) : setEditing(k))}
                >
                  {k}
                </button>
                {editing === k && (
                  <KnobPopover
                    path={k}
                    current={readValue(k)}
                    onSet={(v) => onSetKnob(k, v)}
                    onClose={() => setEditing(null)}
                    style={{ top: 26, left: 0 }}
                  />
                )}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
