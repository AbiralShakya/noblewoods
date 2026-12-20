import type { BindingSegment } from "../types";
import { fmtNum } from "../config";
import { catColor } from "../util";

interface Props {
  chain: BindingSegment[];
  selected: string | null;
  onSelect: (id: string | null) => void;
  assumptionPaths: Set<string>;
  readValue: (path: string) => unknown;
  onSetKnob: (path: string, value: unknown) => void;
  onFocusAssumption: (path: string) => void;
}

export function BindingChain({ chain, selected, onSelect, assumptionPaths, onFocusAssumption }: Props) {
  if (!chain.length) return null;

  // Keep the top 5 meaningful segments (>= 1%) and group tiny tail operations into "Other"
  const sorted = [...chain].sort((a, b) => b.share_pct - a.share_pct);
  const major: BindingSegment[] = [];
  let tailShare = 0;
  let tailMs = 0;
  const tailKnobs = new Set<string>();
  for (const s of sorted) {
    if (major.length < 5 && s.share_pct >= 1.0) {
      major.push(s);
    } else {
      tailShare += s.share_pct;
      tailMs += s.time_ms ?? 0;
      (s.related_knobs ?? []).forEach((k) => tailKnobs.add(k));
    }
  }
  if (tailShare > 0.1) {
    major.push({
      id: "__other",
      label: "Other operations",
      share_pct: Number(tailShare.toFixed(1)),
      time_ms: tailMs,
      category: "other",
      related_knobs: Array.from(tailKnobs),
    });
  }

  const top = major[0];
  const totalMs = chain.reduce((acc, c) => acc + (c.time_ms ?? 0), 0);
  const sel = major.find((c) => c.id === selected) ?? null;

  return (
    <section className="card">
      <div className="card-head">
        <span className="card-title">Binding Chain</span>
        <span className="card-sub">
          Bound by <strong style={{ color: "var(--accent)" }}>{top.label}</strong> ({fmtNum(top.share_pct, 1)}%)
          {totalMs > 0 ? ` · ${fmtNum(totalMs, 1)} ms step` : ""}
        </span>
        <span className="spacer" />
        {selected && (
          <button className="btn sm ghost" onClick={() => onSelect(null)}>Clear filter</button>
        )}
      </div>

      <div className="card-body">
        <div className="chain-bar" role="group" aria-label="Step time breakdown">
          {major.map((seg) => {
            const isSel = selected === seg.id;
            const isDim = selected !== null && !isSel;
            return (
              <button
                key={seg.id}
                type="button"
                className={`chain-seg ${isSel ? "sel" : ""} ${isDim ? "dim" : ""}`}
                style={{ flexGrow: Math.max(seg.share_pct, 3), flexBasis: 0, background: catColor(seg.category) }}
                title={`${seg.label}: ${fmtNum(seg.share_pct, 1)}%${seg.time_ms ? ` (${fmtNum(seg.time_ms, 2)} ms)` : ""}`}
                onClick={() => onSelect(isSel ? null : seg.id)}
              >
                {seg.share_pct >= 12 ? `${seg.label} ${fmtNum(seg.share_pct, 0)}%` : ""}
              </button>
            );
          })}
        </div>

        <div className="chain-legend">
          {major.map((seg) => (
            <button
              key={seg.id}
              type="button"
              className="chain-item"
              style={{ fontWeight: selected === seg.id ? 600 : 400, color: selected === seg.id ? "var(--accent)" : undefined }}
              onClick={() => onSelect(selected === seg.id ? null : seg.id)}
            >
              <span className="chain-dot" style={{ background: catColor(seg.category) }} />
              <span>{seg.label}</span>
              <span className="mono faint">{fmtNum(seg.share_pct, 1)}%</span>
              {seg.time_ms != null && seg.time_ms > 0 && (
                <span className="mono faint">· {fmtNum(seg.time_ms, 2)} ms</span>
              )}
            </button>
          ))}
        </div>

        {sel && (sel.related_knobs?.length ?? 0) > 0 && (
          <div className="chain-knobs">
            <span className="kpi-label">Knobs for {sel.label}:</span>
            {sel.related_knobs!.map((k) => (
              <button
                key={k}
                type="button"
                className="starter-chip"
                style={{ padding: "4px 10px", fontSize: 11.5 }}
                onClick={() => assumptionPaths.has(k) && onFocusAssumption(k)}
              >
                <span className="mono">{k}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
