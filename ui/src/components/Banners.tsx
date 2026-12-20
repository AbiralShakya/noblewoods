import type { BranchAlt, FeasibilityFix, StarterScene, UnmodeledConstraint } from "../types";

export function StarterChips({ scenes, active, onScene }: { scenes: StarterScene[]; active: string | null; onScene: (s: StarterScene) => void }) {
  if (!scenes.length) return null;
  return (
    <div className="starters">
      {scenes.map((s) => (
        <button key={s.id} type="button" className={`starter-chip ${active === s.id ? "active" : ""}`} onClick={() => onScene(s)}>
          {s.title}
        </button>
      ))}
    </div>
  );
}

export function BranchStrip({ alts, onSwitch }: { alts: BranchAlt[]; onSwitch: (b: BranchAlt) => void }) {
  if (!alts.length) return null;
  return (
    <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
      <span className="kpi-label">Architecture variants:</span>
      {alts.map((b) => (
        <button key={b.id} type="button" className={`starter-chip ${b.active ? "active" : ""}`} onClick={() => onSwitch(b)}>
          {b.label}
        </button>
      ))}
    </div>
  );
}

export function RefusalBanner({ reason, fixes, onFix }: { reason: string; fixes: Array<FeasibilityFix | string>; onFix: (f: FeasibilityFix) => void }) {
  return (
    <div className="banner bad" role="alert">
      <strong>Physically infeasible configuration</strong>
      <div>{reason}</div>
      {fixes.length > 0 && (
        <div className="row" style={{ flexWrap: "wrap", marginTop: 4 }}>
          {fixes.map((f, i) => {
            const obj: FeasibilityFix = typeof f === "string" ? { label: f } : f;
            return <button key={i} type="button" className="btn sm" onClick={() => onFix(obj)}>{obj.label}</button>;
          })}
        </div>
      )}
    </div>
  );
}

export function UnmodeledBanner({ items, onFix }: { items: Array<UnmodeledConstraint | string>; onFix: (f: FeasibilityFix) => void }) {
  if (!items.length) return null;
  return (
    <div className="banner warn">
      <strong>Outside current model scope</strong>
      {items.map((it, i) => {
        const text = typeof it === "string" ? it : `${it.label ? it.label + ": " : ""}${it.message ?? ""}`;
        const fixes = typeof it === "object" ? (it.fixes ?? []) : [];
        return (
          <div key={i} className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <span>{text}</span>
            {fixes.map((fx, j) => (
              <button key={j} type="button" className="btn sm" onClick={() => onFix(fx)}>{fx.label}</button>
            ))}
          </div>
        );
      })}
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="banner bad" role="alert">
      <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
        <span>{message}</span>
        {onRetry && <button type="button" className="btn sm" onClick={onRetry}>Retry</button>}
      </div>
    </div>
  );
}
