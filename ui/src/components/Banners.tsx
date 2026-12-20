import type { BranchAlt, FeasibilityFix, UnmodeledConstraint } from "../types";

export function BranchStrip({ alts, onSwitch }: { alts: BranchAlt[]; onSwitch: (a: BranchAlt) => void }) {
  if (alts.length < 2) return null;
  const active = alts.find((a) => a.active) ?? alts[0];
  return (
    <div className="branch">
      <span className="k">Showing</span>
      <span className="chip active" style={{ cursor: "default" }}>{active.label}</span>
      <span className="k" style={{ marginLeft: 6 }}>Switch to</span>
      {alts.filter((a) => a !== active).map((a) => (
        <button key={a.id} className="chip" onClick={() => onSwitch(a)}>{a.label}</button>
      ))}
    </div>
  );
}

export function RefusalBanner({
  reason, fixes, onFix,
}: {
  reason: string;
  fixes: Array<FeasibilityFix | string>;
  onFix: (f: FeasibilityFix | string) => void;
}) {
  return (
    <div className="banner bad" role="alert">
      <div className="grow">
        <span className="banner-title" style={{ color: "var(--bad)" }}>Physically infeasible</span>
        {reason}
        {fixes.length > 0 && (
          <div className="chips">
            {fixes.map((f, i) => {
              const label = typeof f === "string" ? f : f.label;
              return (
                <button key={i} className="chip fix" onClick={() => onFix(f)} title={typeof f === "string" ? undefined : f.description}>
                  {label}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export function UnmodeledBanner({
  items, onFix,
}: {
  items: Array<UnmodeledConstraint | string>;
  onFix: (fix: { label: string; patch?: Record<string, unknown>; prompt?: string }) => void;
}) {
  if (!items.length) return null;
  return (
    <div className="banner warn">
      <div className="grow">
        <span className="banner-title" style={{ color: "var(--warn)" }}>Not modeled</span>
        <span className="muted">Part of the request is outside what the model covers; results ignore it.</span>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
          {items.map((u, i) => {
            const text = typeof u === "string" ? u : u.message || u.label;
            const fixes = typeof u === "string" ? [] : u.fixes ?? [];
            return (
              <li key={i} style={{ marginBottom: 4 }}>
                {text}
                {fixes.length > 0 && (
                  <span className="chips" style={{ display: "inline-flex", marginLeft: 8, marginTop: 0 }}>
                    {fixes.map((f, j) => <button key={j} className="chip fix" onClick={() => onFix(f)}>{f.label}</button>)}
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="banner bad">
      <div className="grow"><span className="banner-title" style={{ color: "var(--bad)" }}>Error</span>{message}</div>
      {onRetry && <button className="btn sm" onClick={onRetry}>Retry</button>}
    </div>
  );
}
