import type { BranchAlt, FeasibilityFix, UnmodeledConstraint } from "../types";
import { Button, cn } from "./ui/primitives";

export function BranchStrip({ alts, onSwitch }: { alts: BranchAlt[]; onSwitch: (b: BranchAlt) => void }) {
  if (!alts.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Variants</span>
      {alts.map((b) => (
        <button
          key={b.id}
          type="button"
          onClick={() => onSwitch(b)}
          className={cn(
            "h-7 rounded-lg border-[1.5px] px-2.5 font-mono text-[10.5px] font-semibold uppercase transition",
            b.active
              ? "border-rust bg-rust-soft font-semibold text-rust"
              : "border-border bg-surface text-ink-muted hover:border-rust hover:text-rust",
          )}
        >
          {b.label}
        </button>
      ))}
    </div>
  );
}

export function RefusalBanner({ reason, fixes, onFix }: { reason: string; fixes: Array<FeasibilityFix | string>; onFix: (f: FeasibilityFix) => void }) {
  return (
    <div className="flex flex-col gap-2 rounded-2xl border border-bad/25 bg-bad-soft px-4 py-3.5 text-sm text-bad" role="alert">
      <div className="font-semibold">Physically infeasible configuration</div>
      <div className="text-xs leading-relaxed">{reason}</div>
      {fixes.length > 0 && (
        <div className="mt-1 flex flex-wrap gap-2">
          {fixes.map((f, i) => {
            const obj: FeasibilityFix = typeof f === "string" ? { label: f } : f;
            return <Button key={i} size="sm" onClick={() => onFix(obj)}>{obj.label}</Button>;
          })}
        </div>
      )}
    </div>
  );
}

export function UnmodeledBanner({ items, onFix }: { items: Array<UnmodeledConstraint | string>; onFix: (f: FeasibilityFix) => void }) {
  if (!items.length) return null;
  return (
    <div className="flex flex-col gap-2 rounded-2xl border border-warn/25 bg-warn-soft px-4 py-3.5 text-sm text-warn">
      <div className="font-semibold">Outside current model scope</div>
      {items.map((it, i) => {
        const text = typeof it === "string" ? it : `${it.label ? `${it.label}: ` : ""}${it.message ?? ""}`;
        const fixes = typeof it === "object" ? (it.fixes ?? []) : [];
        return (
          <div key={i} className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span>{text}</span>
            <div className="flex gap-1.5">
              {fixes.map((fx, j) => (
                <Button key={j} size="sm" onClick={() => onFix(fx)}>{fx.label}</Button>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-bad/25 bg-bad-soft px-4 py-3 text-xs text-bad" role="alert">
      <span>{message}</span>
      {onRetry && <Button size="sm" onClick={onRetry}>Retry</Button>}
    </div>
  );
}
