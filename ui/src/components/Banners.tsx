import type { BranchAlt, FeasibilityFix, UnmodeledConstraint } from "../types";
import { Button, cn } from "./ui/primitives";

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)} KB`;
  return `${Math.round(n)} B`;
}

function cleanReason(raw: string): string {
  const capMatch = raw.match(/fits in no memory level of '([^']+)'/i);
  if (capMatch) {
    const extMatch = raw.match(/names ([0-9.e+]+) B of tensor extents per rank/i);
    const needed = extMatch ? ` (${fmtBytes(Number(extMatch[1]))} per chip)` : "";
    const hw = capMatch[1].replace(/^fabric_/, "").replace(/_/g, " ");
    return `Workload memory footprint${needed} exceeds available capacity on ${hw}. Increase tensor parallelism, shorten context, or use a higher-capacity memory architecture.`;
  }
  return raw
    .replace(/\s*\(set [^)]+--set [^)]+\)/gi, "")
    .replace(/\s*--set\s+\S+/g, "")
    .replace(/missing random-read parameters:\s*random_access_efficiency/gi, "this hardware datasheet does not yet characterize random-read memory efficiency for LLM embedding gathers")
    .replace(/pipeline stage \d+:\s*/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function BranchStrip({ alts, onSwitch }: { alts: BranchAlt[]; onSwitch: (b: BranchAlt) => void }) {
  if (!alts.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="text-[11px] font-medium text-ink-subtle">Variants:</span>
      {alts.map((b) => (
        <button
          key={b.id}
          type="button"
          onClick={() => onSwitch(b)}
          className={cn(
            "h-6 rounded-[2px] border px-2 text-[11px] font-medium transition-colors",
            b.active
              ? "border-rust bg-rust text-white"
              : "border-border-strong bg-surface text-ink hover:border-rust hover:text-rust",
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
    <div className="flex flex-col gap-2 rounded-[3px] border border-bad/40 border-l-[3px] border-l-bad bg-bad-soft px-3.5 py-2.5 text-ink" role="alert">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11.5px] font-semibold text-bad">Configuration Constraint</span>
      </div>
      <div className="text-xs leading-relaxed text-ink">{cleanReason(reason)}</div>
      {fixes.length > 0 && (
        <div className="mt-0.5 flex flex-wrap gap-1.5">
          {fixes.map((f, i) => {
            const obj: FeasibilityFix = typeof f === "string" ? { label: f } : f;
            return <Button key={i} size="sm" variant="default" onClick={() => onFix(obj)}>{obj.label}</Button>;
          })}
        </div>
      )}
    </div>
  );
}

export function UnmodeledBanner({ items, onFix }: { items: Array<UnmodeledConstraint | string>; onFix: (f: FeasibilityFix) => void }) {
  if (!items.length) return null;
  return (
    <div className="flex flex-col gap-1.5 rounded-[3px] border border-warn/40 border-l-[3px] border-l-warn bg-warn-soft px-3.5 py-2.5 text-ink">
      <div className="text-[11.5px] font-semibold text-warn">Outside Current Model Scope</div>
      {items.map((it, i) => {
        const text = typeof it === "string" ? it : `${it.label ? `${it.label}: ` : ""}${it.message ?? ""}`;
        const fixes = typeof it === "object" ? (it.fixes ?? []) : [];
        return (
          <div key={i} className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-muted">
            <span>{cleanReason(text)}</span>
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
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-[3px] border border-bad/40 border-l-[3px] border-l-bad bg-bad-soft px-3.5 py-2 text-xs text-bad" role="alert">
      <span>{cleanReason(message)}</span>
      {onRetry && <Button size="sm" onClick={onRetry}>Retry</Button>}
    </div>
  );
}
