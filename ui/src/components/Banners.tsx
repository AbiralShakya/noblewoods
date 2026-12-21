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
    return `Workload memory footprint${needed} exceeds available capacity on ${hw}.`;
  }
  return raw
    .replace(/\s*\(set [^)]+--set [^)]+\)/gi, "")
    .replace(/\s*--set\s+\S+/g, "")
    .replace(/missing random-read parameters:\s*random_access_efficiency/gi, "datasheet does not characterize random-read memory efficiency")
    .replace(/pipeline stage \d+:\s*/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function BranchStrip({ alts, onSwitch }: { alts: BranchAlt[]; onSwitch: (b: BranchAlt) => void }) {
  if (!alts.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-1 text-[11px]">
      <span className="font-semibold text-ink-muted">Variants:</span>
      {alts.map((b) => (
        <button
          key={b.id}
          type="button"
          onClick={() => onSwitch(b)}
          className={cn(
            "h-5 border px-2 text-[10.5px]",
            b.active ? "border-rust bg-rust text-white" : "border-border-strong bg-white text-ink hover:border-rust hover:text-rust",
          )}
        >
          {b.label}
        </button>
      ))}
    </div>
  );
}

/** Vivado-style DRC Violation message strip. */
export function RefusalBanner({ reason, fixes, onFix }: { reason: string; fixes: Array<FeasibilityFix | string>; onFix: (f: FeasibilityFix) => void }) {
  return (
    <div className="flex flex-col gap-1.5 border border-bad/40 bg-bad-soft px-2.5 py-2 text-[11.5px] text-ink" role="alert">
      <div className="flex items-start gap-2">
        <span className="shrink-0 bg-bad px-1 py-0 font-mono text-[10px] font-bold text-white">DRC ERROR</span>
        <span className="leading-snug text-ink">{cleanReason(reason)}</span>
      </div>
      {fixes.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pl-[74px]">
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
    <div className="flex flex-col gap-1 border border-warn/40 bg-warn-soft px-2.5 py-1.5 text-[11.5px] text-ink">
      {items.map((it, i) => {
        const text = typeof it === "string" ? it : `${it.label ? `${it.label}: ` : ""}${it.message ?? ""}`;
        const fixes = typeof it === "object" ? (it.fixes ?? []) : [];
        return (
          <div key={i} className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="shrink-0 bg-warn px-1 py-0 font-mono text-[10px] font-bold text-white">WARN</span>
              <span>{cleanReason(text)}</span>
            </div>
            <div className="flex gap-1">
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
    <div className="flex items-center justify-between gap-2 border border-bad/40 bg-bad-soft px-2.5 py-1.5 text-[11.5px] text-bad" role="alert">
      <div className="flex items-center gap-2">
        <span className="shrink-0 bg-bad px-1 py-0 font-mono text-[10px] font-bold text-white">ERROR</span>
        <span>{cleanReason(message)}</span>
      </div>
      {onRetry && <Button size="sm" onClick={onRetry}>Retry</Button>}
    </div>
  );
}
