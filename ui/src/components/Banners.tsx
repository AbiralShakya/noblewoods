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
    <div className="flex flex-wrap items-center gap-2">
      <span className="font-mono text-[10px] font-bold tracking-wider text-ink-subtle uppercase">Variants</span>
      {alts.map((b) => (
        <button
          key={b.id}
          type="button"
          onClick={() => onSwitch(b)}
          className={cn(
            "h-7 rounded-lg border-[1.5px] px-2.5 font-mono text-[10.5px] font-semibold uppercase transition",
            b.active
              ? "border-ink bg-rust text-[#FAF7F2] shadow-[1.5px_1.5px_0_#1F1A17]"
              : "border-ink bg-surface text-ink shadow-[1.5px_1.5px_0_#E4DACB] hover:border-rust hover:text-rust",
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
    <div className="flex flex-col gap-2.5 rounded-xl border-[1.5px] border-ink bg-bad-soft px-4 py-3.5 text-ink shadow-[3px_3px_0_#E4DACB]" role="alert">
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-bad">Configuration Constraint</span>
      </div>
      <div className="font-mono text-xs leading-relaxed text-ink-muted">{cleanReason(reason)}</div>
      {fixes.length > 0 && (
        <div className="mt-0.5 flex flex-wrap gap-2">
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
    <div className="flex flex-col gap-2 rounded-xl border-[1.5px] border-ink bg-warn-soft px-4 py-3.5 text-ink shadow-[3px_3px_0_#E4DACB]">
      <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-warn">Outside Current Model Scope</div>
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
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border-[1.5px] border-ink bg-bad-soft px-4 py-3 font-mono text-xs text-bad shadow-[3px_3px_0_#E4DACB]" role="alert">
      <span>{cleanReason(message)}</span>
      {onRetry && <Button size="sm" onClick={onRetry}>Retry</Button>}
    </div>
  );
}
