import type { ReactNode } from "react";
import { AlertCircle, AlertTriangle, Info } from "lucide-react";
import type { BranchAlt, FeasibilityFix, UnmodeledConstraint } from "../types";
import { Button, cn } from "./ui/primitives";

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)} KB`;
  return `${Math.round(n)} B`;
}

/** A figure is missing from the chip's description. That says nothing about whether the chip could run the workload. */
const DATA_GAP = /from memory level '([^']+)'.*missing random-read parameters:\s*(.+)/i;
export const isDataGap = (reason?: string | null) => DATA_GAP.test(reason ?? "");

export function cleanReason(raw: string): string {
  const gap = raw.match(DATA_GAP);
  if (gap) return `This chip's description does not say how fast its '${gap[1]}' memory serves random reads, which the workload needs. Missing: ${gap[2].trim()}`;
  if (/fits in no memory level/i.test(raw)) {
    const extMatch = raw.match(/names ([0-9.e+]+) B of tensor extents per rank/i);
    const needed = extMatch ? ` (${fmtBytes(Number(extMatch[1]))} per chip)` : "";
    return `The workload's memory footprint${needed} exceeds this design's capacity.`;
  }
  return raw
    .replace(/\s*\(set [^)]+--set [^)]+\)/gi, "")
    .replace(/\s*--set\s+\S+/g, "")
    .replace(/(?<![\w/.:])(?:[A-Za-z]:)?(?:[\\/][\w.~+@-]+){2,}[\\/]?/g, (path) => path.split(/[\\/]/).filter(Boolean).pop() ?? "")
    .replace(/pipeline stage \d+:\s*/gi, "")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[a-z]+(?=\s)/, (word) => word.charAt(0).toUpperCase() + word.slice(1));
}

type Tone = "danger" | "warn" | "info";

/** Full-width hairline alert strip. */
function AlertStrip({ tone, children, actions }: { tone: Tone; children: ReactNode; actions?: ReactNode }) {
  const Icon = tone === "danger" ? AlertCircle : tone === "warn" ? AlertTriangle : Info;
  return (
    <div
      role={tone === "info" ? "status" : "alert"}
      className={cn(
        "flex shrink-0 flex-wrap items-start justify-between gap-x-3 gap-y-1.5 border-b border-rule px-3 py-2 text-[12px] text-ink",
        tone === "danger" && "bg-danger-soft",
        tone === "warn" && "bg-warn-soft",
        tone === "info" && "bg-shell",
      )}
    >
      <div className="flex min-w-0 flex-1 items-start gap-2">
        <Icon
          className={cn(
            "mt-[1px] h-3.5 w-3.5 shrink-0",
            tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : "text-ink-3",
          )}
        />
        <div className="min-w-0 leading-snug">{children}</div>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-1.5">{actions}</div>}
    </div>
  );
}

export function BranchStrip({ alts, onSwitch, nameOf }: { alts: BranchAlt[]; onSwitch: (b: BranchAlt) => void; /** A design's name, for a variant labeled by its bare id. */ nameOf: (id: string) => string }) {
  if (!alts.length) return null;
  return (
    <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-rule bg-bg px-3 py-1.5 text-[11.5px]">
      <span className="text-ink-3">Variants</span>
      {alts.map((b) => (
        <button
          key={b.id}
          type="button"
          onClick={() => onSwitch(b)}
          className={cn(
            "h-6 rounded-full border px-2.5 text-[11.5px] transition-colors",
            b.active ? "border-transparent bg-accent-soft font-medium text-accent" : "border-rule text-ink-2 hover:border-rule-strong hover:text-ink",
          )}
        >
          {nameOf(b.label)}
        </button>
      ))}
    </div>
  );
}

/** Never evaluated, for a mistake in the configuration or a missing figure, as opposed to evaluated and unable to run. */
export const isRejected = (reason?: string | null) => isDataGap(reason) || REJECTED.test(reason ?? "");
const REJECTED = /\b(?:unknown (?:setting|field|hardware|workload)|missing (?:setting|')|does not exist|not a setting)\b/i;

export function RefusalBanner({ reason, fixes, onFix }: { reason: string; fixes: Array<FeasibilityFix | string>; onFix: (f: FeasibilityFix) => void }) {
  return (
    <AlertStrip
      tone={isDataGap(reason) ? "warn" : "danger"}
      actions={fixes.map((f, i) => {
        const obj: FeasibilityFix = typeof f === "string" ? { label: f } : f;
        return <Button key={i} size="sm" onClick={() => onFix(obj)} title={obj.description}>{obj.label}</Button>;
      })}
    >
      <span className="font-medium">{isRejected(reason) ? "Not evaluated." : "Infeasible."}</span> {cleanReason(reason)}
    </AlertStrip>
  );
}

export function UnmodeledBanner({ items, onFix }: { items: Array<UnmodeledConstraint | string>; onFix: (f: FeasibilityFix) => void }) {
  if (!items.length) return null;
  return (
    <>
      {items.map((it, i) => {
        const text = typeof it === "string" ? it : `${it.label ? `${it.label}: ` : ""}${it.message ?? it.reason ?? it.text ?? ""}`;
        const fixes = typeof it === "object" ? (it.fixes ?? []) : [];
        return (
          <AlertStrip
            key={i}
            tone="warn"
            actions={fixes.length ? fixes.map((fx, j) => <Button key={j} size="sm" onClick={() => onFix(fx)}>{fx.label}</Button>) : undefined}
          >
            <span className="font-medium">Not modeled.</span> {cleanReason(text)}
          </AlertStrip>
        );
      })}
    </>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <AlertStrip tone="danger" actions={onRetry ? <Button size="sm" onClick={onRetry}>Retry</Button> : undefined}>
      {cleanReason(message)}
    </AlertStrip>
  );
}

export function InfoBanner({ children, actions }: { children: ReactNode; actions?: ReactNode }) {
  return <AlertStrip tone="info" actions={actions}>{children}</AlertStrip>;
}
