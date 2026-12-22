import { Children, type ReactNode } from "react";
import { AlertCircle, AlertTriangle, Info } from "lucide-react";
import type { BranchAlt, FeasibilityFix, Refusal, UnmodeledConstraint } from "../types";
import { cleanReason, limitOf, type Limit } from "../feasibility";
import { Button, cn } from "./ui/primitives";

/** What rules a design out, in a word or two. Gray where it was never evaluated, since nothing is known against it. */
export function LimitBadge({ limit, className }: { limit: Limit; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex h-[18px] shrink-0 items-center rounded-[4px] border px-1.5 font-sans text-[10.5px] leading-none font-semibold whitespace-nowrap",
        limit.ruledOut ? "border-danger/25 bg-danger-soft text-danger" : "border-rule-strong bg-shell text-ink-2",
        className,
      )}
    >
      {limit.badge}
    </span>
  );
}

type Tone = "danger" | "warn" | "info";

/** Full-width hairline alert strip. */
function AlertStrip({ tone, children, actions }: { tone: Tone; children: ReactNode; actions?: ReactNode }) {
  const Icon = tone === "danger" ? AlertCircle : tone === "warn" ? AlertTriangle : Info;
  const buttons = Children.count(actions) > 0;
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
      {/* Beside buttons, the first line of the text is level with them. */}
      <div className={cn("flex min-w-0 flex-1 items-start gap-2", buttons && "pt-[3px]")}>
        <Icon
          className={cn(
            "mt-[1px] h-3.5 w-3.5 shrink-0",
            tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : "text-ink-3",
          )}
        />
        <div className="min-w-0 leading-snug">{children}</div>
      </div>
      {buttons && <div className="flex flex-wrap items-center gap-1.5">{actions}</div>}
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
          aria-pressed={b.active ?? false}
          onClick={() => onSwitch(b)}
          className={cn(
            "h-6 rounded-full border px-2.5 text-[11.5px] transition-colors",
            b.active ? "border-transparent bg-accent-soft font-medium text-accent" : "border-rule text-ink-2 hover:border-rule-strong hover:text-ink",
          )}
        >
          {nameOf(b.label.replace(/ \(active\)$/, ""))}
        </button>
      ))}
    </div>
  );
}

export function RefusalBanner({ refusal, fixes, onFix }: { refusal: Refusal; fixes: Array<FeasibilityFix | string>; onFix: (f: FeasibilityFix) => void }) {
  const limit = limitOf(refusal);
  return (
    <AlertStrip
      tone={limit.ruledOut ? "danger" : "warn"}
      actions={fixes.map((f, i) => {
        const obj: FeasibilityFix = typeof f === "string" ? { label: f } : f;
        return <Button key={i} size="sm" onClick={() => onFix(obj)} title={obj.description}>{obj.label}</Button>;
      })}
    >
      <LimitBadge limit={limit} className="mr-1.5 bg-bg" /><span title={limit.detail}>{limit.reason}</span>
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
