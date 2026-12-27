/** Why a design has no numbers, in the server's words. */
import type { InfeasibleCategory, Refusal, SweepPoint } from "./types";

/**
 * Three categories say by themselves what to change. The rest are "Infeasible", with the reason beside it. A design the
 * server had no data or solver for was never evaluated, so nothing is known against it.
 */
const BADGES: Record<string, string> = { memory: "Too large", thermal: "Too hot", topology: "Cannot be split", unavailable: "Not evaluated" };

export const limitBadge = (category?: InfeasibleCategory | null) => BADGES[category ?? ""] ?? "Infeasible";

export interface Limit {
  /** One or two words. */
  badge: string;
  /** One sentence. */
  reason: string;
  /** The evaluator's own text, where it says more than the sentence. */
  detail?: string;
  /** Evaluated and unable to run, as opposed to never evaluated. */
  ruledOut: boolean;
}

export function limitOf(r: Refusal & { error?: string | null }): Limit {
  const full = r.refusal_reason ?? r.error;
  const reason = r.infeasible_reason ?? (full ? cleanReason(full) : "The server gave no reason.");
  const detail = full ? cleanReason(full) : undefined;
  return { badge: limitBadge(r.infeasible_category), reason, detail: detail !== reason ? detail : undefined, ruledOut: r.infeasible_category !== "unavailable" };
}

/** What stands beside a baseline's name while it has nothing to draw: that it is being evaluated, or why it cannot run. */
export function baselineGap(points: SweepPoint[]): { note: string; title?: string } | null {
  if (points.some((pt) => pt.pending)) return { note: "evaluating…" };
  if (!points.length || points.some((pt) => pt.feasible !== false)) return null;
  const limits = points.map(limitOf);
  const badges = new Set(limits.map((l) => l.badge));
  return { note: badges.size === 1 ? limits[0].badge : "Infeasible", title: limits[0].reason };
}

/** A server message without command-line hints and local paths. */
export function cleanReason(raw: string): string {
  return raw
    .replace(/\s*\(set [^)]+--set [^)]+\)/gi, "")
    .replace(/\s*--set\s+\S+/g, "")
    .replace(/(?<![\w/.:])(?:[A-Za-z]:)?(?:[\\/][\w.~+@-]+){2,}[\\/]?/g, (path) => path.split(/[\\/]/).filter(Boolean).pop() ?? "")
    .replace(/pipeline stage \d+:\s*/gi, "")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[a-z]+(?=\s)/, (word) => word.charAt(0).toUpperCase() + word.slice(1));
}
