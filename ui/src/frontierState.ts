import type { FrontierResponse } from "./types";

export interface FrontierRequest {
  model: string;
  phase: string;
  context: number;
  /** The batch every card shows; null shows each design at its best one. */
  batch?: number | null;
  chips: string[];
  customChip: { name: string; yaml: string } | null;
}

export interface HeldFrontier {
  req: FrontierRequest;
  res: FrontierResponse;
}

export const FRONTIER_BATCHES = [1, 4, 16, 64];

/** The batches a comparison evaluates: the usual four, and the requested one when it is another. */
export function frontierBatches(batch?: number | null): number[] {
  return batch == null || FRONTIER_BATCHES.includes(batch) ? FRONTIER_BATCHES : [...FRONTIER_BATCHES, batch].sort((a, b) => a - b);
}

/** current: answers the request · partial: right workload, some designs missing · stale: another workload */
export type FrontierStatus = "empty" | "current" | "partial" | "stale";

/**
 * What the last response can still show for the current request. Designs the user removed are dropped here rather than
 * by a round trip, and the numbers of another workload are marked stale so they are never read as current.
 */
export function reconcileFrontier(held: HeldFrontier | null, want: FrontierRequest): { data: FrontierResponse | null; status: FrontierStatus } {
  if (!held) return { data: null, status: "empty" };
  const { req, res } = held;
  const sameCustom = (req.customChip?.yaml ?? null) === (want.customChip?.yaml ?? null)
    && (req.customChip?.name ?? null) === (want.customChip?.name ?? null);
  const byId = new Map(res.series.map((s) => [s.id, s]));
  const series = want.chips.flatMap((id) => byId.get(id) ?? []);
  const custom = byId.get("__custom");
  if (custom && want.customChip && sameCustom) series.push(custom);
  const data = { ...res, series };
  if (req.model !== want.model || req.phase !== want.phase || req.context !== want.context) return { data, status: "stale" };
  const batches = frontierBatches(req.batch);
  const complete = frontierBatches(want.batch).every((b) => batches.includes(b))
    && want.chips.every((id) => req.chips.includes(id)) && (want.customChip == null || sameCustom);
  return { data, status: complete ? "current" : "partial" };
}

export function frontierKey(r: FrontierRequest): string {
  return JSON.stringify([r.model, r.phase, r.context, frontierBatches(r.batch), r.chips, r.customChip?.name ?? null, r.customChip?.yaml ?? null]);
}

const sameWorkload = (a: FrontierRequest, b: FrontierRequest) => a.model === b.model && a.phase === b.phase && a.context === b.context
  && frontierBatches(b.batch).every((x) => frontierBatches(a.batch).includes(x));
const sameCustomChip = (a: FrontierRequest, b: FrontierRequest) => (a.customChip?.yaml ?? null) === (b.customChip?.yaml ?? null) && (a.customChip?.name ?? null) === (b.customChip?.name ?? null);

/** The requests that are still open, one a design, so that a design priced in a second does not wait for one that takes two minutes. */
export function openRequests(held: HeldFrontier | null, want: FrontierRequest): FrontierRequest[] {
  const have = held && sameWorkload(held.req, want) ? held : null;
  // Products first: they take seconds, a chip of our own up to two minutes, and the server works through them in order.
  const ours = (id: string) => Number(id.startsWith("chip:"));
  const chips = want.chips.filter((id) => !have?.req.chips.includes(id)).sort((a, b) => ours(a) - ours(b));
  const parts: FrontierRequest[] = chips.map((id) => ({ ...want, chips: [id], customChip: null }));
  if (want.customChip && !(have && sameCustomChip(have.req, want))) {
    if (parts.length) parts[0].customChip = want.customChip;
    else parts.push({ ...want, chips: want.chips.slice(0, 1) });       // the server prices a pasted chip beside one it lists
  }
  return parts;
}

/** What is held after one part of the comparison has answered. Another workload's numbers are dropped, not mixed in. */
export function mergeFrontier(held: HeldFrontier | null, part: FrontierRequest, res: FrontierResponse): HeldFrontier {
  if (!held || !sameWorkload(held.req, part)) return { req: part, res };
  const fresh = new Set(res.series.map((s) => s.id));
  return {
    req: { ...held.req, chips: [...new Set([...held.req.chips, ...part.chips])], customChip: part.customChip ?? held.req.customChip },
    res: { ...res, series: [...held.res.series.filter((s) => !fresh.has(s.id)), ...res.series] },
  };
}
