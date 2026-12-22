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
