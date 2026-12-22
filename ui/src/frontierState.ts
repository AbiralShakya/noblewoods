import type { FrontierResponse } from "./types";

export interface FrontierRequest {
  model: string;
  phase: string;
  context: number;
  chips: string[];
  customChip: { name: string; yaml: string } | null;
}

export interface HeldFrontier {
  req: FrontierRequest;
  res: FrontierResponse;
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
  const complete = want.chips.every((id) => req.chips.includes(id)) && (want.customChip == null || sameCustom);
  return { data, status: complete ? "current" : "partial" };
}

export function frontierKey(r: FrontierRequest): string {
  return JSON.stringify([r.model, r.phase, r.context, r.chips, r.customChip?.name ?? null, r.customChip?.yaml ?? null]);
}
