import { describe, expect, it } from "vitest";
import { frontierKey, reconcileFrontier, type FrontierRequest, type HeldFrontier } from "./frontierState";

const req = (o: Partial<FrontierRequest> = {}): FrontierRequest =>
  ({ model: "qwen3_8b", phase: "decode", context: 4096, chips: ["a", "b", "c"], customChip: null, ...o });
const answer = (r: FrontierRequest): HeldFrontier => ({
  req: r,
  res: {
    ok: true, model: r.model, phase: r.phase, context: r.context, tp: 4,
    series: [...r.chips, ...(r.customChip ? ["__custom"] : [])].map((id) => ({ id, name: id, short: id, points: [] })),
  },
});
const ids = (held: HeldFrontier | null, want: FrontierRequest) => {
  const { data, status } = reconcileFrontier(held, want);
  return [status, data?.series.map((s) => s.id).join("")];
};

describe("reconcileFrontier", () => {
  it("drops a removed chip without needing a new response", () => {
    expect(ids(answer(req()), req({ chips: ["a", "c"] }))).toEqual(["current", "ac"]);
  });
  it("keeps the known designs while an added one is evaluated", () => {
    expect(ids(answer(req()), req({ chips: ["a", "b", "c", "d"] }))).toEqual(["partial", "abc"]);
  });
  it("keeps the previous workload on screen but marks it stale", () => {
    expect(ids(answer(req()), req({ context: 16384 }))).toEqual(["stale", "abc"]);
  });
  it("never shows a custom chip the request no longer has or has changed", () => {
    const held = answer(req({ customChip: { name: "x", yaml: "v1" } }));
    expect(ids(held, req())).toEqual(["current", "abc"]);
    expect(ids(held, req({ customChip: { name: "x", yaml: "v2" } }))).toEqual(["partial", "abc"]);
  });
  it("has nothing before the first response", () => {
    expect(ids(null, req())).toEqual(["empty", undefined]);
  });
});

it("frontierKey separates every input", () => {
  const keys = [req(), req({ phase: "prefill" }), req({ chips: ["a"] }), req({ customChip: { name: "x", yaml: "v" } })].map(frontierKey);
  expect(new Set(keys).size).toBe(4);
});
