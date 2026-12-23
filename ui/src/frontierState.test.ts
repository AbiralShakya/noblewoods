import { describe, expect, it } from "vitest";
import { frontierKey, mergeFrontier, openRequests, reconcileFrontier, type FrontierRequest, type HeldFrontier } from "./frontierState";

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

describe("one request a design", () => {
  const custom = { name: "x", yaml: "v" };
  it("shows each design as it arrives, and is current after the last", () => {
    const want = req({ customChip: custom });
    const parts = openRequests(null, want);
    expect(parts.map((p) => [p.chips.join(""), p.customChip != null])).toEqual([["a", true], ["b", false], ["c", false]]);
    let held: HeldFrontier | null = null;
    const seen = [parts[2], parts[0], parts[1]].map((p) => { held = mergeFrontier(held, p, answer(p).res); return ids(held, want); });
    expect(seen).toEqual([["partial", "c"], ["partial", "ac__custom"], ["current", "abc__custom"]]);
  });
  it("asks only for what is missing", () => {
    expect(openRequests(answer(req()), req({ chips: ["a", "b", "c", "d"] })).map((p) => p.chips)).toEqual([["d"]]);
    expect(openRequests(answer(req()), req({ customChip: custom })).map((p) => [p.chips, p.customChip])).toEqual([[["a"], custom]]);
    expect(openRequests(answer(req()), req({ batch: 7 })).length).toBe(3);
  });
  it("never mixes two workloads", () => {
    const next = req({ context: 16384 });
    const held = mergeFrontier(answer(req()), openRequests(answer(req()), next)[0], answer({ ...next, chips: ["a"] }).res);
    expect(ids(held, next)).toEqual(["partial", "a"]);
  });
});
