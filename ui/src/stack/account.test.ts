import { describe, expect, it } from "vitest";
import { account } from "./sheets/account";
import type { Ctx, PointResult } from "./types";

const run = (j: number) => ({ tokens_per_step: 2, summary: { step_time_s: 0.01, j_per_token: j }, background: { by_component_w: { static: 30, "clock:mxu": 10 } }, operations: { by_name: [], layers: [] },
  compute: [{ unit: "vpu", flops_per_step: 2e6, actual_energy_j: 0.002, actual_time_s: 0.001 }], boundaries: [{ name: "hbm", present: true, bytes_per_step: 1e9, actual_energy_j: 0.024, actual_time_s: 0.002 }] }) as unknown as PointResult;
const ctx = { all: { cells: { energy: { standby_w_per_stack: 8, refresh_w_per_stack: 2 } } }, get: (_: string, d: unknown) => d } as unknown as Ctx;
const sum = (r: PointResult) => account(ctx, r).reduce((a, e) => a + e.mj, 0);

describe("a token's account", () => {
  it("is a count times an energy, and splits standby between the HBM and the die", () => {
    const by = Object.fromEntries(account(ctx, run(0.213)).map((e) => [e.part, e]));
    expect(by["HBM standby and refresh"].mj).toBeCloseTo(100); expect(by["Leakage of the logic die"].mj).toBeCloseTo(50); expect(by["Clocks"].mj).toBeCloseTo(50);
    expect(by["HBM transfers"].mj).toBeCloseTo(12); expect(by["HBM transfers"].each).toBe("3.00 pJ/bit"); expect(by["Vector units"].mj).toBeCloseTo(1);
    expect(by["Not attributed to a part"]).toBeUndefined();
  });
  it("shows what no line explains", () => {
    expect(account(ctx, run(0.3)).find((e) => e.part === "Not attributed to a part")?.mj).toBeCloseTo(87);
    expect(sum(run(0.3))).toBeCloseTo(300);
  });
});
