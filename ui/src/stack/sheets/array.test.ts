import { describe, expect, it } from "vitest";
import { ArraySim, BUSY } from "../scenes/arraysim";
import { planOf, starts, writes } from "./array";

/** The bands of the space-time diagram against the register-by-register simulation. */
describe("space-time diagram", () => {
  for (const [arrives, loader] of [["skewed", "wave"], ["together", "flat"]] as const) it(`puts every multiply and weight write in the simulated clock (${arrives})`, () => {
    const R = 8, C = 8, M = 5, K = 24, N = 16, p = planOf({ shape: [R, C], count: 1, load: 2, hz: 1, bus: Infinity, sums: Infinity, flow: "weight_stationary", buffer: "pipelined" }, { m: M, k: K, n: N, copies: 1, fmt: "int8" }, arrives);
    const sim = new ArraySim({ rows: R, cols: C, flow: "weight_stationary", buffer: "pipelined", loader, load: 2, hop: 1, busBytes: Infinity, sumBytes: Infinity, bytesPerWeight: 1 }, { m: M, k: K, n: N });
    expect(sim.T).toBe(p.T); expect(sim.blocks).toBe(p.tiles);
    while (!sim.done) {
      const t = sim.cycle - sim.start0; sim.tick();
      for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
        let busy = false, wrote = false; for (let b = 0; b < p.tiles; b++) { const a = starts(p, b, r, c); busy ||= t >= a && t < a + p.len; wrote ||= t === writes(p, b, r, c); }
        expect(sim.state[r * C + c] === BUSY).toBe(busy); expect(sim.wrote[r * C + c] === 1).toBe(wrote);
      }
    }
  });
  it("matches the engine's array term for mlp.gate_up of Qwen3-8B: 48 output folds of 64 tiles and one 126-clock fill each", () => {
    const p = planOf({ shape: [64, 64], count: 8, load: 8, hz: 165.976e6, bus: Infinity, sums: 256, flow: "weight_stationary", buffer: "pipelined" }, { m: 16, k: 4096, n: 24576, copies: 1, fmt: "int8" }, "skewed");
    expect(p.arrayClk).toBe(55200); expect(p.arrayClk / p.hz! * 1e6).toBeCloseTo(332.6, 1); expect(p.sums).toBe(31.5);
  });
});
