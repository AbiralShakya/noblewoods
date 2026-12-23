import { expect, test } from "vitest";
import { cadence, simulate, type Clocks } from "./hbm4";
import table from "../../../../vlsr/backends/ramulator_data/hbm4.json";

const C = (gap: number): Clocks => ({ nBL: 2, nCL: 20, nCCDS: 2, nCCDL: 5, nCCDR: gap, nRCDRD: 39, nRP: 33, nRAS: 57, nRTP: 12, nRRDS: 5, nRRDL: 7, nFAW: 30, nRFC: 980, nREFI: 7800 });
const stored = (gap: number, pattern: string, queue: number) => (table as any).rows.find((r: any) => r.timing === "ramulator" && r.mapping === "page" && r.queue === queue && r.tccdr === gap && r.pattern === pattern).share as number;
const CASES = [2, 3].flatMap((gap) => ([[0, "read"], [128, "runs_128"], [256, "runs_256"], [1024, "runs_1024"], [24576, "runs_24576"]] as Array<[number, string]>).map(([run, name]) => [gap, run, name] as [number, number, string]));

test.each(CASES)("gap of %i clocks, %i bytes in a row: within 4%% of Ramulator", (gap, run, name) => {
  const mine = simulate(C(gap), 3, run).share, ref = stored(gap, name, 128);
  expect(Math.abs(mine / ref - 1)).toBeLessThan(0.04);
}, 20_000);
test("a shorter queue loses what Ramulator says it loses", () => { for (const q of [32, 64]) for (const gap of [2, 3]) expect(Math.abs(simulate(C(gap), 3, 0, q / 2).share / stored(gap, "read", q) - 1)).toBeLessThan(0.05); }, 20_000);
test("column spacing alone: 2 of 2.5 clocks at a gap of 3, every clock at 2", () => { expect(cadence(C(3), 3)).toBe(2.5); expect(cadence(C(2), 3)).toBe(2); });
test("no two reads break a spacing", () => {
  const c = C(3), rd = simulate(c, 3, 0).cmds.filter((x) => x.name === "RD");
  for (let i = 1; i < 4000; i++) for (let j = Math.max(0, i - 3); j < i; j++) { const a = rd[j], b = rd[i], need = a.sid !== b.sid ? c.nCCDR : a.bg === b.bg ? c.nCCDL : c.nCCDS; expect(b.clk - a.clk).toBeGreaterThanOrEqual(need); }
});
