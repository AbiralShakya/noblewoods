import { describe, expect, it } from "vitest";
import { bindingRole, dieArea, fmtShare, isPart, lensTop, samePart, tierFocus } from "./parts";
import type { EvaluateResponse } from "./types";

/** Every label the evaluator gives a step-time or energy component, by the part of the chip it is about. */
const LABELS: Record<string, string[]> = {
  memory: [
    "GDDR6 pin rate", "HBM3 pin rate", "HBM3e pin rate", "HBM4 pin rate", "hybrid dram flash pin rate", "Interconnect (hbm2e dq)", "Memory request completion",
    "my stack pin rate",      // hardware a user describes can name its memory anything
    "HBM4 devices", "bonded dram devices", "LPDDR5-6400 devices", "Memory controllers", "Memory interface (PHY)",
  ],
  sram: ["SRAM bandwidth", "scratchpad bandwidth", "On-die SRAM", "SRAM devices"],
  mxu: ["Matrix arrays", "Matrix arrays (cu matrix)", "Matrix arrays (sm tensor)"],
  vpu: ["Vector dependency", "Vector unit", "Vector unit (core)", "Vector unit integer add", "Vector units", "VPU"],
  wire: ["Interconnect (logic controller to bank)", "Interconnect (wafer stitch)", "Chip-to-chip interconnect", "Chip-to-chip links"],
};
const NO_PART = [
  "Kernel launch / host", "Clock crossing (vpu ↔ memory)", "Clock-domain crossings", "Clock tree (always on)", "Static (leakage, standby)", "On-die wires",
  "Idle GPUs in the box (7 of 8)", "Other", "", null, undefined,
];

describe("bindingRole", () => {
  it.each(Object.entries(LABELS).flatMap(([role, labels]) => labels.map((l) => [l, role])))("%s is in the %s", (label, role) => {
    expect(bindingRole(label)).toBe(role);
  });

  it.each(NO_PART)("blames no block for %s", (label) => {
    expect(bindingRole(label)).toBeNull();
  });
});

it("treats bridges as links, and arrays and vector units as compute", () => {
  expect([isPart("bridge", "wire"), isPart("wire", "bridge")]).toEqual([true, false]);
  expect([isPart("mxu", "compute"), isPart("vpu", "compute"), isPart("sram", "compute")]).toEqual([true, true, false]);
  expect([samePart("compute", "vpu"), samePart("mxu", "vpu"), samePart(null, null)]).toEqual([true, false, false]);
});

const result = (over: Partial<EvaluateResponse>, area?: Record<string, number | null>): EvaluateResponse =>
  ({ ok: true, headline: {}, raw_summary: { snapshot: { area_breakdown: area } }, ...over });

describe("what a tab puts first", () => {
  const time = (label: string, share_pct: number, time_ms: number) => ({ id: label, label, share_pct, time_ms });

  it("is the largest part of the step time, whatever order it arrives in", () => {
    const r = result({ binding_chain: [time("Vector unit multiply", 1.1, 1.5), time("SRAM bandwidth", 67.1, 89.6)] });
    expect(lensTop("bottleneck", r)).toEqual({ role: "sram", row: { label: "SRAM bandwidth", note: "67.1% of step" } });
  });

  it("is the largest consumer of energy, even one that is no part of the chip", () => {
    const r = result({ energy_breakdown: [{ label: "On-die SRAM", mj_per_token: 20, share_pct: 20 }, { label: "Static (leakage, standby)", mj_per_token: 80, share_pct: 80 }] });
    expect(lensTop("energy", r)).toEqual({ role: null, row: { label: "Static (leakage, standby)", note: "80.0% of energy" } });
  });

  it("is the largest region of the die, as a share of all of it", () => {
    const r = result({}, { compute_mm2: 220, sram_mm2: 453, other_mm2: 167, total_die_mm2: 840, off_die_memory_mm2: 241 });
    expect(dieArea(r)).toMatchObject({ total: 840, offDieMemory: 241, regions: [{ role: "sram", mm2: 453 }, { role: "compute", mm2: 220 }, { role: null, mm2: 167 }] });
    expect(lensTop("floorplan", r)).toEqual({ role: "sram", row: { label: "On-die SRAM", note: "53.9% of die" } });
  });

  it("is the largest memory, off the die when there is one", () => {
    const registers = { tier: "mxu stationary registers (int8)", technology: "flip-flop", location: "on_die", capacity_gb: 0.0000328, bandwidth_gb_s: 5221 };
    const sram = { tier: "sram", technology: "sram", location: "on_die", capacity_gb: 0.0168, bandwidth_gb_s: 2048 };
    const hbm = { tier: "hbm", technology: "hbm4_declared", location: "package_25d", capacity_gb: 103.08, bandwidth_gb_s: 4096 };
    expect(lensTop("memory", result({ memory_table: [registers, sram, hbm] }))).toEqual({ role: "memory", row: { label: "HBM", note: "96 GiB · 4.1 TB/s" } });
    expect(lensTop("memory", result({ memory_table: [registers, sram] }))).toMatchObject({ role: "sram", row: { label: "Shared SRAM" } });
    // The registers are part of the arrays they feed, and MI300X's bonded cache is not one of its HBM stacks.
    const cache = { tier: "infinity_cache", technology: "sram", location: "stacked_3d", capacity_gb: 0.268, bandwidth_gb_s: 17_200 };
    expect([registers, sram, cache, hbm].map((r) => tierFocus(r).role)).toEqual(["mxu", "sram", "sram", "memory"]);
  });

  it("is nothing where nothing is ranked or reported", () => {
    const r = result({ binding_chain: [time("Matrix arrays", 60, 10)] });
    expect([lensTop("thermal", r), lensTop("memory", r), lensTop("energy", r), lensTop("floorplan", r), lensTop("bottleneck", null)]).toEqual([null, null, null, null, null]);
    expect(dieArea(r)).toEqual({ regions: [], total: null, offDieMemory: null });
  });
});

it("writes every share to one decimal, and never writes a real one as zero", () => {
  expect([56, 35.62, 0.4, 0.02, 0].map((v) => fmtShare(v))).toEqual(["56.0%", "35.6%", "0.4%", "<0.1%", "0.0%"]);
  expect(fmtShare(0, 0.0066)).toBe("<0.1%");      // the server rounds the share, not the time
});
