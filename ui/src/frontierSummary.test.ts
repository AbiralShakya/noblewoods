import { describe, expect, it } from "vitest";
import { summarizeSeries, systemLabel } from "./frontierSummary";
import type { FrontierPoint } from "./types";

const point = (batch: number, tps: number, j: number | null, w: number | null, sys: number | null): FrontierPoint => ({
  chip_id: "amd_mi300x", chip_name: "AMD Instinct MI300X", chip_short: "MI300X", batch, feasible: true,
  throughput_tps: tps, interactivity_tps: tps / batch, energy_j_per_token: j, power_w: w, system_power_w: sys,
  chips: 1, installed_chips: 8, config_yaml: `batch: ${batch}`,
});
const series = (points: FrontierPoint[]) => ({ id: "amd_mi300x", name: "AMD Instinct MI300X", short: "MI300X", points });

// The values the evaluator returns for Qwen3-8B decode at 4K. The card used to show B1 energy and power
// (3,057 mJ, 329 W) beside B64 throughput (5,164 tok/s).
const MI300X = [point(1, 421.13, 3.05731, 328.5, 1287.5), point(64, 5164.1, 0.25937, 380.4, 1339.4)];

describe("summarizeSeries", () => {
  it("takes throughput, energy and power from one batch, in one scope", () => {
    const s = summarizeSeries(series(MI300X));
    expect(s.batch).toBe(64);
    expect(s.throughput).toBe(5164.1);
    expect(s.energyMj).toBeCloseTo(259.37, 2);
    expect(((s.energyMj ?? 0) / 1000) * (s.throughput ?? 0)).toBeCloseTo(s.systemPower ?? 0, 0);
    expect(s.op?.config_yaml).toBe("batch: 64");
    expect(s.b1Interactivity).toBeCloseTo(421.13, 2);
  });

  it("never fills a missing value from another batch", () => {
    const s = summarizeSeries(series([MI300X[0], point(64, 5164.1, null, null, null)]));
    expect(s.batch).toBe(64);
    expect(s.energyMj).toBeNull();
    expect(s.systemPower).toBeNull();
    expect(s.chipPower).toBeNull();
  });

  it("does not present another batch as batch 1, and handles no feasible point", () => {
    expect(summarizeSeries(series([MI300X[1]])).b1Interactivity).toBeNull();
    const none = summarizeSeries(series([{ ...MI300X[0], feasible: false, refusal_reason: "does not fit" }]));
    expect(none.feasible).toBe(false);
    expect(none.refusal).toBe("does not fit");
  });

  it("names the system the power covers", () => {
    expect(systemLabel(MI300X[0])).toBe("8 chips, 1 active");
    expect(systemLabel({ chips: 4, installed_chips: 4 })).toBe("4 chips");
    expect(systemLabel({ chips: 1, installed_chips: 1 })).toBe("1 chip");
  });
});
