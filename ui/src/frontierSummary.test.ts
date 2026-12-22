import { describe, expect, it } from "vitest";
import { pointsCsv, summarizeSeries, systemLabel } from "./frontierSummary";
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
    expect(s.interactivity).toBeCloseTo(5164.1 / 64, 2);
  });

  it("never fills a missing value from another batch", () => {
    const s = summarizeSeries(series([MI300X[0], point(64, 5164.1, null, null, null)]));
    expect(s.batch).toBe(64);
    expect(s.energyMj).toBeNull();
    expect(s.systemPower).toBeNull();
    expect(s.chipPower).toBeNull();
  });

  it("reads one requested batch, never a neighbor's, and handles no feasible point", () => {
    expect(summarizeSeries(series(MI300X), 1)).toMatchObject({ batch: 1, throughput: 421.13, interactivity: 421.13, systemPower: 1287.5 });
    expect(summarizeSeries(series([MI300X[1]]), 1)).toMatchObject({ feasible: false, batch: null, throughput: null, interactivity: null });
  });

  it("keeps the refused point of a design that cannot run, so its row can open it", () => {
    const refused = MI300X.map((pt) => ({ ...pt, feasible: false, refusal_reason: `does not fit at ${pt.batch}` }));
    expect(summarizeSeries(series(refused))).toMatchObject({ feasible: false, op: null, refused: { batch: 1, config_yaml: "batch: 1", refusal_reason: "does not fit at 1" } });
    expect(summarizeSeries(series(refused), 64).refused?.config_yaml).toBe("batch: 64");
    expect(summarizeSeries(series([{ ...refused[0], refusal_reason: null }])).refused?.batch).toBe(1);
    // One batch that runs is enough for the row to describe that one.
    expect(summarizeSeries(series([MI300X[0], refused[1]]))).toMatchObject({ batch: 1, refused: null });
    expect(summarizeSeries(series([MI300X[0], refused[1]]), 64)).toMatchObject({ op: null, refused: { batch: 64 } });
  });

  it("knows from which batch a design has no result, since its peak may only be the last one that ran", () => {
    const stop = (batch: number, infeasible_category: string) => ({ ...point(batch, 0, null, null, null), feasible: false, infeasible_category });
    const s = series([MI300X[0], stop(64, "memory"), stop(16, "unavailable")]);
    expect(summarizeSeries(s).beyond).toMatchObject({ batch: 16, infeasible_category: "unavailable" });
    expect(summarizeSeries(series(MI300X)).beyond).toBeNull();
    expect(summarizeSeries(s, 1).beyond, "one batch was asked for").toBeNull();
    expect(summarizeSeries(series([stop(1, "memory"), stop(4, "memory")])).beyond, "nothing runs: the row says why").toBeNull();
  });

  it("exports the category beside the refusal", () => {
    const [head, runs, no] = pointsCsv([series([MI300X[0], { ...point(4, 0, null, null, null), feasible: false, infeasible_category: "memory", refusal_reason: "does not fit, by 3 GB" }])]).split("\n");
    expect(head).toMatch(/infeasible_category,refusal$/);
    expect(runs).toMatch(/,,$/);
    expect(no).toMatch(/,memory,"does not fit, by 3 GB"$/);
  });

  it("names the system the power covers", () => {
    expect(systemLabel(MI300X[0])).toBe("1 of 8 chips");
    expect(systemLabel({ chips: 4, installed_chips: 4 })).toBe("4 chips");
    expect(systemLabel({ chips: 1, installed_chips: 1 })).toBe("1 chip");
  });
});
