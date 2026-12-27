import { describe, expect, it } from "vitest";
import { applyOverrides, editText, fmtBw, fmtCap, fmtContext, fmtNum, fmtSmall, readPath, setPath, withCurrent, yamlProblem, type Override } from "./config";
import { cleanReason, limitOf } from "./feasibility";
import { initialDockLayout, openDocInLayout, updateDocInLayout, dockTabInLayout, findDesignTab } from "./components/DockWorkspace";
import { linearAxis } from "./components/EdaWaveformPlot";
import { effectiveYamlOf, newDesignDoc } from "./designDoc";
import { sortDesigns } from "./compareTable";
import { summarizeSeries, systemPower } from "./frontierSummary";
import { makeFormulaMetric, metricById, METRIC_CATALOG, parseCanvasIntent } from "./canvasPrompt";
import type { FrontierPoint } from "./types";

const YAML = "hardware:\n  extends: fabric_hbm\nworkload:\n  model: qwen3_8b # keep\n  batch: 100\n  context: 8192\n";
const BROKEN = { tab: "hardware:\n\textends: fabric_hbm\n", duplicate: `${YAML}  context: 2048\n` };
const clicked = (path: string, value: unknown): Override => ({ path, value, origin: "clicked" });

describe("configuration text that does not parse", () => {
  it.each(Object.entries(BROKEN))("never throws and never rewrites it (%s)", (_, text) => {
    expect(setPath(text, "workload.context", 4096)).toBe(text);
    expect(setPath(text, "workload.context", undefined)).toBe(text);
    expect(applyOverrides(text, [clicked("workload.context", 4096)])).toBe(text);
  });

  it("is explained in one line with its position", () => {
    expect(yamlProblem(BROKEN.tab)).toMatch(/^Line 2, column 1: [^\n]+\.$/);
    expect(yamlProblem(BROKEN.duplicate)).toMatch(/^Line 7, column 3: [^\n]*unique/);
    expect(yamlProblem("  \n")).toMatch(/empty/);
    expect(yamlProblem("- a\n")).toMatch(/mapping/);
    expect(yamlProblem(YAML)).toBeNull();
  });
});

it("edits through the `hardware: <preset>` shorthand, empty sections and comments", () => {
  expect(readPath(setPath("hardware: fabric_edge\n", "hardware.logic.array_count", 4), "hardware")).toEqual({ extends: "fabric_edge", logic: { array_count: 4 } });
  expect(readPath(setPath("workload:\n", "workload.parallelism.tp", 4), "workload.parallelism.tp")).toBe(4);
  expect(setPath(YAML, "workload.batch", 8)).toContain("# keep");
});

describe("controls show the value that is evaluated", () => {
  it("adds an off-list value in order, and leaves a listed one alone", () => {
    expect(withCurrent([1, 64, 128], 100)).toEqual([1, 64, 100, 128]);
    expect(withCurrent([1, 64, 128], 4096)).toEqual([1, 64, 128, 4096]);
    expect(withCurrent([2048, 4096, 16384], 8192).map(fmtContext)).toEqual(["2K", "4K", "8K", "16K"]);
    expect(withCurrent([1, 2], 2)).toEqual([1, 2]);
    expect(withCurrent(["decode"], undefined)).toEqual(["decode"]);
    expect(fmtContext(5000)).toBe("5000");
  });

  it("puts exact numbers in edit boxes", () => {
    expect([4096, 2.5e6, 0.0001].map(editText).map(Number)).toEqual([4096, 2.5e6, 0.0001]);
  });
});

describe("designs in tabs and split panes", () => {
  const cfg = (hw: string, tp?: number) => `hardware: { extends: ${hw} }\nworkload: { model: qwen3_8b${tp ? `, parallelism: { tp: ${tp} }` : ""} }\n`;
  const open = (l: ReturnType<typeof initialDockLayout>, y: string, t: string) => openDocInLayout(l, newDesignDoc(y), { title: t });
  const two = open(open(initialDockLayout(), cfg("chip:nw45_vlsr"), "A"), cfg("fabric_edge", 4), "B");
  const a = findDesignTab(two, "chip:nw45_vlsr")!, b = findDesignTab(two, "fabric_edge")!;

  it("keeps an unapplied draft on its own design", () => {
    const l = updateDocInLayout(two, a.id, (d) => ({ ...d, yamlDraft: "hardware: x" }), (id) => id);
    expect(findDesignTab(l, "chip:nw45_vlsr")).toMatchObject({ title: "A", doc: { yamlDraft: "hardware: x" } });
    expect(findDesignTab(l, "fabric_edge")!.doc!.yamlDraft).toBeNull();
    expect(effectiveYamlOf(findDesignTab(l, "chip:nw45_vlsr")!.doc!)).toBe(cfg("chip:nw45_vlsr"));
  });

  it("evaluates each split pane with its own chip count, whichever has focus", () => {
    const split = dockTabInLayout(two, "g1", b.id, "g1", "right");
    for (const activeGroupId of split.groups.map((g) => g.id)) {
      const l = { ...split, activeGroupId };
      expect(readPath(effectiveYamlOf(findDesignTab(l, "fabric_edge")!.doc!), "workload.parallelism.tp")).toBe(4);
      expect(readPath(effectiveYamlOf(findDesignTab(l, "chip:nw45_vlsr")!.doc!), "workload.parallelism")).toBeUndefined();
    }
  });
});

const point = (o: Partial<FrontierPoint>): FrontierPoint => ({ chip_id: "x", chip_name: "x", chip_short: "x", batch: 1, feasible: true, config_yaml: "", ...o });
const row = (name: string, o: Partial<FrontierPoint>) => {
  const s = { id: name, name, short: name, points: [point(o)] };
  return { s, sum: summarizeSeries(s) };
};

describe("sorting designs", () => {
  const rows = [
    row("oom", { feasible: false }), row("slow", { throughput_tps: 10, energy_j_per_token: 3 }),
    row("unreported", { throughput_tps: 50 }), row("fast", { throughput_tps: 90, energy_j_per_token: 1 }),
  ];
  const order = (key: Parameters<typeof sortDesigns>[1], asc: boolean) => sortDesigns(rows, key, asc).map((r) => r.s.name);
  it("puts infeasible designs last and unreported values above them, in both directions", () => {
    expect(order("energy", true)).toEqual(["fast", "slow", "unreported", "oom"]);
    expect(order("energy", false)).toEqual(["slow", "fast", "unreported", "oom"]);
    expect(order("throughput", true)).toEqual(["slow", "unreported", "fast", "oom"]);
    expect(order("name", false)).toEqual(["unreported", "slow", "fast", "oom"]);
  });
});

describe("metrics", () => {
  const pt = point({ throughput_tps: 56.6, interactivity_tps: 14.15, step_time_ms: 70, energy_j_per_token: 3.4, system_power_w: 193, die_area_mm2: 840, system_area_mm2: 3360 });
  it("compares system power, and never lets one chip stand in for several", () => {
    expect(systemPower({ power_w: 48.3, system_power_w: 193, installed_chips: 4 })).toBe(193);
    expect(systemPower({ power_w: 66.6, installed_chips: 1 })).toBe(66.6);
    expect(systemPower({ power_w: 48.3, installed_chips: 4 })).toBeNull();
  });
  it("uses installed silicon in formulas, the scope of power", () => {
    expect(makeFormulaMetric("throughput / area")!.extract(pt, "decode")).toBeCloseTo(56.6 / 3360, 6);
    expect(makeFormulaMetric("throughput / die_area")!.extract(pt, "decode")).toBeCloseTo(56.6 / 840, 6);
  });
  it("replaces ms/J, which was 1000 / W, with energy × delay", () => {
    expect(METRIC_CATALOG.some((m) => m.unit === "ms/J")).toBe(false);
    expect(metricById("energy_delay").extract(pt, "decode")).toBeCloseTo(3.4 * 70, 6);
    expect(parseCanvasIntent("plot ms/J", [], []).setYAxis).toBe("energy_delay");
  });
  it("reports first-token time only for prefill and inter-token latency only for decode", () => {
    expect(["decode", "prefill"].map((ph) => metricById("ttft_ms").extract(pt, ph))).toEqual([null, 70]);
    expect(metricById("itl_ms").extract(pt, "decode")).toBeCloseTo(1000 / 14.15, 6);
    expect(metricById("itl_ms").extract(pt, "prefill")).toBeNull();
  });
});

it("draws a sane axis for zero, negative and missing values", () => {
  expect(linearAxis(0, 0)).toMatchObject({ min: 0, max: 1 });
  const { min, max, ticks } = linearAxis(-497, 0);
  expect(min).toBeLessThanOrEqual(-497);
  expect(max).toBe(0);
  expect(ticks.length).toBeLessThan(10);
});

it("formats small and large numbers without exponents that wrap", () => {
  expect(fmtNum(0.00658)).toBe("0.00658");
  expect(fmtNum(1_181_000)).toBe("1.18M");
  expect(fmtNum(999_999.9)).toBe("1.00M");
  expect(fmtSmall(2.79e-4)).toBe("<0.001");
  expect(fmtSmall(0)).toBe("0");
});

it("writes memory in binary units, as it is made and sold, flash and bandwidths in decimal ones", () => {
  expect([1_200_000, 206.16, 85.9, 0.016777, 0.000256].map(fmtCap)).toEqual(["1,200 TB", "192 GiB", "80 GiB", "16 MiB", "250 KiB"]);
  expect([81_700, 5324.8, 512, 4.5].map(fmtBw)).toEqual(["81.7 TB/s", "5.32 TB/s", "512 GB/s", "4.5 GB/s"]);
  expect([fmtCap(null), fmtBw(undefined)]).toEqual(["—", "—"]);
});

describe("why a design does not run", () => {
  it("is named by the server's category, and never guessed from the wording", () => {
    const badge = (infeasible_category?: string | null, refusal_reason = "KV cache fits in no memory level") => limitOf({ infeasible_category, refusal_reason }).badge;
    expect(["memory", "thermal", "topology"].map((c) => badge(c))).toEqual(["Too large", "Too hot", "Cannot be split"]);
    for (const other of ["power", "geometry", "timing", "precision", "configuration", "other", "a_later_one", null, undefined]) {
      expect(badge(other), String(other)).toBe("Infeasible");
    }
    expect(badge("geometry", "logic needs 900 mm² for compute, SRAM and out of memory")).toBe("Infeasible");
  });

  it("is never held against a design that was not evaluated", () => {
    const gap = limitOf({ infeasible_category: "unavailable", infeasible_reason: "The hardware does not state how memory level hbm serves random reads" });
    expect([gap.badge, gap.ruledOut]).toEqual(["Not evaluated", false]);
    expect(limitOf({ infeasible_category: "memory" }).ruledOut).toBe(true);
  });

  it("is the server's sentence, with the evaluator's own text where there is more of it", () => {
    const [short, full] = ["Tensor parallel 3 does not divide the model's 32 attention heads", "num_attention_heads=32 cannot be split over tp=3"];
    expect(limitOf({ infeasible_reason: short, refusal_reason: full, infeasible_category: "topology" })).toMatchObject({ reason: short, detail: full });
    expect(limitOf({ infeasible_reason: short, refusal_reason: short })).toMatchObject({ reason: short, detail: undefined });
    expect(limitOf({ refusal_reason: full }).reason).toBe(full);
    expect(limitOf({ error: "timed out" }).reason).toBe("Timed out");
    expect(limitOf({}).reason).not.toBe("");
  });
});

it("keeps local paths out of messages", () => {
  expect(cleanReason("'/home/someone/work/hf_configs/qwen3_8b' supports 40960")).toBe("'qwen3_8b' supports 40960");
  expect(cleanReason("0.07 W/mm² at 5 tok/s, see https://example.com/a/b")).toBe("0.07 W/mm² at 5 tok/s, see https://example.com/a/b");
});
