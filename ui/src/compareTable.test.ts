import { describe, expect, it } from "vitest";
import { METRIC_CATALOG } from "./canvasPrompt";
import {
  ACTIONS_W, FOOT_H, HEAD_H, SIDE_BY_SIDE_MIN, assignSlots, baseColumns, bestValue, columnRoom, compareColumns, listWidth, listsMetric, rowHeight,
  sortDesigns, visibleColumns,
} from "./compareTable";
import { summarizeSeries } from "./frontierSummary";
import type { FrontierPoint } from "./types";

const design = (id: string, over: Partial<FrontierPoint> = {}) => {
  const pt: FrontierPoint = {
    chip_id: id, chip_name: id, chip_short: id, batch: 64, feasible: true, throughput_tps: 480, interactivity_tps: 7.5, energy_j_per_token: 0.139,
    system_power_w: 66.6, die_area_mm2: 840, memory_bw_gb_s: 4096, memory_cap_gb: 103.08, chips: 1, installed_chips: 1, config_yaml: "", ...over,
  };
  const s = { id, name: id, short: id, points: [pt] };
  return { s, sum: summarizeSeries(s) };
};
const FAST = design("fast", { throughput_tps: 5164, energy_j_per_token: 0.259, system_power_w: 1339, die_area_mm2: 880 });
const FRUGAL = design("frugal");
const SILENT = design("silent", { throughput_tps: 326, energy_j_per_token: null });
const BROKEN = design("broken", { feasible: false });
const names = (rows: Array<{ s: { id: string } }>) => rows.map((r) => r.s.id);
const column = (id: string) => baseColumns().find((c) => c.id === id)!;

describe("columns", () => {
  it("states no quantity twice, whatever is plotted or added", () => {
    for (const { id: plotted } of METRIC_CATALOG) {
      for (const pinned of [[], [plotted], ["power_w", "energy_j_per_token", "tok_s_per_w"]]) {
        const columns = compareColumns({ phase: "decode", plotted, pinned, custom: [] });
        const stated = columns.map((c) => `${c.label} ${c.unit}`);
        expect(new Set(stated).size, `${plotted} with ${pinned}`).toBe(stated.length);
        // Energy per token already says what tok/s/W says, so plotting that adds nothing.
        if (plotted !== "tok_s_per_w" || pinned.includes(plotted)) expect(listsMetric(columns, plotted), plotted).toBe(true);
      }
    }
  });

  it("keeps the column that already states what the user asked for", () => {
    const columns = compareColumns({ phase: "decode", plotted: "tok_s_per_w", pinned: ["memory_bw_gb_s"], custom: [] });
    expect(columns.map((c) => c.id)).toEqual(baseColumns().map((c) => c.id));
    const [throughput, memory] = [column("throughput"), columns.find((c) => c.id === "memBw")!];
    expect(memory.pinned).toBe(true);
    expect(visibleColumns(columns, throughput.width + memory.width).map((c) => c.id)).toEqual(["throughput", "memBw"]);
  });

  it("drops the least important columns first and never reorders the rest", () => {
    const all = baseColumns();
    expect(visibleColumns(all, 1e4)).toEqual(all);
    const shown = visibleColumns(all, all.slice(0, 4).reduce((w, c) => w + c.width, 0));
    expect(shown.map((c) => c.id)).toEqual(["throughput", "interactivity", "energy", "power"]);
    expect(visibleColumns(all, 0).map((c) => c.id)).toEqual(["throughput"]);
  });

  it("calls a value best only where one value can be", () => {
    const sums = [FAST.sum, FRUGAL.sum, SILENT.sum];
    expect(bestValue(column("throughput"), sums)).toBe(5164);
    expect(bestValue(column("energy"), sums)).toBeCloseTo(139);
    expect(bestValue(column("area"), sums)).toBeNull();               // more silicon is a choice, not a result
    expect(bestValue(column("throughput"), [FAST.sum])).toBeNull();
    expect(bestValue(column("throughput"), [FAST.sum, FAST.sum])).toBeNull();
  });
});

it("sorts what cannot run last, and what a value is missing from just above, in both directions", () => {
  const rows = [BROKEN, SILENT, FRUGAL, FAST];
  expect(names(sortDesigns(rows, "energy", true))).toEqual(["frugal", "fast", "silent", "broken"]);
  expect(names(sortDesigns(rows, "energy", false))).toEqual(["fast", "frugal", "silent", "broken"]);
  expect(names(sortDesigns(rows, "name", true))).toEqual(["fast", "frugal", "silent", "broken"]);
  expect(names(sortDesigns(rows, "a metric no longer listed", false))).toEqual(["fast", "frugal", "silent", "broken"]);
});

describe("room", () => {
  // 1440×900 without the bars above the workspace.
  const room = 900 - 110 - HEAD_H - FOOT_H;

  it("shows up to 12 designs on a laptop screen without scrolling", () => {
    for (let n = 1; n <= 12; n++) expect(rowHeight(room, n) * n, `${n} designs`).toBeLessThanOrEqual(room);
    expect(rowHeight(room, 2)).toBe(132);           // two designs do not stretch over the whole height
    expect(rowHeight(room, 30)).toBe(56);           // and many stay readable
  });

  it("gives the table what its columns need and leaves the chart the rest", () => {
    const columns = baseColumns();
    for (const pane of [SIDE_BY_SIDE_MIN, 1024, 1440]) {
      const list = listWidth(pane, null, columns);
      expect(pane - list, `chart at ${pane}`).toBeGreaterThanOrEqual(400);
      expect(visibleColumns(columns, columnRoom(list)).length, `columns at ${pane}`).toBeGreaterThanOrEqual(3);
    }
    // A wide screen widens the chart, not the gaps between columns.
    expect(listWidth(2560, null, columns)).toBe(listWidth(1920, null, columns));
  });

  it("keeps a dragged divider where both sides can be read", () => {
    const columns = baseColumns();
    expect(listWidth(1440, 5000, columns)).toBe(1100);
    expect(columnRoom(listWidth(1440, 0, columns))).toBe(columns[0].width);
    expect(listWidth(1440, 700, columns)).toBe(700);
    expect(ACTIONS_W).toBeGreaterThanOrEqual(24);     // the row buttons keep a full target
  });
});

it("keeps every design's color while others come and go", () => {
  const first = assignSlots(new Map(), ["a", "b", "c"]);
  expect([...first]).toEqual([["a", 0], ["b", 1], ["c", 2]]);
  const without = assignSlots(first, ["a", "c"]);
  expect(without.get("c")).toBe(2);
  const back = assignSlots(without, ["d", "a", "c"]);
  expect([back.get("a"), back.get("c"), back.get("d")]).toEqual([0, 2, 1]);
});
