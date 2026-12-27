/// <reference types="vite/client" />
import { parse } from "yaml";
import { describe, expect, it } from "vitest";
import { PRESET_GEOMETRY, archClassFromName, detectArch, solveTemps, toFabricTopo, type FloorplanDie } from "./archClassifier";
import { clampSplitRatio, dockTabInLayout, type DockLayout, type DockZone } from "./components/DockWorkspace";
import { drawn, planOf } from "./components/PackagePlan";
import { lensTop } from "./parts";
import type { EvaluateResponse } from "./types";

const presetFiles = import.meta.glob<string>("../../vlsr/presets/hw/**/*.yaml", { query: "?raw", import: "default", eager: true });

/** An evaluate response the way the server sends it: chip presets carry no die list, stack count or topology. */
function response(hw: string, raw: Record<string, unknown>, over: Partial<EvaluateResponse> = {}): EvaluateResponse {
  return {
    ok: true,
    resolved_yaml: `hardware:\n  extends: ${hw}\nworkload:\n  model: qwen3_8b\n`,
    headline: {},
    raw_summary: { dies: [], chips: 1, network_topology: null, floorplan_geometry: null, thermal: {}, ...raw },
    ...over,
  };
}
const SRAM = { technology: "sram", attachment: "on_die" };
const hbm = (technology: string, instances: number | null = null) => ({ technology, attachment: "package_25d", instances });
const mi300x = (raw = {}) => response("amd_mi300x", { memory: { lds: SRAM, infinity_cache: { technology: "sram", attachment: "stacked_3d" }, hbm3: hbm("hbm3") }, ...raw });
const b200 = (raw = {}) => response("nvidia_b200", { memory: { smem: SRAM, hbm: hbm("hbm3e") }, ...raw });

describe("package geometry", () => {
  it("states what the preset files state", () => {
    const words: Record<string, number> = { one: 1, two: 2 };
    const seen: string[] = [];
    for (const [path, text] of Object.entries(presetFiles)) {
      const id = path.split("/").pop()!.replace(".yaml", "");
      const spec = parse(text);
      const row = PRESET_GEOMETRY[id];
      seen.push(id);
      expect(row, id).toBeDefined();
      expect(row.topology, id).toBe((spec.system.interconnect ?? spec.system.between).topology);
      const tier = Object.values((spec.memory ?? spec.tiers) as Record<string, { technology?: string; instances?: number }>).find((m) => m.technology?.startsWith("hbm"));
      expect(row.hbmStacks, id).toBe(spec.meta?.installed_hbm?.stack_count ?? tier?.instances ?? undefined);
      const layout: string = spec.package?.layout ?? "";
      const dies = /^(\w+) (?:XCDs|reticle-limited GPU dies|identical compute dies)/.exec(layout)?.[1];
      expect(row.computeDies, id).toBe(dies ? words[dies] ?? Number(dies) : 1);
      const base = /on (\d+) IODs/.exec(layout)?.[1];
      expect(row.ioDies, id).toBe(base ? Number(base) : undefined);
    }
    expect(seen.sort()).toEqual(Object.keys(PRESET_GEOMETRY).sort());
  });

  it("reads MI300X as 8 compute dies on 4 base dies with 8 stacks", () => {
    const d = detectArch(mi300x());
    expect(d).toMatchObject({ arch: "chiplets", computeDies: 8, ioDies: 4, stackCount: 8, topo: "full_mesh" });
  });

  it("reads B200 as 2 compute dies with 8 stacks", () => {
    const d = detectArch(b200());
    expect(d).toMatchObject({ arch: "chiplets", computeDies: 2, ioDies: 0, stackCount: 8, topo: "nvswitch" });
  });

  it("prefers what the evaluator resolved, then the configuration, over the preset", () => {
    expect(detectArch(b200({ network_topology: "ring", memory: { hbm: hbm("hbm3e", 12) } }))).toMatchObject({ topo: "ring", stackCount: 12 });
    const edited = "hardware:\n  extends: nvidia_b200\n  system: {interconnect: {topology: torus2d}}\n  meta: {installed_hbm: {stack_count: 6}}\n";
    expect(detectArch({ ...b200(), resolved_yaml: edited })).toMatchObject({ topo: "torus2d", stackCount: 6 });
  });

});

it("reads every topology the hardware schema allows", () => {
  expect(["ring", "torus2d", "torus3d", "switch", "mesh2d", "fully_connected"].map(toFabricTopo))
    .toEqual(["ring", "torus2d", "torus3d", "nvswitch", "mesh2d", "full_mesh"]);
  expect(toFabricTopo(null)).toBeNull();
});

it("detects the package, not the tray, however many chips there are", () => {
  for (const chips of [1, 4, 8, 72]) {
    expect(detectArch(b200({ chips })).arch).toBe("chiplets");
    expect(detectArch(b200({ chips, network_topology: "switch" })).arch).toBe("chiplets");
  }
});

const block = (id: string, role: string, x: number, y: number, w: number, h: number) => ({ id, base_id: id, role, x_mm: x, y_mm: y, width_mm: w, height_mm: h });
const hbmDie: FloorplanDie = {
  name: "logic", width_mm: 32, height_mm: 26,
  blocks: [
    block("array/0", "mxu", 6, 1, 9, 6), block("array/1", "mxu", 6, 14, 9, 6), block("phy/hbm/0", "wire", 0, 7, 1.35, 8),
    block("phy/hbm/1", "wire", 30.65, 7, 1.35, 8), block("sram/sram/0/0", "sram", 1.5, 1.7, 4, 5),
  ],
};
const plan = (die: FloorplanDie, raw: Record<string, unknown> = {}) => response("fabric_hbm", {
  dies: [{ name: "logic", role: "logic", count: 1 }], floorplan_geometry: { dies: [die] },
  memory: { sram: SRAM, hbm: { technology: "hbm3_12high", attachment: "hbm_interposer", instances: 2 } }, ...raw,
});

describe("the plan of a package", () => {
  const areas = (over = {}) => ({ snapshot: { area_breakdown: { compute_mm2: 733, sram_mm2: 49, other_mm2: 58, total_die_mm2: 840, off_die_memory_mm2: 312.4, array_count: 5, ...over } } });

  it("places a floorplan's blocks as stated, y = 0 at the south edge", () => {
    const { parts, width, height } = planOf(plan(hbmDie))!;
    expect([width, height]).toEqual([32, 26]);
    expect(parts).toHaveLength(hbmDie.blocks.length);
    expect(parts.find((x) => x.id === "array/0")).toMatchObject({ x: 6, y: 26 - 1 - 6, w: 9, h: 6 });
  });

  it("draws a die without a floorplan by area, and says that places are not known", () => {
    const got = planOf(response("chip:nw45_vlsr2", { dies: [{ name: "logic", role: "logic", count: 1 }], memory: { sram: SRAM, hbm: { technology: "hbm4_declared", attachment: "hbm_rdl", instances: 2 } }, ...areas() }))!;
    for (const part of got.parts) expect(part.w * part.h, part.id).toBeCloseTo(part.role === "memory" ? part.mm2 - part.w * (part.id === "memory/0" ? Math.sqrt(840) * 0.03 : 0) : part.mm2, 3);
    expect(got.parts.filter((x) => x.role === "memory")).toHaveLength(2);
    expect(got.parts.filter((x) => x.role === "compute"), "arrays are not counted out in a picture that does not know where they are").toHaveLength(1);
    expect(got.basis).toContain("not modelled");
  });

  it("draws each compute die of a package once, and names what it cannot draw", () => {
    const got = planOf(b200({ snapshot: { area_breakdown: { total_die_mm2: 1600 } } }))!;
    expect(got.dies.map((d) => d.w * d.h)).toEqual([expect.closeTo(800), expect.closeTo(800)]);
    expect(got.parts).toEqual([]);
    expect([got.basis, got.missing]).toEqual(["Areas to scale. How the die is divided is not reported", "HBM3e: footprint not reported, not drawn"]);
    expect(planOf(b200())).toBeNull();
  });

  it("lights the part a row is about, and no part for time that no block spends", () => {
    const got = planOf(plan(hbmDie))!;
    expect(drawn(got, "mxu").map((x) => x.id)).toEqual(["array/0", "array/1"]);
    expect(drawn(got, lensTop("bottleneck", { ...b200(), binding_chain: [{ id: "k", label: "Kernel launch / host", share_pct: 60, time_ms: 1 }] })!.role)).toEqual([]);
  });

  it("carries a solved temperature on the block it was solved for", () => {
    const { parts } = planOf(plan(hbmDie, { thermal: { model: "hotspot", block_temperature_c: { block0: 45, block1: 60 } } }))!;
    expect(parts.map((x) => x.tempC)).toEqual([45, 60, undefined, undefined, undefined]);
  });
});

describe("solved temperatures", () => {
  const solved = (temps: Record<string, number>, more = {}) => ({ thermal: { model: "hotspot", ambient_c: 35, limit_c: 85, block_temperature_c: temps, ...more } });

  it("belong to arrayed blocks by the name they repeat", () => {
    const arrayed = { ...hbmDie, blocks: [...hbmDie.blocks, { ...block("tile[0,1]", "mxu", 20, 2, 3, 3), base_id: "tile" }] };
    expect(solveTemps(solved({ "array/1": 60, tile: 45, block0: 80 }), arrayed).byBlock).toEqual({ "array/1": 60, "tile[0,1]": 45 });
  });

  it("are not matched by number where memory is bonded onto the die", () => {
    const memory = { dram: { technology: "bonded_dram", attachment: "hybrid_sedram", instances: 1 } };
    expect(solveTemps({ ...solved({ block0: 60 }), memory }, hbmDie).byBlock).toEqual({});
    expect(solveTemps({ ...solved({ "array/0": 60 }), memory }, hbmDie).byBlock).toEqual({ "array/0": 60 });
  });

  it("belong to parts by name where the solver names them", () => {
    const layers = [{ name: "hbm/0/die/3", kind: "die", peak_c: 72 }, { name: "slice4", kind: "layer", peak_c: 99 }];
    const { byRole } = solveTemps(solved({ "memory:hbm": 70, "compute:mxu": 60, "memory:sram": 50 }, { layer_temperatures_c: layers }), null);
    expect(byRole).toEqual({ memory: 72, mxu: 60, sram: 50 });
    expect(solveTemps(solved({ block0: 25 }, { fixed_junction_c: 25 }), null)).toEqual({ byBlock: {}, byRole: {} });
  });
});

it("reads Groq as one SRAM die, by name and from its result", () => {
  expect(archClassFromName("groq_tsp", "Groq TSP")).toBe("sram_die");
  expect(detectArch(response("groq_tsp", { memory: { sram: SRAM } })).arch).toBe("sram_die");
});

describe("dock", () => {
  const tab = (id: string) => ({ id, kind: "design" as const, title: id });
  const two = (a: string[], b: string[]): DockLayout => ({
    groups: [{ id: "g1", tabs: a.map(tab), activeTabId: a[0] }, { id: "g2", tabs: b.map(tab), activeTabId: b[0] }],
    splitDir: "horizontal", splitRatio: 0.3, activeGroupId: "g1",
  });
  const tabs = (l: DockLayout) => l.groups.map((g) => g.tabs.map((t) => t.id));

  it.each<[DockZone, string, string, string[][]]>([
    ["bottom", "vertical", "a", [["b"], ["a"]]],
    ["right", "horizontal", "a", [["b"], ["a"]]],
    ["left", "horizontal", "a", [["a"], ["b"]]],
    ["bottom", "vertical", "b", [["a"], ["b"]]],
    ["left", "horizontal", "b", [["b"], ["a"]]],
  ])("docks a pane's only tab at the %s edge (%s) and keeps both panes", (zone, dir, id, panes) => {
    const [from, to] = id === "a" ? ["g1", "g2"] : ["g2", "g1"];
    const next = dockTabInLayout(two(["a"], ["b"]), from, id, to, zone);
    expect(tabs(next)).toEqual(panes);
    expect(next).toMatchObject({ splitDir: dir, splitRatio: 0.5, activeGroupId: from });
  });

  it("still merges on a drop in the middle, and moves one of several tabs", () => {
    expect(tabs(dockTabInLayout(two(["a"], ["b"]), "g1", "a", "g2", "center"))).toEqual([["b", "a"]]);
    expect(tabs(dockTabInLayout(two(["a", "c"], ["b"]), "g1", "a", "g2", "bottom"))).toEqual([["c"], ["b", "a"]]);
  });

  it("keeps panes wide enough to read, and splits a small window evenly", () => {
    expect(clampSplitRatio(0.1, 1000, "horizontal")).toBeCloseTo(0.28);
    expect(clampSplitRatio(0.95, 1000, "horizontal")).toBeCloseTo(0.72);
    expect(clampSplitRatio(0.1, 2000, "horizontal")).toBeCloseTo(0.22);
    expect(clampSplitRatio(0.1, 400, "horizontal")).toBe(0.5);
  });
});
