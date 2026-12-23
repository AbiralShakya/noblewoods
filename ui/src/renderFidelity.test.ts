/// <reference types="vite/client" />
import { parse } from "yaml";
import { describe, expect, it } from "vitest";
import { PRESET_GEOMETRY, archClassFromName, detectArch, solveTemps, toFabricTopo, type FabricTopo, type FloorplanDie } from "./archClassifier";
import { clampSplitRatio, dockTabInLayout, type DockLayout, type DockZone } from "./components/DockWorkspace";
import { buildCallouts, compileHardware, computeDiePlaces, drawnRole, drawsBinding, layoutFloorplan, stackSlots, thermalNote, topoLabel } from "./components/HardwareStage3D";
import { lensTop, type StageLens } from "./parts";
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

type Compiled = ReturnType<typeof compileHardware>;
/** Stacks are the distinct places HBM or GDDR devices sit. */
const stacksIn = (c: Compiled) =>
  new Set(c.prims.filter((p) => p.pattern === "hbm" || p.pattern === "dram3d").map((p) => `${p.x.toFixed(3)},${p.y.toFixed(3)}`)).size;
const logicDies = (c: Compiled) => c.prims.filter((p) => p.role === "logic");
const overlaps = (boxes: Array<{ x: number; y: number; w: number; d: number }>) =>
  boxes.some((a, i) => boxes.slice(i + 1).some((b) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 - 1e-9 && Math.abs(a.y - b.y) < (a.d + b.d) / 2 - 1e-9));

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

  it("draws MI300X as 8 compute dies on 4 base dies with 8 stacks", () => {
    const d = detectArch(mi300x());
    expect(d).toMatchObject({ arch: "chiplets", computeDies: 8, ioDies: 4, stackCount: 8, topo: "full_mesh" });
    const c = compileHardware(d);
    expect(logicDies(c)).toHaveLength(8);
    expect(c.prims.filter((p) => p.role === "sram" && p.tier === 1.6)).toHaveLength(4);
    expect(stacksIn(c)).toBe(8);
  });

  it("draws B200 as 2 compute dies with 8 stacks", () => {
    const d = detectArch(b200());
    expect(d).toMatchObject({ arch: "chiplets", computeDies: 2, ioDies: 0, stackCount: 8, topo: "nvswitch" });
    const c = compileHardware(d);
    expect(logicDies(c)).toHaveLength(2);
    expect(stacksIn(c)).toBe(8);
  });

  it("prefers what the evaluator resolved, then the configuration, over the preset", () => {
    expect(detectArch(b200({ network_topology: "ring", memory: { hbm: hbm("hbm3e", 12) } }))).toMatchObject({ topo: "ring", stackCount: 12 });
    const edited = "hardware:\n  extends: nvidia_b200\n  system: {interconnect: {topology: torus2d}}\n  meta: {installed_hbm: {stack_count: 6}}\n";
    expect(detectArch({ ...b200(), resolved_yaml: edited })).toMatchObject({ topo: "torus2d", stackCount: 6 });
  });

  it.each([1, 2, 5, 6, 8, 12, 16])("draws all %i stacks, apart from each other", (n) => {
    for (const arch of ["hbm25d", "chiplets", "gddr_board"] as const) expect(stacksIn(compileHardware({ arch, stackCount: n })), arch).toBe(n);
    const slots = stackSlots(n);
    expect(slots).toHaveLength(n);
    expect(overlaps(slots.map((s) => ({ x: s.side, y: s.y, w: 0.8, d: s.d })))).toBe(false);
  });

  it("tiles compute dies without overlap", () => {
    for (let n = 2; n <= 16; n++) {
      const places = computeDiePlaces(n);
      expect(places).toHaveLength(n);
      expect(overlaps(places)).toBe(false);
    }
  });
});

describe("tray links", () => {
  const tray = (topo: FabricTopo, chips: number) => compileHardware({ arch: "rack", topo, chips });
  const links = (topo: FabricTopo, chips: number) => tray(topo, chips).wires.filter((w) => !w.revealOnExplode);
  const switches = (c: Compiled) => c.prims.filter((p) => p.pattern === "switch").length;

  it("reads every topology the hardware schema allows", () => {
    expect(["ring", "torus2d", "torus3d", "switch", "mesh2d", "fully_connected"].map(toFabricTopo))
      .toEqual(["ring", "torus2d", "torus3d", "nvswitch", "mesh2d", "full_mesh"]);
    expect(toFabricTopo(null)).toBeNull();
    expect([topoLabel("nvswitch", "nvidia_b200"), topoLabel("nvswitch", "cerebras_wse3"), topoLabel("full_mesh", "amd_mi300x")])
      .toEqual(["NVSwitch", "Switched", "XGMI full mesh"]);
  });

  it.each([2, 4, 8])("joins every pair of %i fully connected chips once, without a switch", (n) => {
    expect(links("full_mesh", n)).toHaveLength((n * (n - 1)) / 2);
    expect(switches(tray("full_mesh", n))).toBe(0);
  });

  it("wires every chip to every switch", () => {
    expect(switches(tray("nvswitch", 8))).toBe(2);
    expect(links("nvswitch", 8)).toHaveLength(16);
  });

  it("keeps switch traces attached at both ends when exploded", () => {
    for (const chips of [2, 4, 8]) {
      const risers = new Set(tray("nvswitch", chips).wires.filter((w) => w.revealOnExplode).map((w) => w.pts[0].slice(0, 2).join()));
      for (const w of links("nvswitch", chips)) for (const end of [w.pts[0], w.pts[w.pts.length - 1]]) expect(risers).toContain(end.slice(0, 2).join());
    }
  });

  it("counts the links of the direct topologies on 2×4 nodes", () => {
    expect([links("mesh2d", 8), links("torus3d", 8), links("ring", 8)].map((l) => l.length)).toEqual([10, 12, 8]);
  });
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

describe("custom floorplan", () => {
  it("draws y = 0 at the south edge, nearest the viewer, and x = 0 at the west", () => {
    const { blocks, dieW, dieD } = layoutFloorplan({ name: "logic", width_mm: 20, height_mm: 10, blocks: [block("array/0", "mxu", 0, 0, 4, 2), block("array/1", "mxu", 16, 8, 4, 2)] });
    expect(blocks[0].y + blocks[0].d / 2).toBeCloseTo(dieD / 2);
    expect(blocks[0].x - blocks[0].w / 2).toBeCloseTo(-dieW / 2);
    expect(blocks[1].y - blocks[1].d / 2).toBeCloseTo(-dieD / 2);
    const drawn = compileHardware(detectArch(plan(hbmDie))).prims;
    expect(drawn.find((p) => p.label === "array/0")!.y).toBeGreaterThan(drawn.find((p) => p.label === "array/1")!.y);
  });

  it("puts one stack beside each HBM interface and nowhere else", () => {
    expect(stacksIn(compileHardware(detectArch(plan(hbmDie))))).toBe(2);
    const lpddr = { ...hbmDie, blocks: hbmDie.blocks.map((b) => ({ ...b, id: b.id.replace("hbm", "lpddr"), base_id: b.base_id.replace("hbm", "lpddr") })) };
    const { prims } = compileHardware(detectArch(plan(lpddr, { memory: { lpddr: { technology: "lpddr5", attachment: "lpddr_board", instances: 16 } } })));
    expect(prims.filter((p) => p.role === "memory" || p.pattern === "interposer")).toHaveLength(0);
  });

  it("keeps stacks and traces at the edge of the die that has the interface", () => {
    const wide: FloorplanDie = { name: "logic", width_mm: 32, height_mm: 1, blocks: [block("phy/hbm/0", "wire", 0, 0.1, 1, 0.8), block("phy/hbm/1", "wire", 14, 0.9, 4, 0.1)] };
    const { stacks, dieW, dieD } = layoutFloorplan(wide);
    expect(stacks.map((s) => s.edge)).toEqual(["west", "north"]);
    expect(stacks[0].x + stacks[0].w / 2).toBeLessThan(-dieW / 2);
    expect(stacks[1].y + stacks[1].d / 2).toBeLessThan(-dieD / 2);
    const traces = compileHardware(detectArch(plan(wide))).wires.filter((w) => !w.revealOnExplode);
    expect(traces).toHaveLength(6);
    for (const [x, y] of traces.map((w) => w.pts[0])) {
      expect(Math.abs(x)).toBeLessThanOrEqual(dieW / 2 + 1e-9);
      expect(Math.abs(y)).toBeLessThanOrEqual(dieD / 2 + 1e-9);
    }
  });

  it("labels only parts the plan has, at the place they are", () => {
    const callouts = (die: FloorplanDie) => buildCallouts(detectArch(plan(die)), plan(die), "mxu");
    expect(callouts(hbmDie).map((c) => c.role)).toEqual(["mxu", "memory", "sram", "wire"]);
    expect(callouts({ ...hbmDie, blocks: [hbmDie.blocks[0]] }).map((c) => c.role)).toEqual(["mxu"]);
    const withVector = { ...hbmDie, blocks: [...hbmDie.blocks, block("vector/0", "vpu", 20, 2, 3, 3)] };
    const at = layoutFloorplan(withVector).blocks.find((b) => b.id === "vector/0")!;
    expect(callouts(withVector).find((c) => c.role === "vpu")!.anchor.slice(0, 2)).toEqual([at.x, at.y]);
  });
});

describe("solved temperatures", () => {
  const solved = (temps: Record<string, number>, more = {}) => ({ thermal: { model: "hotspot", ambient_c: 35, limit_c: 85, block_temperature_c: temps, ...more } });
  const heats = (r: EvaluateResponse) => Object.fromEntries(compileHardware(detectArch(r)).prims.filter((p) => p.label).map((p) => [p.label, p.heat]));

  it("colors floorplan blocks from the solver's numbering, in plan order", () => {
    // block5 on is filler silicon and memory dies, here hotter than anything on the plan.
    const h = heats(plan(hbmDie, solved({ block0: 45, block1: 60, block4: 55, block5: 80 })));
    expect(h["array/0"]).toBeCloseTo(0.2);
    expect(h["array/1"]).toBeCloseTo(0.5);
    expect(h["sram/sram/0/0"]).toBeCloseTo(0.4);
    expect(h["phy/hbm/0"]).toBeUndefined();
    const r = plan(hbmDie, solved({ block0: 45, block1: 60 }));
    expect(thermalNote(detectArch(r), r)).toBe("2 of 5 blocks reported");
  });

  it("colors floorplan blocks by name, and arrayed blocks by the name they repeat", () => {
    const arrayed = { ...hbmDie, blocks: [...hbmDie.blocks, { ...block("tile[0,1]", "mxu", 20, 2, 3, 3), base_id: "tile" }] };
    const h = heats(plan(arrayed, solved({ "array/1": 60, tile: 45, block0: 80 })));
    expect(h["array/1"]).toBeCloseTo(0.5);
    expect(h["tile[0,1]"]).toBeCloseTo(0.2);
    expect(h["array/0"]).toBeUndefined();
  });

  it("does not trust the numbering where memory is bonded onto the die", () => {
    const memory = { dram: { technology: "bonded_dram", attachment: "hybrid_sedram", instances: 1 } };
    expect(solveTemps({ ...solved({ block0: 60 }), memory }, hbmDie).byBlock).toEqual({});
    expect(solveTemps({ ...solved({ "array/0": 60 }), memory }, hbmDie).byBlock).toEqual({ "array/0": 60 });
  });

  it("colors only the arrays of a chip without a plan: the package peak may be in the memory", () => {
    const r = b200({ ...solved({ block0: 60, block5: 80 }), chips: 8 });
    const d = detectArch(r);
    for (const arch of [d.arch, "rack"] as const) {
      const hot = compileHardware({ ...d, arch }).prims.filter((p) => p.heat != null);
      expect(hot.length).toBeGreaterThan(0);
      for (const p of hot) expect([p.role, p.heat]).toEqual(["mxu", 0.5]);
    }
    expect(thermalNote(d, r)).toBe("Matrix arrays only");
    const hotMemory = { ...r, headline: { peak_temp_c: 80 } };
    const arrays = buildCallouts(d, hotMemory, "mxu").find((c) => c.role === "mxu")!;
    expect(arrays.sub).toContain("60.0 °C");
    expect(arrays.sub).not.toContain("80");
  });

  it("colors parts by name where the solver names them", () => {
    const layers = [{ name: "hbm/0/die/3", kind: "die", peak_c: 72 }, { name: "slice4", kind: "layer", peak_c: 99 }];
    const { byRole } = solveTemps(solved({ "memory:hbm": 70, "compute:mxu": 60, "memory:sram": 50 }, { layer_temperatures_c: layers }), null);
    expect(byRole).toEqual({ memory: 72, mxu: 60, sram: 50 });
  });

  it("colors nothing that was not solved, and says so", () => {
    const none = b200(solved({}));
    expect(compileHardware(detectArch(none)).prims.some((p) => p.heat != null)).toBe(false);
    expect(thermalNote(detectArch(none), none)).toBe("Temperatures not solved");
    const peak = { ...none, headline: { peak_temp_c: 71 } };
    expect(thermalNote(detectArch(peak), peak)).toBe("Peak 71.0 °C · not reported by part");
    expect(solveTemps(solved({ block0: 25 }, { fixed_junction_c: 25 }), null)).toEqual({ byBlock: {}, byRole: {} });
  });
});

describe("what the drawing lights", () => {
  const time = (label: string, share_pct: number) => ({ id: label, label, share_pct, time_ms: share_pct });
  const tiers = [
    { tier: "smem", technology: "sram", location: "on_die", capacity_gb: 0.0168, bandwidth_gb_s: 2000 },
    { tier: "hbm", technology: "hbm3e", location: "package_25d", capacity_gb: 193.27, bandwidth_gb_s: 7700 },
  ];
  const withChain = (...labels: string[]) => ({ ...b200(), memory_table: tiers, binding_chain: labels.map((l, i) => time(l, 63.6 / (i + 1))) });
  /** The lit labels: for what a tab puts first, or for the row under the pointer. */
  const lit = (r: EvaluateResponse, lens: StageLens = "bottleneck", focus = lensTop(lens, r)) => {
    const d = detectArch(r);
    return buildCallouts(d, r, drawnRole(compileHardware(d), focus?.role ?? null), "", focus, lens).filter((c) => c.hot).map((c) => `${c.label}: ${c.sub}`);
  };

  it("is the block that limits the step, under the table's own name for it", () => {
    expect(lit(withChain("Matrix arrays", "SRAM bandwidth"))).toEqual(["MATRIX ARRAYS: 63.6% of step"]);
    // This package draws no separate vector units: they are inside the compute dies.
    expect(lit(withChain("Vector unit integer add"))).toEqual(["VECTOR UNIT INTEGER ADD: 63.6% of step"]);
  });

  it("says how fast the limiting memory is, which the table does not", () => {
    expect(lit(withChain("HBM3e pin rate"))).toEqual(["HBM3E: 193 GB · 7.7 TB/s"]);
    expect(lit(withChain("SRAM bandwidth"))).toEqual(["ON-DIE SRAM: 16.8 MB · 2 TB/s"]);
  });

  it("names and measures the SRAM that limits the step, on a chip with two", () => {
    const two = [{ tier: "local", technology: "sram", location: "on_die", capacity_gb: 0.0021, bandwidth_gb_s: 340 }, { tier: "sram", technology: "sram", location: "on_die", capacity_gb: 0.0168, bandwidth_gb_s: 680 }, tiers[1]];
    const r = { ...b200(), memory_table: two, binding_chain: [{ ...time("Local SRAM bandwidth", 76.7), id: "local_bandwidth" }, { ...time("Shared SRAM bandwidth", 22), id: "sram_bandwidth" }] };
    expect(lit(r)).toEqual(["LOCAL SRAM: 2.1 MB · 340 GB/s"]);
    expect(lit({ ...r, binding_chain: [r.binding_chain[1], r.binding_chain[0]] })).toEqual(["SHARED SRAM: 16.8 MB · 680 GB/s"]);
  });

  it("lights nothing for time that no block spends", () => {
    expect(lit(withChain("Kernel launch / host", "Matrix arrays"))).toEqual([]);
    expect([drawsBinding("nvidia_b200", "NVIDIA B200", "Kernel launch / host"), drawsBinding("nvidia_b200", "NVIDIA B200", "HBM3e pin rate")]).toEqual([false, true]);
  });

  it("follows the tab: energy in its own words, area over all of the compute", () => {
    const r = {
      ...plan(hbmDie, { snapshot: { area_breakdown: { compute_mm2: 453, sram_mm2: 221, other_mm2: 166, total_die_mm2: 840 } } }),
      binding_chain: [time("Matrix arrays", 60)], energy_breakdown: [{ label: "HBM4 devices", mj_per_token: 41, share_pct: 41 }],
    };
    expect(lit(r, "energy")).toEqual(["HBM4 DEVICES: 41.0% of energy"]);
    expect(lit(r, "floorplan")).toEqual(["COMPUTE: 53.9% of die"]);
    expect(lit(withChain("Matrix arrays"), "memory")).toEqual(["HBM: 193 GB · 7.7 TB/s"]);
  });

  it("lights no other block for a memory that is not drawn", () => {
    const wafer = response("cerebras_wse3", { memory: { sram: SRAM } });
    const memoryx = { tier: "memoryx", technology: "hybrid_dram_flash", location: "off_package", capacity_gb: 1_200_000, bandwidth_gb_s: 150 };
    expect(lit({ ...wafer, memory_table: [...tiers.slice(0, 1), memoryx] }, "memory")).toEqual([]);
    expect(lit({ ...wafer, memory_table: tiers.slice(0, 1) }, "memory")).toHaveLength(1);
  });

  it("follows the pointer to any row", () => {
    const r = withChain("HBM3e pin rate");
    expect(lit(r, "bottleneck", { role: "mxu", row: { label: "Matrix arrays", note: "3.1% of step" } })).toEqual(["MATRIX ARRAYS: 3.1% of step"]);
    expect(lit(r, "energy", { role: null, row: { label: "Static (leakage, standby)", note: "7.0% of energy" } })).toEqual([]);
  });
});

it("draws Groq as one SRAM die, by name and from its result", () => {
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
