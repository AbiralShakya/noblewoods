import type { Control, Ctx, Opt, Scene, StackView } from "../types";
import { blocks, buildPackage, heat } from "../scenes/package";

export const KINDS: Array<[string, string]> = [["interposer_25d", "2.5D, HBM beside the die"], ["microbump_3d", "3D, HBM on the die"], ["hybrid_bond_3d", "3D, SRAM die hybrid bonded"], ["interposer_4chip", "2.5D, four chips"]];
export const WIRING: Array<[string, string]> = [["derived", "Default for this package"], ["si_interposer", "Silicon interposer, 0.5 µm"], ["si_interposer_hbm", "Silicon interposer, HBM wires"], ["rdl_interposer", "RDL interposer"], ["si_bridge", "Silicon bridge (EMIB class)"], ["organic_c4", "Organic substrate, C4"]];

/** What the package and die drawings read from the chip file and the last run. */
export function chipScene(ctx: Ctx) {
  const kind: string = ctx.get<string>("package.kind", "interposer_25d"), run = ctx.run, power: Record<string, number> = {};
  if (run) {
    const step = run.summary.step_time_s, put = (k: string, j: number | null) => { power[k] = (power[k] ?? 0) + (j ?? 0) / step; };
    for (const b of run.boundaries) put(b.name === "local" ? "memory:local" : b.name === "sram" ? "memory:sram" : b.name === "hbm" ? "memory:hbm" : b.name === "memory_controller:hbm" ? "memory_controller:hbm" : "link:logic_controller_to_bank", b.actual_energy_j);
    for (const c of run.compute) put(`compute:${c.unit}`, c.actual_energy_j);
  }
  return {
    data: ctx.all.bonds, geo: run ? { ...run.geometry, power_w: power, chips: kind === "interposer_4chip" ? 4 : 1, interposer_mm2: null } : null,
    kind: KINDS.some(([k]) => k === kind) ? kind : "interposer_25d", tech: ctx.get("package.technology", "derived"),
    stacks: Math.max(1, Math.min(8, Number(ctx.get("memory.hbm.stacks", 2)) || 2)), arrays: Math.max(1, Math.min(64, Number(ctx.get("compute.arrays.count", 8)) || 8)),
  };
}
const setKind = (ctx: Ctx, k: string) => ctx.edit([["base", `design:${k}`], ["package", k === "interposer_25d" ? { kind: k, dies: 1, die_to_die: "none" } : { kind: k }], ["floorplan.controller_length_mm", k === "microbump_3d" ? undefined : 7.25]]);
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
export const chipControls = (ctx: Ctx): Control[] => [
  pick("Process", [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, "5 nm, scaling rules"], [3, "3 nm, scaling rules"]], ctx.get<string | number>("process.node", "nangate45"), (v) => ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]])),
  pick("Package", KINDS, chipScene(ctx).kind, (k) => setKind(ctx, k)),
  pick("Wiring", WIRING, chipScene(ctx).tech, (k) => ctx.edit([["package.technology", k === "derived" ? undefined : k]])),
  pick("HBM stacks", [1, 2, 3, 4].map((n) => [n, String(n)]), chipScene(ctx).stacks, (n) => ctx.edit([["memory.hbm.stacks", Number(n)]])),
  pick("Matrix arrays", [2, 4, 6, 8].map((n) => [n, String(n)]), chipScene(ctx).arrays, (n) => ctx.edit([["compute.arrays.count", Number(n)]])),
  pick("Vector banks", [1, 2, 4, 8].map((n) => [n, `${n} per array`]), ctx.get("compute.vector.banks_per_array", 8), (n) => ctx.edit([["compute.vector.banks_per_array", Number(n)]])),
  pick("Bus clock", [[1, "Same as the arrays"], [2, "Twice the arrays"]], ctx.get("floorplan.bus_clock_ratio", 1), (n) => ctx.edit([["floorplan.bus_clock_ratio", Number(n)]])),
];
const hottest = (ctx: Ctx) => { const b: any = blocks(chipScene(ctx).geo); return Math.max(0.01, ...["mxu", "vpu", "sram", "ctrl"].map((k) => b[k].w / b[k].a)); };
export const legend = (ctx: Ctx, o: Opt) => (o.power ? [`Blue is 0 and red is ${(hottest(ctx) * 1000).toFixed(0)} mW/mm². Moving and computing only: clocks, leakage and standby are not placed on blocks.`] : []);
void heat;

export const view: StackView = {
  id: "package", order: 70, title: "Package", about: "Drawn from the chip file and the engine's own areas. Select any part.", chip: true,
  options: { vx: 2, explode: 0, power: false, flow: true },
  build: (ctx, o) => buildPackage(chipScene(ctx), { ...o, max: hottest(ctx) }) as unknown as Scene,
  controls: chipControls,
  tools: (_, o, set) => [{ type: "slider", label: "Take apart", min: 0, max: 1, step: 0.02, value: o.explode, set: (explode) => set({ explode }) }, pick("Height", [[1, "True"], [2, "×2"], [5, "×5"]], o.vx, (v) => set({ vx: Number(v) })), pick("Colour by", [["part", "Part"], ["power", "Power density"]], o.power ? "power" : "part", (v) => set({ power: v === "power" })), { type: "check", label: "Data path", value: o.flow, set: (flow) => set({ flow }) }],
  facts: (ctx, o) => ({ notes: [...legend(ctx, o), "Blocks have their true areas; where they sit inside the die is ours. Bumps are drawn sparser than they are: select them for the real count."], sources: ["Areas and outlines: this run", "Layer thickness and pitch: data/packaging/technologies.json"] }),
};
