import { createElement } from "react";
import type { Control, Ctx, StackView } from "../types";
import { asap5 } from "../sheets/kit";
import { PackageSheet, pack } from "../sheets/package";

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
  pick("Process", [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, asap5(ctx) ? "5 nm, ASAP5, an estimate" : "5 nm, scaling rules"], [3, "3 nm, scaling rules"]], ctx.get<string | number>("process.node", "nangate45"), (v) => ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]])),
  pick("Package", KINDS, chipScene(ctx).kind, (k) => setKind(ctx, k)),
  pick("Wiring", WIRING, chipScene(ctx).tech, (k) => ctx.edit([["package.technology", k === "derived" ? undefined : k]])),
  pick("HBM stacks", [1, 2, 3, 4].map((n) => [n, String(n)]), chipScene(ctx).stacks, (n) => ctx.edit([["memory.hbm.stacks", Number(n)]])),
  pick("Matrix arrays", [2, 4, 6, 8].map((n) => [n, String(n)]), chipScene(ctx).arrays, (n) => ctx.edit([["compute.arrays.count", Number(n)]])),
  pick("Vector banks", [1, 2, 4, 8].map((n) => [n, `${n} per array`]), ctx.get("compute.vector.banks_per_array", 8), (n) => ctx.edit([["compute.vector.banks_per_array", Number(n)]])),
  pick("Bus clock", [[1, "Same as the arrays"], [2, "Twice the arrays"]], ctx.get("floorplan.bus_clock_ratio", 1), (n) => ctx.edit([["floorplan.bus_clock_ratio", Number(n)]])),
];

export const view: StackView = {
  id: "package", order: 70, title: "Package", about: "The package cut open at the edge of the logic die, both axes to one scale.", chip: true,
  options: {},
  sheet: (ctx, o) => createElement(PackageSheet, { ctx, o }),
  controls: (ctx) => chipControls(ctx).filter((c) => ["Package", "Wiring", "HBM stacks"].includes(c.label)),
  facts: (ctx) => {
    const p = pack(ctx), run = ctx.run, at = run?.boundaries.find((b) => b.name === "hbm_attachment"), N = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
    return {
      rows: [["Wiring", p.name], ["Bump pitch and height", `${p.pitch} and ${p.bump} µm`], ["Bump sites", `${N(1e6 / p.pitch ** 2)} per mm²`], ["Energy of one HBM lane", at?.energy_per_bit_j ? `${(at.energy_per_bit_j * 1e12).toFixed(3)} pJ/bit` : "run to see"]],
      notes: ["The gap of 0.6 mm between dies is assumed. Through-silicon vias are not drawn: no pitch for them is in the data.", "Lateral position of the HBM PHY inside its base die is not modelled; the engine charges a 4 mm route."],
      sources: ["Pitches, heights and thicknesses, each marked published or assumed: data/packaging/technologies.json", "HBM stack: physical/hotspot/materials.yaml, hbm_stack; Samsung 12-high package 720 µm, TechInsights 37 µm dice, Samsung 7 µm gaps", "D. Turker Melek et al., IEEE JSSC 2026, doi.org/10.1109/JSSC.2026.3651425", "D. Kehlet (Intel), The Advanced Interface Bus, white paper, 2018, Table 2", "On-Package Memory with UCIe, 2025: 0.9 pJ/b from the authors' HBM3 implementation", "AMD, Hot Chips 33, 2021: 9 µm bond pitch of 3D V-Cache; Wuu et al., ISSCC 2022, doi.org/10.1109/ISSCC42614.2022.9731565", "UCIe-3D energy at 9 µm: Das Sharma et al., Nature Electronics, 2024"],
    };
  },
};
