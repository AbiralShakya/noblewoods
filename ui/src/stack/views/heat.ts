import { createElement } from "react";
import type { Control, StackView } from "../types";
import { BONDS, HeatSheet, KIND, NAME, bondOf, solve, spacing, supply } from "../sheets/heat";

const N = (v: number, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const sel = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "heat", order: 78, title: "Heat and power delivery", about: "Temperature in plan and through the stack, and the supply lost between pads, both solved here from this run's power.", chip: true,
  options: { cooler: "air", bond: "file", order: "over", sites: 0 },
  sheet: (ctx, o) => createElement(HeatSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const b = bondOf(ctx), list: Control[] = [
      sel("Package", BONDS.map((x) => [KIND[x], NAME[x]]), KIND[b], (k) => ctx.edit([["base", `design:${k}`], ["package", k === KIND.side ? { kind: k, dies: 1, die_to_die: "none" } : { kind: k }], ["floorplan.controller_length_mm", k === KIND.micro ? undefined : 7.25]])),
      sel("Cooler", Object.entries(ctx.data?.coolers ?? {}).filter(([k]) => k !== "reference").map(([k, c]: any) => [k, c.label]), o.cooler, (cooler) => set({ cooler }))];
    if (b !== "side") list.push(sel("Bond layer", [["file", "Engine's materials file"], ["other", b === "micro" ? "As IBM measured" : "5.1 µm pads at 9 µm"]], o.bond, (bond) => set({ bond })));
    if (b === "micro") list.push(sel("Order", [["over", "HBM on top"], ["under", "Logic on top"]], o.order, (order) => set({ order })));
    if (ctx.data?.materials) { const { n } = spacing(ctx, o, b), pitch = supply(ctx, b).p.pitch_um; list.push({ type: "slider", label: "Pad spacing", min: 2, max: 60, step: 1, value: n, format: (v) => `${v * pitch} µm`, set: (sites) => set({ sites }) }); }
    return list;
  },
  facts: (ctx, o) => {
    const d = ctx.data; if (!d?.materials) return { warning: d?.error ?? "This step's data did not load." }; const b = bondOf(ctx), s = solve(ctx, o, b), q = spacing(ctx, o, b);
    return {
      warning: q.both > q.lim ? `Pads too far apart: the supply loses ${N(1000 * q.both)} mV and the budget is ${N(1000 * q.lim)} mV.` : undefined,
      rows: [...(s ? [["Lid, hottest", `${N(s.r.max[s.r.nz - 2])} °C`], ["Heat out over heat in, minus 1", s.r.balance.toExponential(1)]] as Array<[string, string]> : []), ["Current through one pad", `${N(1000 * q.s.j * q.cell * q.cell, 2)} mA`], ["Stored lattice, 238 mW/mm²", `${N(1000 * q.s.p.checked.grid_drop_v, 2)} mV`]],
      notes: ["Against HotSpot on two 50 W test dies this solver is 3 to 6 °C hotter, and the difference between the two 3D packages agrees within 0.1 °C. HotSpot lumps the copper beyond the die into a few nodes. A published spreading formula agrees with this solver within 2%.", "Supply loss is steady current only. Load steps, the package and electromigration usually ask for more pads.", ...(b === "micro" ? ["The materials file treats microbumps as underfill alone, 26 mm²K/W. IBM measured 8.0 at a 50 µm pitch."] : []), ...(o.cooler === "liquid" ? ["The cold plate is the datasheet's 0.011 K/W. Its lid is enlarged to 70 mm here so it covers the package."] : [])],
      sources: ["Conductivities: physical/hotspot/materials.yaml", "Coolers: physical/hotspot/cooling.yaml", "Stored HotSpot results: data/packaging/link_physics.json", d.ibm.source, "Spreading formula: S. Lee, S. Song, V. Au, K. Moran, ASME/JSME Thermal Engineering Conference, 1995", "Supply grid: OpenROAD NanGate45 metal 1, 4 and 7 stripes, data/pdn/nangate45_orfs_grid.yaml; docs/POWER_DELIVERY.md, checked there against ngspice", "NVIDIA, Hopper Architecture In-Depth, 2022: 814 mm², 700 W", ...d.published.map((x: any) => `${x.part}: ${x.source}`)],
    };
  },
};
