import { createElement } from "react";
import type { Control, StackView } from "../types";
import { chip } from "../scenes/chip";
import { DieSheet, edge } from "../sheets/die";

const N = (v: number, d = 0) => v.toLocaleString("en-US", { maximumFractionDigits: d });
const sel = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "die", order: 72, title: "Die floorplan", about: "The logic die to scale, and the edge that faces HBM as a budget.", chip: true,
  options: { show: "area" },
  sheet: (ctx, o) => createElement(DieSheet, { ctx, o }),
  controls: (ctx, o, set) => [
    sel("Blocks show", [["area", "Area"], ["power", "Power density"], ["busy", "Time busy"]], o.show, (show) => set({ show })),
    sel("Matrix arrays", [2, 4, 6, 8].map((n) => [n, String(n)]), chip(ctx).count, (n) => ctx.edit([["compute.arrays.count", Number(n)]])),
    sel("Vector banks", [1, 2, 4, 8].map((n) => [n, `${n} per array`]), ctx.get("compute.vector.banks_per_array", 1), (n) => ctx.edit([["compute.vector.banks_per_array", Number(n)]])),
    sel("HBM stacks", [1, 2].map((n) => [n, String(n)]), ctx.get("memory.hbm.stacks", 2), (n) => ctx.edit([["memory.hbm.stacks", Number(n)]])),
    sel("Bus clock", [[1, "Same as the arrays"], [2, "Twice the arrays"]], ctx.get("floorplan.bus_clock_ratio", 1), (n) => ctx.edit([["floorplan.bus_clock_ratio", Number(n)]])),
    sel("Bus layers", [["m8", "Metal 8"], ["m8_m10", "Metal 8 and 10"]], ctx.get("accuracy.bus_cross_section", "m8_m10"), (v) => ctx.edit([["accuracy.bus_cross_section", v]])),
  ],
  facts: (ctx) => {
    const e = edge(ctx); if (!e) return { notes: ["Block areas come from the first run."] };
    return {
      rows: [["Bus wires", N(e.wires)], ["Bus clock", `${N(e.clock / 1e6, 1)} MHz`], ["Track pitch, metal 8 and 10", "0.8 and 1.6 µm"], ["Edge of one HBM4 stack, package wires", e.phy ? `${N(e.phy / Math.max(1, e.stacks), 2)} mm` : "none, stacked"], ["Edge the bus would need", `${N(e.need / e.share, 1)} mm of die side`]],
      equations: ["wires = 8 × bandwidth / bus clock", "tracks = share × side × (1/0.8 + 1/1.6) per µm", "PHY edge = 2,048 × 8 Gb/s / density"],
      notes: ["With both stacks on one side every bus wire crosses that side. Stacks on two sides would double the edge; the engine does not model that.", "Metal 10 also carries power, which this count ignores."],
      sources: ["Areas, powers and bandwidths: this run", "Pitch and share of each layer: vlsr/presets/fabric/routes.yaml, vlsr/fabric_routes.py; NanGate45 LEF", "Usable edge, 70%: vlsr/presets/fabric/catalog.yaml, an assumption", "HBM4 outline 14.2 × 11 mm: JESD270-4, as in this repository's HBM4 tier", ...ctx.data.published.slice(0, 2).map((x: any) => `${x.part}: ${x.source}`)],
    };
  },
};
