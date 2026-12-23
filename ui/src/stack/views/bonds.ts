import type { Scene, StackView } from "../types";
import { buildBonds, contact } from "../scenes/bonds";

export const view: StackView = {
  id: "bonds", order: 60, title: "Bumps and bonds", about: "Three ways to join two dies, on one scale. Dimensions are from cited data.",
  options: { micro: 36, hybrid: 9, esd: 5, vdd: 1.1, focus: "all" },
  build: (ctx, o) => buildBonds({ data: ctx.data }, o) as unknown as Scene,
  controls: (_, o, set) => [
    { type: "slider", label: "Hybrid bond pitch", min: 1, max: 10, step: 1, value: o.hybrid, unit: "µm", set: (hybrid) => set({ hybrid }) },
    { type: "slider", label: "Microbump pitch", min: 20, max: 50, step: 2, value: o.micro, unit: "µm", set: (micro) => set({ micro }) },
    { type: "slider", label: "ESD protection", min: 0, max: 30, step: 1, value: o.esd, unit: "V", set: (esd) => set({ esd }) },
    { type: "select", label: "Supply", options: [[1.1, "1.1 V (45 nm)"], [0.7, "0.7 V (7 nm)"]], value: o.vdd, set: (v) => set({ vdd: Number(v) }) },
  ],
  tools: (_, o, set, look, scene) => [{ type: "select", label: "Zoom to", options: [["all", "All"], ["c4", "C4"], ["micro", "Microbump"], ["hybrid", "Hybrid bond"]], value: o.focus, set: (focus) => { set({ focus }); if (scene) look(scene.focus[focus]); } }],
  facts: (ctx, o) => {
    const a = contact(ctx.data, "micro", o.micro, o.esd, o.vdd), h = contact(ctx.data, "hybrid", o.hybrid, o.esd, o.vdd);
    return {
      rows: [["Contacts per mm², microbump", Math.round(a.sites).toLocaleString()], ["Contacts per mm², hybrid", Math.round(h.sites).toLocaleString()], ["Energy, microbump", `${a.fj.toFixed(2)} fJ/bit`], ["Energy, hybrid", `${h.fj.toFixed(2)} fJ/bit`], ["ESD share, hybrid", `${((100 * h.esd) / (h.pad + h.esd)).toFixed(0)}%`]],
      equations: ["C = 2 (C_pad + C_ESD)", "E = C V² / 4   per random bit"],
      notes: ["The two pads and their ESD cells only. Clocking and receivers are not included, and published full links cost many times more."],
      sources: ["Pad capacitance: FasterCap field solutions, data/fastercap", "Dimensions: data/packaging/technologies.json", "ESD cells: docs/ESD.md"],
    };
  },
};
