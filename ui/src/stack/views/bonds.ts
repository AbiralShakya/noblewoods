import { createElement } from "react";
import type { StackView } from "../types";
import { BondsSheet } from "../sheets/bonds";

export const view: StackView = {
  id: "bonds", order: 60, title: "Bumps and bonds", about: "Three ways to join two dies: geometry to one scale, the load on a driver, the die area they take and the temperature they add.",
  options: { micro: 36, hybrid: 9, esd: "own", vdd: 1.1, rate: 1, heat: 0.5, focus: "micro" },
  sheet: (ctx, o, set) => createElement(BondsSheet, { ctx, o, set }),
  controls: (_, o, set) => [
    { type: "slider", label: "Hybrid bond pitch", min: 1, max: 10, step: 1, value: o.hybrid, unit: "µm", set: (hybrid) => set({ hybrid }) },
    { type: "slider", label: "Microbump pitch", min: 20, max: 50, step: 2, value: o.micro, unit: "µm", set: (micro) => set({ micro }) },
    { type: "select", label: "ESD protection", options: [["own", "30 V bumps, 5 V hybrid"], ["30", "30 V for all"], ["5", "5 V for all"], ["0", "None"]], value: o.esd, set: (esd) => set({ esd }) },
    { type: "select", label: "Rate per contact", options: [[0.5, "0.5 Gb/s"], [1, "1 Gb/s"], [2, "2 Gb/s"], [4, "4 Gb/s"], [8, "8 Gb/s"]], value: o.rate, set: (v) => set({ rate: Number(v) }) },
    { type: "slider", label: "Heat through the joint", min: 0.1, max: 2, step: 0.1, value: o.heat, unit: "W/mm²", set: (heat) => set({ heat }) },
    { type: "select", label: "Supply", options: [[1.1, "1.1 V (45 nm)"], [0.7, "0.7 V (7 nm)"]], value: o.vdd, set: (v) => set({ vdd: Number(v) }) },
  ],
  facts: () => ({
    notes: ["Pad capacitance is a field solution at each pitch. ESD load is 0.83 fF per volt of charged-device rating, from one 45 nm cell at 5 V, scaled in proportion."],
    sources: ["Pad capacitance: FasterCap field solutions, data/fastercap", "Pitch and gap: data/packaging/technologies.json (Intel Foveros Direct 3D brief, 2025; Intel AIB white paper, 2018)", "ESD cells: docs/ESD.md", "Heat: docs/results/engine_fixes.md, section 9 (IBM microbumps at 50 µm; imec hybrid bond)"],
  }),
};
