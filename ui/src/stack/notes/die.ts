import type { Note } from "../types";
import { edge } from "../sheets/die";

const N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

export const note: Note = {
  equations: [
    { eq: "N_wires = share × side × (1/p_M8 + 1/p_M10)", value: (ctx) => { const e = edge(ctx); return e && `${e.share} × ${N(e.side * 1000)} µm × (1/0.8${e.layers.includes("10") ? " + 1/1.6" : ""}) = ${N(e.share * e.side * 1000 * (1 / 0.8 + (e.layers.includes("10") ? 1 / 1.6 : 0)))}, used ${N(e.wires)}`; } },
    { eq: "B_bus = N_wires × f_bus / 8", value: (ctx) => { const e = edge(ctx); return e && `${N(e.wires)} × ${N(e.clock / 1e6, 1)} MHz / 8 = ${N(e.bus / 1e12, 2)} TB/s`; } },
    { eq: "side needed = 8 B_HBM / (f_bus × share × (1/p_M8 + 1/p_M10))", value: (ctx) => { const e = edge(ctx); return e && `${N(e.need / e.share, 1)} mm for ${N(e.got / 1e12, 2)} TB/s, against a side of ${N(e.side, 1)} mm`; } },
    { eq: "L_PHY = 2,048 × 8 Gb/s / density", value: (ctx) => { const e = edge(ctx); return e?.dens ? `16,384 / ${N(e.dens)} Gb/s per mm = ${N(16384 / e.dens, 2)} mm for each stack` : null; } },
  ],
  sweeps: [
    { change: "Bus on metal 8 only (18,112 wires, 0.75 TB/s)", edit: [["accuracy.bus_cross_section", "m8"]] },
    { change: "Bus at the array clock in place of twice that", edit: [["floorplan.bus_clock_ratio", 1]] },
    { change: "Four matrix arrays in place of eight", set: { show: "area" }, edit: [["compute.arrays.count", 4]] },
    { change: "Bus twice as long, 14.5 mm", edit: [["floorplan.controller_length_mm", 14.5]] },
  ],
};
