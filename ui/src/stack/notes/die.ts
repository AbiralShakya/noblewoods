import type { Note } from "../types";
import { edge } from "../sheets/die";

const N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

export const note: Note = {
  limit: "Two limits meet on this die. Area: 820 of 840 mm² are used, so nothing can be added without removing a block. Edge: every wire between HBM and the arrays crosses one 29.0 mm side, where half of metal 8 and 10 holds 27,168 wires, 1.13 TB/s at 332 MHz.",
  equations: [
    { eq: "N_wires = share × side × (1/p_M8 + 1/p_M10)", value: (ctx) => { const e = edge(ctx); return e && `${e.share} × ${N(e.side * 1000)} µm × (1/0.8${e.layers.includes("10") ? " + 1/1.6" : ""}) = ${N(e.share * e.side * 1000 * (1 / 0.8 + (e.layers.includes("10") ? 1 / 1.6 : 0)))}, used ${N(e.wires)}`; } },
    { eq: "B_bus = N_wires × f_bus / 8", value: (ctx) => { const e = edge(ctx); return e && `${N(e.wires)} × ${N(e.clock / 1e6, 1)} MHz / 8 = ${N(e.bus / 1e12, 2)} TB/s`; } },
    { eq: "side needed = 8 B_HBM / (f_bus × share × (1/p_M8 + 1/p_M10))", value: (ctx) => { const e = edge(ctx); return e && `${N(e.need / e.share, 1)} mm for ${N(e.got / 1e12, 2)} TB/s, against a side of ${N(e.side, 1)} mm`; } },
    { eq: "L_PHY = 2,048 × 8 Gb/s / density", value: (ctx) => { const e = edge(ctx); return e?.dens ? `16,384 / ${N(e.dens)} Gb/s per mm = ${N(16384 / e.dens, 2)} mm for each stack` : null; } },
  ],
  consequence: "The bus is sized at the knee. Cutting it to two thirds of its wires costs 1.2% of the speed, halving its clock costs 15%, and removing the width limit gains nothing, because arrays and SRAM ports set the time. Dropping one HBM stack returns 30 mm² (20.7 mm² of controllers and 9.4 mm² of read reorder buffer) at the same speed.",
  sweeps: [
    { change: "Bus on metal 8 only (18,112 wires, 0.75 TB/s)", edit: [["accuracy.bus_cross_section", "m8"]], result: "227.9 tok/s (−1.2%) and 289 mJ per token." },
    { change: "Bus at the array clock in place of twice that", edit: [["floorplan.bus_clock_ratio", 1]], result: "197.2 tok/s (−15%) and 267 mJ per token (−7%), 52.7 W." },
    { change: "Four matrix arrays in place of eight", set: { show: "area" }, edit: [["compute.arrays.count", 4]], result: "194.7 tok/s (−16%) and 269 mJ per token (−7%). Half the arrays, 585 mm² used." },
    { change: "Bus twice as long, 14.5 mm", edit: [["floorplan.controller_length_mm", 14.5]], result: "230.7 tok/s, unchanged, and 294 mJ per token (+2.5%). The repeaters still close the clock; each bit costs more." },
  ],
  open: "Placement is drawn, not routed, and a die 97.6% full of blocks leaves little for routing channels, clock and power. The 70% usable edge and the 50% track share are assumptions. Metal 10 also carries power. HBM on two sides would double the edge and is not modelled. A third or fourth stack is refused: four need 880 mm².",
};
