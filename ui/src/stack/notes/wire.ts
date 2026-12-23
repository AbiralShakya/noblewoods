import type { Ctx, Note } from "../types";
import { busOf, run, setup } from "../sheets/wire";
import { n0, s3 } from "../sheets/circuitkit";

const OPT = { layer: "", repeaters: "chip", k: 8, spacing: 1, swing: "full", when: "slow" };
const bus = (f: (b: NonNullable<ReturnType<typeof busOf>>, w: ReturnType<typeof setup>) => string) => (ctx: Ctx) => { const w = setup(ctx, OPT), b = busOf(ctx, w); return b ? f(b, w) : null; };

export const note: Note = {
  limit: "The number of wires that fit across one die edge sets the bandwidth from HBM into the die. Both HBM stacks sit on one 29.0 mm side. Half the tracks of metal 8 and metal 10 there are 27,168 wires, 1.13 TB/s at the bus clock, against 4.1 TB/s at the HBM pins.",
  equations: [
    { eq: "B = edge · ½ · Σ 1/pitch · f_bus", value: bus((b) => `${n0(b.lanes)} wires × ${n0(b.rate * 1000)} Mb/s / 8 = ${s3(b.tb)} TB/s`) },
    { eq: "t_wire = n · (driver + 0.38 r c (L/n)²)  ≤  1/f_bus − overhead", value: (ctx) => { const w = setup(ctx, OPT), s = run(w.ss, w.slow); return `${n0(s.delay)} ps ≤ ${n0(w.period)} − ${n0(w.node.overhead_ps)} = ${n0(w.budget)} ps, slow corner, neighbours opposed`; } },
    { eq: "E = (c L + repeaters) V² / 4 + flip-flops", value: bus((b, w) => `${n0(b.fj)} fJ per bit over ${s3(w.full)} mm, ${s3(b.fj / w.full)} fJ/bit/mm`) },
    { eq: "bus energy per token", value: bus((b) => `${s3(b.mj)} mJ`) },
  ],
  consequence: "Run the bus faster than the arrays rather than wider. Twice the array clock takes repeaters of size 6 in place of 2 and 481 fJ per bit in place of 441, and gives 231 tok/s against 197. The die edge has no room for a wider bus on these two layers.",
  sweeps: [
    { change: "Bus at the array clock", edit: [["floorplan.bus_clock_ratio", 1]], result: "197.2 tok/s (−14.5%), 267.3 mJ per token (−6.9%). The engine then reads the KV cache once per step, not twice: 17.3 GB from HBM against 26.9." },
    { change: "Bus at three times the array clock, one flip-flop midway", edit: [["floorplan.bus_clock_ratio", 3]], result: "230.7 tok/s unchanged, 287.3 mJ per token. The arrays and SRAM set the time beyond twice the clock." },
    { change: "Metal 8 alone", edit: [["accuracy.bus_cross_section", "m8"]], result: "227.9 tok/s (−1.2%), 288.7 mJ per token (+0.5%), 18,112 wires" },
    { change: "Bus of 14.5 mm in place of 7.25", edit: [["floorplan.controller_length_mm", 14.5]], result: "230.7 tok/s unchanged, 294.3 mJ per token (+2.5%)" },
  ],
  open: "The repeaters close 1,569 ps at the slow corner, but the chip file slows the array clock 1.92 times for that corner and the bus follows it to 3,012 ps. The bus is derated twice, so its bandwidth could be 1.9 times higher. The sweep at three times the clock shows that this workload would not go faster. Metal 10 lanes are priced as metal 8, and the clock tree of a bus spread over the die is not counted.",
};
