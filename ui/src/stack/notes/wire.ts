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
  consequence: "Do not widen this bus. A step moves 17.3 GB over it, 15.3 ms of the 60.8, and the SRAM ports set the time. At the array clock it needs repeaters of size 2 in place of 6 and 441 fJ per bit in place of 481, and the step is 1.0% longer.",
  sweeps: [
    { change: "Bus at the array clock", edit: [["floorplan.bus_clock_ratio", 1]], result: "260.3 tok/s (−1.0%), 232.8 mJ per token (+0.3%). The bits cost less and the longer step costs more." },
    { change: "Bus at three times the array clock, one flip-flop midway", edit: [["floorplan.bus_clock_ratio", 3]], result: "263.0 tok/s unchanged, 232.2 mJ per token." },
    { change: "Metal 8 alone", edit: [["accuracy.bus_cross_section", "m8"]], result: "262.1 tok/s (−0.3%), 232.4 mJ per token (+0.1%), 18,112 wires" },
    { change: "Bus of 14.5 mm in place of 7.25", edit: [["floorplan.controller_length_mm", 14.5]], result: "263.0 tok/s unchanged, 236.6 mJ per token (+1.9%)" },
  ],
  open: "The repeaters close 1,569 ps at the slow corner, but the chip file slows the array clock 1.92 times for that corner and the bus follows it to 3,012 ps. The bus is derated twice, so its bandwidth could be 1.9 times higher. The sweep at three times the clock shows that this workload would not go faster. Metal 10 lanes are priced as metal 8, and the clock tree of a bus spread over the die is not counted.",
};
