import type { Ctx, Note } from "../types";
import { busOf, run, setup } from "../sheets/wire";
import { n0, s3 } from "../sheets/circuitkit";

const OPT = { layer: "", repeaters: "chip", k: 8, spacing: 1, swing: "full", when: "slow" };
const bus = (f: (b: NonNullable<ReturnType<typeof busOf>>, w: ReturnType<typeof setup>) => string) => (ctx: Ctx) => { const w = setup(ctx, OPT), b = busOf(ctx, w); return b ? f(b, w) : null; };

export const note: Note = {
  equations: [
    { eq: "B = edge · ½ · Σ 1/pitch · f_bus", value: bus((b) => `${n0(b.lanes)} wires × ${n0(b.rate * 1000)} Mb/s / 8 = ${s3(b.tb)} TB/s`) },
    { eq: "t_wire = n · (driver + 0.38 r c (L/n)²)  ≤  1/f_bus − overhead", value: (ctx) => { const w = setup(ctx, OPT), s = run(w.ss, w.slow); return `${n0(s.delay)} ps ≤ ${n0(w.period)} − ${n0(w.node.overhead_ps)} = ${n0(w.budget)} ps, slow corner, neighbours opposed`; } },
    { eq: "E = (c L + repeaters) V² / 4 + flip-flops", value: bus((b, w) => `${n0(b.fj)} fJ per bit over ${s3(w.full)} mm, ${s3(b.fj / w.full)} fJ/bit/mm`) },
    { eq: "bus energy per token", value: bus((b) => `${s3(b.mj)} mJ`) },
  ],
  sweeps: [
    { change: "Bus at the array clock", edit: [["floorplan.bus_clock_ratio", 1]] },
    { change: "Bus at three times the array clock, one flip-flop midway", edit: [["floorplan.bus_clock_ratio", 3]] },
    { change: "Metal 8 alone", edit: [["accuracy.bus_cross_section", "m8"]] },
    { change: "Bus of 14.5 mm in place of 7.25", edit: [["floorplan.controller_length_mm", 14.5]] },
  ],
};
