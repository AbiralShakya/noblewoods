import type { Ctx, Note } from "../types";
import { breakEven, margins, onBus, price } from "../sheets/lowswing";
import { n0, s3 } from "../sheets/circuitkit";

const O = { node: 45, length: 7.25, swing: 0.3, size: 2.5, activity: 0.5 };
const bus = (f: (b: NonNullable<ReturnType<typeof onBus>>, d: any) => string) => (ctx: Ctx) => { const b = onBus(ctx, O); return b ? f(b, ctx.data) : null; };

export const note: Note = {
  limit: "The clocked receiver sets the floor. A StrongARM of 2.5 times minimum size, its strobe buffer and its hold latch use 113 fJ on every clock whether or not the bit changes, so at 50% activity the solved 300 mV link needs 2.8 mm of 45 nm wire before it uses less energy than a repeated full-swing one. The formula for L* leaves out the repeaters' steps and gives 2.5 mm.",
  equations: [
    { eq: "E_low = (a/2) c L V V_sw + E_clk", value: (ctx) => { const p = price(ctx.data, O); return `${s3(p.low)} fJ at 7.25 mm, against ${s3(p.full_fj)} fJ at full swing`; } },
    { eq: "L* = E_clk / ((a/2) c V (V (1 + o) − V_sw))", value: (ctx) => { const b = breakEven(ctx.data, O); return `${s3(b.clk)} fJ / (0.25 × ${n0(b.c)} fF/mm × ${s3(b.V)} V × ${s3(b.V * (1 + b.over) - O.swing)} V) = ${s3(b.L)} mm`; } },
    { eq: "margin = V_sw/2 − settling − noise − reference error ≥ z σ", value: bus((b, d) => { const m = margins(price(d, O), O, b.lanes); return `${s3(m.left)} mV = ${s3(m.z)} σ, ${s3(m.need)} σ needed for ${n0(m.count)} comparators`; }) },
    { eq: "bus energy per token", value: bus((b) => `${s3(b.mj)} mJ at full swing, ${s3(b.lowMj)} mJ at 300 mV`) },
  ],
  consequence: "On this bus the two are nearly even. Low swing would save 2.6 of 232 mJ per token, 1.1%, but a grounded shield beside every lane takes half the tracks at the die edge. That leaves 0.56 TB/s, and a bus of that bandwidth makes the step 1.0% longer. We keep full swing, whose margin does not rest on an assumed mismatch. Low swing pays where tracks are spare and the wire is longer than about 3 mm.",
  sweeps: [
    { change: "Wire of 1.81 mm", set: { length: 1.8125 }, result: "149 fJ per bit against 104 at full swing (+43%)" },
    { change: "5% of bits changing over 7.25 mm", set: { activity: 0.05 }, result: "128 fJ per bit against 57 at full swing: the comparator is clocked for bits that do not change" },
    { change: "Receiver of minimum size", set: { size: 1 }, result: "156 fJ per bit in place of 215, but the margin is 5.2 σ where 6.3 are needed: 0.6% of dies would have a failing lane" },
    { change: "Bandwidth left with a shield per lane, as the bus at the array clock", edit: [["floorplan.bus_clock_ratio", 1]], result: "0.564 TB/s: 260.3 tok/s (−1.0%)" },
  ],
  open: "Threshold mismatch is assumed at 2.0 mV·µm, since the design kit gives none. At 3.0 the margin falls to 5.1 σ and some receivers of the bus would fail. The low rail is a linear regulator, which spends the full 1.1 V on every charge. A switched regulator would cut the wire term by up to 3.7 times and the formula's break-even from 2.5 to 2.0 mm.",
};
