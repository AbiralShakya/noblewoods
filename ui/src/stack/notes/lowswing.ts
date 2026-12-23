import type { Ctx, Note } from "../types";
import { breakEven, crossing, margins, onBus, price } from "../sheets/lowswing";
import { n0, s3 } from "../sheets/circuitkit";

const O = { node: 45, length: 7.25, swing: 0.3, size: 2.5, activity: 0.5 };
const bus = (f: (b: NonNullable<ReturnType<typeof onBus>>, d: any) => string) => (ctx: Ctx) => { const b = onBus(ctx, O); return b ? f(b, ctx.data) : null; };

export const note: Note = {
  equations: [
    { eq: "E_low = (a/2) c L V V_sw + E_clk", value: (ctx) => { const p = price(ctx.data, O); return `${s3(p.low)} fJ at 7.25 mm, against ${s3(p.full_fj)} fJ at full swing`; } },
    { eq: "L* = E_clk / ((a/2) c V (V (1 + o) − V_sw))", value: (ctx) => { const b = breakEven(ctx.data, O), cross = crossing(ctx.data, O); return `${s3(b.clk)} fJ / (0.25 × ${n0(b.c)} fF/mm × ${s3(b.V)} V × ${s3(b.V * (1 + b.over) - O.swing)} V) = ${s3(b.L)} mm by hand${cross ? `; the solved links cross at ${s3(cross)} mm` : ""}`; } },
    { eq: "margin = V_sw/2 − settling − noise − reference error ≥ z σ", value: bus((b, d) => { const m = margins(price(d, O), O, b.lanes); return `${s3(m.left)} mV = ${s3(m.z)} σ, ${s3(m.need)} σ needed for ${n0(m.count)} comparators`; }) },
    { eq: "bus energy per token", value: bus((b) => `${s3(b.mj)} mJ at full swing, ${s3(b.lowMj)} mJ at 300 mV`) },
  ],
  sweeps: [
    { change: "Wire of 1.81 mm", set: { length: 1.8125 } },
    { change: "5% of bits changing over 7.25 mm", set: { activity: 0.05 } },
    { change: "Receiver of minimum size", set: { size: 1 } },
    { change: "Bandwidth left with a shield per lane, as the bus at the array clock", edit: [["floorplan.bus_clock_ratio", 1]] },
  ],
};
