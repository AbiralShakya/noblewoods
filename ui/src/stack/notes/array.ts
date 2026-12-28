import type { Ctx, Note, Opt } from "../types";
import { busyAt, plan, type Plan } from "../sheets/array";
import { chosen } from "../views/array";
import { s3 } from "../sheets/circuitkit";

const with_ = (f: (p: Plan) => string) => (ctx: Ctx, o?: Opt) => { const p = plan(ctx, chosen(ctx, { op: "", m: 4, k: 12, n: 12, ...o })); return ctx.run && p.hz && !p.os ? f(p) : null; };

export const note: Note = {
  equations: [
    { eq: "T_sum = 8 B · M · C · (F − 1) / F / port", value: with_((p) => `8 × ${p.M} × ${p.C} × ${p.folds - 1}/${p.folds} / ${s3(p.port)} B = ${s3(p.sums)} clocks`) },
    { eq: "T_array = max(M, R / rows loaded per clock)", value: with_((p) => `max(${p.M}, ${p.R}/${p.n}) = ${s3(Math.max(p.M, p.load))} clocks`) },
    { eq: "output fold = max(F · T_array + fill, F · T_sum)", value: with_((p) => { const a = p.arrayClk / p.outs, b = p.sumsClk / p.outs; return `max(${s3(a)}, ${s3(b)}) = ${s3(Math.max(a, b))} clocks`; }) },
    { eq: "use = F · M / output fold", value: with_((p) => `${(100 * busyAt(p, p.M)).toFixed(0)}% of peak multiply-adds`) },
  ],
  sweeps: [
    { change: "4 arrays of 128 × 64, 16 rows loaded per clock", edit: [["compute.arrays.count", 4], ["compute.arrays.shape", [128, 64]], ["compute.arrays.weight_load.rows_per_cycle", 16]] },
    { change: "4 rows of weights per clock in place of 8", edit: [["compute.arrays.weight_load.rows_per_cycle", 4]] },
    { change: "Weight row written in all columns at once, no delay registers", edit: [["accuracy.weight_load", "together"]] },
    { change: "8 × 8 dot-product tiles, 32 rows per clock", edit: [["accuracy.weight_load", "dot_tiles"], ["compute.arrays.weight_load.rows_per_cycle", 32]] },
  ],
};
