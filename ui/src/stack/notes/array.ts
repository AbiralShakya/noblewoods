import type { Ctx, Note } from "../types";
import { busyAt, plan, type Plan } from "../sheets/array";
import { chosen } from "../views/array";
import { s3 } from "../sheets/circuitkit";

const with_ = (f: (p: Plan) => string) => (ctx: Ctx) => { const p = plan(ctx, chosen(ctx, { op: "", m: 4, k: 12, n: 12 })); return ctx.run && p.hz && !p.os ? f(p) : null; };

export const note: Note = {
  limit: "On the largest products the array waits for the SRAM port that holds its partial sums. A 64-row column returns every sum to SRAM after 64 products, 512 B a clock per array, and the port moves 256 B a clock at one access per array clock, so half of the multiplier slots stay empty.",
  equations: [
    { eq: "T_sum = 8 B · M · C · (F − 1) / F / port", value: with_((p) => `8 × ${p.M} × ${p.C} × ${p.folds - 1}/${p.folds} / ${s3(p.port)} B = ${s3(p.sums)} clocks`) },
    { eq: "T_array = max(M, R / rows loaded per clock)", value: with_((p) => `max(${p.M}, ${p.R}/${p.n}) = ${s3(Math.max(p.M, p.load))} clocks`) },
    { eq: "output fold = max(F · T_array + fill, F · T_sum)", value: with_((p) => { const a = p.arrayClk / p.outs, b = p.sumsClk / p.outs; return `max(${s3(a)}, ${s3(b)}) = ${s3(Math.max(a, b))} clocks`; }) },
    { eq: "use = F · M / output fold", value: with_((p) => `${(100 * busyAt(p, p.M)).toFixed(0)}% of peak multiply-adds`) },
  ],
  consequence: "Put the same 32,768 multipliers in taller columns. At 128 rows a sum absorbs 128 products between two SRAM visits, the port demand per multiply-add halves, and the step runs at 329 tok/s in place of 231. The loader must then write 16 rows a clock. At 8, BF16 attention tiles, with M = 4, wait for their weights and the gain shrinks to 251 tok/s.",
  sweeps: [
    { change: "4 arrays of 128 × 64, 16 rows loaded per clock", edit: [["compute.arrays.count", 4], ["compute.arrays.shape", [128, 64]], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "328.5 tok/s (+42%), 217.7 mJ per token (−24%)" },
    { change: "4 rows of weights per clock in place of 8", edit: [["compute.arrays.weight_load.rows_per_cycle", 4]], result: "178.2 tok/s (−23%), 299.4 mJ per token (+4%). INT8 tiles still load within M; BF16 attention tiles, with M = 4, do not." },
    { change: "Weight row written in all columns at once, no delay registers", edit: [["accuracy.weight_load", "together"]], result: "71.9 tok/s (−69%), 704.5 mJ per token (+145%). Tiles start 71 clocks apart in INT8 and 53 in BF16." },
    { change: "8 × 8 dot-product tiles, 32 rows per clock", edit: [["accuracy.weight_load", "dot_tiles"], ["compute.arrays.weight_load.rows_per_cycle", 32]], result: "264.6 tok/s (+15%), 248.2 mJ per token (−14%)" },
  ],
  open: "Loading 16 rows a clock into 64 × 64 arrays is refused: the skewed loader's delay registers bring the logic die to 847.6 mm² against 840 mm². Meshes above 8 × 8 are composed from a routed block, not routed. The small buffer that lets sums wait for the port is not in the area.",
};
