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
  consequence: "Put the same 32,768 multipliers in taller columns. At 128 rows a sum absorbs 128 products between two SRAM visits, the port demand per multiply-add halves, and the step runs at 329 tok/s in place of 263. The loader must then write 16 rows a clock: at 8, BF16 attention tiles, with M = 4, wait for their weights and the tall arrays are slower than the square ones, 251 tok/s. For a single user they are slower too, 55 against 67 tok/s.",
  sweeps: [
    { change: "4 arrays of 128 × 64, 16 rows loaded per clock", edit: [["compute.arrays.count", 4], ["compute.arrays.shape", [128, 64]], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "328.5 tok/s (+25%), 217.7 mJ per token (−6%)" },
    { change: "4 rows of weights per clock in place of 8", edit: [["compute.arrays.weight_load.rows_per_cycle", 4]], result: "225.0 tok/s (−14%), 266.7 mJ per token (+15%). INT8 tiles still load within M; BF16 attention tiles, with M = 4, do not." },
    { change: "Weight row written in all columns at once, no delay registers", edit: [["accuracy.weight_load", "together"]], result: "77.1 tok/s (−71%), 678 mJ per token (+192%). Tiles start 71 clocks apart in INT8 and 53 in BF16." },
    { change: "8 × 8 dot-product tiles, 32 rows per clock", edit: [["accuracy.weight_load", "dot_tiles"], ["compute.arrays.weight_load.rows_per_cycle", 32]], result: "272.0 tok/s (+3%), 219.1 mJ per token (−6%)" },
  ],
  open: "A BF16 sum can be read again only 3R + 2 clocks after it was started, and these runs leave that wait out. Our register-level model shows that attention needs 2 separate sums for each output block on 64 rows and 4 on 128, 2 and 6 KB more an array. With one, the speeds would be about 200 tok/s in place of 263 and 143 in place of 329. The options sum_readback and sums_per_block put the wait and the copies into a run. Loading 16 rows a clock into 64 × 64 arrays is refused: the skewed loader's delay registers bring the logic die to 847.6 mm² against 840 mm². Meshes above 8 × 8 are composed from a routed block, not routed. The small buffer that lets sums wait for the port is not in the area.",
};
