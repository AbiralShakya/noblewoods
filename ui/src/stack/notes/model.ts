import type { Ctx, Note } from "../types";
import { flopsPerToken, folding } from "../sheets/model";

const fold = (ctx: Ctx, op: string) => (ctx.run ? folding({ ...ctx, data: ctx.all.model }, ctx.run, 0, op) : null), us = (v: number) => `${(1e6 * v).toFixed(1)} µs`;

export const note: Note = {
  limit: "SRAM at the arrays sets the pace of attention, 688 µs of a layer's 1,630 µs. Each score moves about 103 bytes through its port: the score itself, its exponential, its probability, and the running maximum and sum. The arrays need 481 µs for the same scores.",
  equations: [
    { eq: "tiles = copies × ⌈K / 64⌉ × ⌈N / 32⌉ × 2", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.copies} × ${f.down} × ${f.across} for keys, as many for values = ${f.folds.toLocaleString("en-US")}`; } },
    { eq: "t = tiles / arrays × max(M, 64 / load rate) / f", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "the same for the query projection", value: (ctx) => { const f = fold(ctx, "q_proj"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "FLOP per byte = Σ FLOP / Σ HBM bytes", value: (ctx) => { const F = flopsPerToken({ ...ctx, data: ctx.all.model }, "decode", ctx.workload.context), r = ctx.run, B = r?.boundaries.find((b) => b.name === "hbm")?.bytes_per_step; return F && r && B ? `${(F / 1e9).toFixed(1)} GFLOP / ${(B / r.tokens_per_step / 1e9).toFixed(2)} GB = ${((F * r.tokens_per_step) / B).toFixed(1)}` : null; } },
  ],
  consequence: "A faster loader now helps little. At 16 rows a cycle a key tile loads in 4 cycles, as long as its 4 query rows take, but attention falls only from 688 to 637 µs a layer, because the SRAM port still has every score to move. Products with weights see 16 rows a tile and gain nothing.",
  sweeps: [
    { change: "One HBM stack and a 16-row loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "Attention 22.9 ms a step against 24.8. 271.8 tok/s." },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]], result: "Attention rises from 24.8 to 33.3 ms, and the arrays set its pace in place of the SRAM. 194.7 tok/s." },
    { change: "Training step in place of decoding", set: { show: "train" }, result: "One sequence of 1,024 tokens: 3.90 s forward and 6.20 s backward, with 5.32 GB of activations kept between them. The backward pass does twice the FLOP at 94% of the bf16 peak and the forward pass runs at 74%." },
  ],
  open: "The hand count for keys and values is 65,536 array cycles a layer. The engine's plan takes 79,872, because it drains the array 64 times between blocks of keys. The engine does not check how soon a partial sum can be read back. In our register-level model of one array, attention keeps its pace only with 2 separate sums for each output block; with one, the step would give 200 tok/s in place of 263. The table of token mixers was run before this attention plan was adopted and is being rerun.",
};
