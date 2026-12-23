import type { Ctx, Note } from "../types";
import { flopsPerToken, folding } from "../sheets/model";

const fold = (ctx: Ctx, op: string) => (ctx.run ? folding({ ...ctx, data: ctx.all.model }, ctx.run, 0, op) : null), us = (v: number) => `${(1e6 * v).toFixed(1)} µs`;

export const note: Note = {
  equations: [
    { eq: "tiles = copies × ⌈K / 64⌉ × ⌈N / 32⌉ × 2", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.copies} × ${f.down} × ${f.across} for keys, as many for values = ${f.folds.toLocaleString("en-US")}`; } },
    { eq: "t = tiles / arrays × max(M, 64 / load rate) / f", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "the same for the query projection", value: (ctx) => { const f = fold(ctx, "q_proj"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "FLOP per byte = Σ FLOP / Σ HBM bytes", value: (ctx) => { const F = flopsPerToken({ ...ctx, data: ctx.all.model }, "decode", ctx.workload.context), r = ctx.run, B = r?.boundaries.find((b) => b.name === "hbm")?.bytes_per_step; return F && r && B ? `${(F / 1e9).toFixed(1)} GFLOP / ${(B / r.tokens_per_step / 1e9).toFixed(2)} GB = ${((F * r.tokens_per_step) / B).toFixed(1)}` : null; } },
  ],
  sweeps: [
    { change: "One HBM stack and a 16-row loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]] },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]] },
    { change: "Training step in place of decoding", set: { show: "train" } },
  ],
};
