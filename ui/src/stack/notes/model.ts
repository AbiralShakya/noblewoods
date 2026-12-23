import type { Ctx, Note } from "../types";
import { flopsPerToken, folding } from "../sheets/model";

const fold = (ctx: Ctx, op: string) => (ctx.run ? folding({ ...ctx, data: ctx.all.model }, ctx.run, 0, op) : null), us = (v: number) => `${(1e6 * v).toFixed(1)} µs`;

export const note: Note = {
  limit: "Attention sets the pace of every layer, at 924 µs of 1,870 µs. Each 64 × 32 tile of keys or values takes 8 cycles to load and is used by 4 query rows, so the arrays wait for half of the cycles.",
  equations: [
    { eq: "tiles = copies × ⌈K / 64⌉ × ⌈N / 32⌉ × 2", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.copies} × ${f.down} × ${f.across} for keys, as many for values = ${f.folds.toLocaleString("en-US")}`; } },
    { eq: "t = tiles / arrays × max(M, 64 / load rate) / f", value: (ctx) => { const f = fold(ctx, "attention"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "the same for the query projection", value: (ctx) => { const f = fold(ctx, "q_proj"); return f && `${f.folds.toLocaleString("en-US")} / ${f.arrays} × max(${f.m}, ${f.load}) / ${(f.hz / 1e6).toFixed(0)} MHz = ${us(f.seconds)}; the engine has ${us(f.engine)}`; } },
    { eq: "FLOP per byte = Σ FLOP / Σ HBM bytes", value: (ctx) => { const F = flopsPerToken({ ...ctx, data: ctx.all.model }, "decode", ctx.workload.context), r = ctx.run, B = r?.boundaries.find((b) => b.name === "hbm")?.bytes_per_step; return F && r && B ? `${(F / 1e9).toFixed(1)} GFLOP / ${(B / r.tokens_per_step / 1e9).toFixed(2)} GB = ${((F * r.tokens_per_step) / B).toFixed(1)}` : null; } },
  ],
  consequence: "The loader is matched to the rows that reuse a tile. At 16 rows a cycle a key tile loads in 4 cycles, as long as its 4 query rows take, and attention falls from 924 to 689 µs a layer. Products with weights see 16 rows a tile and gain nothing.",
  sweeps: [
    { change: "One HBM stack and a 16-row loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "Attention 24.8 ms a step against 33.3. The arrays' part of it falls from 31.5 to 17.3 ms and the SRAM at the arrays, 23.6 ms, sets the pace. 263.4 tok/s." },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]], result: "Attention stays at 33.3 ms, although it has half of the arrays. 194.7 tok/s." },
    { change: "Training step in place of decoding", set: { show: "train" }, result: "One sequence of 1,024 tokens: 5.58 s forward and 6.20 s backward, with 5.32 GB of activations kept between them. The backward pass does twice the FLOP at 94% of the bf16 peak and the forward pass runs at 52%." },
  ],
  open: "With eight arrays the engine's plan for attention takes 145,408 array cycles a layer and reads the cache twice. The tiling needs 65,536, the analytic mapper gives 65,984, and four arrays take the same 145,408 with one read. If the plan split the tiles over all eight arrays, the arrays' 31.5 ms could halve. That step has not been run. In training, the fused feed-forward product takes 3.43 s and a product of the same size without fusion 1.37 s, because the engine puts a fused product's SRAM traffic after its arithmetic. The forward time may be about 2 s too long.",
};
