import type { Ctx, Note } from "../types";

const top = (c: Ctx, k: number) => { const r = c.run; if (!r) return null; const s = [...r.operations.by_name].sort((a, b) => b.time_s - a.time_s).slice(0, k); return s.map((o) => `${o.name} ${((100 * o.time_s) / r.summary.step_time_s).toFixed(0)}%`).join(", "); };
const hbm = (c: Ctx) => c.run?.boundaries.find((b) => b.name === "hbm")?.bytes_per_step ?? null;
export const note: Note = {
  limit: "Two kinds of work with opposite demands. Mixing tokens reads the cache or state of every user, so its cost follows context length and arithmetic format. The feed-forward half reads weights, so its cost follows how many tokens share each read.",
  equations: [
    { eq: "Y = X W: 2 T d_in d_out FLOP, d_in d_out weights read once", value: () => "intensity = 2 T FLOP per weight, T tokens in the batch" },
    { eq: "HBM bytes per token = (weights + cache) / tokens per step", value: (c) => { const b = hbm(c), r = c.run; return b && r ? `${(b / 1e9).toPrecision(3)} GB / ${r.tokens_per_step} = ${(b / r.tokens_per_step / 1e9).toPrecision(3)} GB` : null; } },
    { eq: "share of the step, largest operations", value: (c) => top(c, 4) },
    { eq: "backward: dX = dY Wᵀ, dW = Xᵀ dY", value: () => "twice the forward FLOP, and X kept until then" },
  ],
  consequence: "In decode, Qwen3-8B with 16 users spends half of each layer in attention, 0.92 of 1.87 ms, because its products run in BF16 and only 4 queries share each cached key. In training, one sequence of 2,048 tokens keeps 11.4 GB of activations, and Adam's moments take 65.5 GB, 4.3 times the weights.",
  sweeps: [
    { change: "Backward pass", set: { back: true }, result: "Qwen3-8B, 2,048 tokens, per layer: forward 293 ms, backward 335 ms, optimizer 70 ms" },
    { change: "First layer", set: { layer: 0 }, result: "Mixture-of-experts models often start with dense blocks; Kimi K3.1 Pro has one" },
  ],
  open: "A model larger than the chip's memory is timed as if it fitted. Where a product is fused with its activation, the engine runs the arrays' SRAM traffic after the products. That lengthens prefill and the forward pass of training; the size of the error is being measured.",
};
