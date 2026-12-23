import type { Ctx, Note } from "../types";

const top = (c: Ctx, k: number) => { const r = c.run; if (!r) return null; const s = [...r.operations.by_name].sort((a, b) => b.time_s - a.time_s).slice(0, k); return s.map((o) => `${o.name} ${((100 * o.time_s) / r.summary.step_time_s).toFixed(0)}%`).join(", "); };
const hbm = (c: Ctx) => c.run?.boundaries.find((b) => b.name === "hbm")?.bytes_per_step ?? null;
export const note: Note = {
  equations: [
    { eq: "Y = X W: 2 T d_in d_out FLOP, d_in d_out weights read once", value: () => "intensity = 2 T FLOP per weight, T tokens in the batch" },
    { eq: "HBM bytes per token = (weights + cache) / tokens per step", value: (c) => { const b = hbm(c), r = c.run; return b && r ? `${(b / 1e9).toPrecision(3)} GB / ${r.tokens_per_step} = ${(b / r.tokens_per_step / 1e9).toPrecision(3)} GB` : null; } },
    { eq: "share of the step, largest operations", value: (c) => top(c, 4) },
    { eq: "backward: dX = dY Wᵀ, dW = Xᵀ dY", value: () => "twice the forward FLOP, and X kept until then" },
  ],
  sweeps: [
    { change: "Backward pass", set: { back: true } },
    { change: "First layer", set: { layer: 0 } },
  ],
};
