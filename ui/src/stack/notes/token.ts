import type { Note } from "../types";
import { lower, state } from "../sheets/token";

const at = { layer: 1, hbm: null, array: null }, ms = (v: number) => `${(1e3 * v).toFixed(1)} ms`;

export const note: Note = {
  limit: "The matrix arrays limit the step: they are busy for 56.1 ms of 69.3 ms. Attention takes 33.3 ms of it at 1.2 TFLOP/s, 22% of the arrays' 5.4 TFLOP/s in its number format, because every key and value row is loaded into the arrays and then used once.",
  equations: [
    { eq: "t_step = Σ_op ( max_b t(op, b) + rest )", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.step)}, of which ${ms(s.rest)} is fill, drain and latency`; } },
    { eq: "t_roofline = max_b Σ_op t(op, b)", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.roof.t)}, ${lower(s.roof.name)}; the step is ${(s.step / s.roof.t).toFixed(2)} times that`; } },
    { eq: "E_token = (E_moved + P_standing t_step) / tokens", value: (ctx) => { const s = state(ctx, at); return s && `(${(s.energy - s.still).toFixed(2)} J + ${(s.still / s.step).toFixed(1)} W × ${ms(s.step)}) / ${s.tokens} = ${((1e3 * s.energy) / s.tokens).toFixed(0)} mJ`; } },
    { eq: "MFU = Σ_op FLOP / peak / t_step", value: (ctx) => { const s = state(ctx, at); return s?.mxu?.time_floor_s ? `${ms(s.mxu.time_floor_s)} / ${ms(s.step)} = ${((100 * s.mxu.time_floor_s) / s.step).toFixed(0)}%` : null; } },
  ],
  consequence: "Standing power is 68% of the energy of a token, so area and stacks that do not shorten the step raise it. Removing one HBM stack leaves the speed unchanged and saves 57 mJ per token, and the controller area it frees fits a 16-row weight loader: together 263 tok/s at 208 mJ.",
  sweeps: [
    { change: "One HBM stack in place of two", edit: [["memory.hbm.stacks", 1]], result: "230.7 tok/s, unchanged. 230 mJ per token against 287. HBM time doubles to 19.3 ms and still hides behind the arrays." },
    { change: "One HBM stack and a 16-row weight loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "263.4 tok/s and 208 mJ. Attention falls from 33.3 to 24.8 ms. With two stacks the same loader is refused: it needs 847.6 mm² on an 840 mm² die." },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]], result: "194.7 tok/s and 269 mJ. Attention keeps its 33.3 ms. Only the products with weights slow down." },
    { change: "One vector bank per array in place of eight", edit: [["compute.vector.banks_per_array", 1]], result: "193.1 tok/s and 307 mJ, although the vector units do 0.02% of the arithmetic." },
  ],
  open: "Attention reads 19.3 GB of key-value cache from HBM in each step and the cache holds 9.66 GB: with eight arrays the mapper's plan reads it twice, and with four it reads it once in the same time. A single read would save about 0.26 J a step, 16 mJ per token. HBM4 currents are scaled from HBM3 and no silicon of this chip exists.",
};
