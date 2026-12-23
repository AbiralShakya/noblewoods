import type { Note } from "../types";
import { lower, state } from "../sheets/token";

const at = { layer: 1, hbm: null, array: null }, ms = (v: number) => `${(1e3 * v).toFixed(1)} ms`;

export const note: Note = {
  limit: "SRAM at the arrays limits the step: its port is busy for 44.3 ms of 60.8 ms. Attention takes 24.8 ms of it at 1.6 TFLOP/s, 29% of the arrays' 5.4 TFLOP/s in its number format, because each score moves about 103 bytes through that port.",
  equations: [
    { eq: "t_step = Σ_op ( max_b t(op, b) + rest )", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.step)}, of which ${ms(s.rest)} is fill, drain and latency`; } },
    { eq: "t_roofline = max_b Σ_op t(op, b)", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.roof.t)}, ${lower(s.roof.name)}; the step is ${(s.step / s.roof.t).toFixed(2)} times that`; } },
    { eq: "E_token = (E_moved + P_standing t_step) / tokens", value: (ctx) => { const s = state(ctx, at); return s && `(${(s.energy - s.still).toFixed(2)} J + ${(s.still / s.step).toFixed(1)} W × ${ms(s.step)}) / ${s.tokens} = ${((1e3 * s.energy) / s.tokens).toFixed(0)} mJ`; } },
    { eq: "MFU = Σ_op FLOP / peak / t_step", value: (ctx) => { const s = state(ctx, at); return s?.mxu?.time_floor_s ? `${ms(s.mxu.time_floor_s)} / ${ms(s.step)} = ${((100 * s.mxu.time_floor_s) / s.step).toFixed(0)}%` : null; } },
  ],
  consequence: "Standing power is 70% of the energy of a token, so area and stacks that do not shorten the step raise it. For Qwen3-8B, removing one HBM stack leaves the speed unchanged and saves 50 mJ per token, and the controller area it frees fits a 16-row weight loader: together 272 tok/s at 173 mJ. Qwen4-35B-A3B needs both stacks to hold its 41 GB lookup table.",
  sweeps: [
    { change: "One HBM stack in place of two", edit: [["memory.hbm.stacks", 1]], result: "263.0 tok/s, unchanged. 182 mJ per token against 232. HBM time doubles to 12.4 ms and still hides behind the SRAM." },
    { change: "One HBM stack and a 16-row weight loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]], result: "271.8 tok/s and 173 mJ. Attention falls from 24.8 to 22.9 ms. With two stacks the same loader is refused: it needs 847.6 mm² on an 840 mm² die." },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]], result: "194.7 tok/s and 269 mJ. Attention rises to 33.3 ms, and the arrays set the pace again." },
    { change: "One vector bank per array in place of eight", edit: [["compute.vector.banks_per_array", 1]], result: "194.8 tok/s and 310 mJ, although the vector units do 0.02% of the arithmetic. The exponentials of softmax then hold attention at 40.7 ms." },
  ],
  open: "Some costs are not in this run. Timed in one library at its slow corner, with a deeper pipeline, an SRAM cell that can be read and an interface that serializes the HBM lanes, the chip gives 308 tok/s and 199 mJ per token on Qwen4-35B-A3B at 16 users, in place of 313.5 and 180 (docs/results/one_corner.md). The engine is 2 to 8% faster than our own register-level model of one array on products with weights, mostly because it does not wait for HBM refresh (docs/results/array_rtl.md). HBM4 currents are scaled from HBM3 and no silicon of this chip exists.",
};
