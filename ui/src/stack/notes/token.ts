import type { Note } from "../types";
import { lower, state } from "../sheets/token";

const at = { layer: 1, hbm: null, array: null }, ms = (v: number) => `${(1e3 * v).toFixed(1)} ms`;

export const note: Note = {
  equations: [
    { eq: "t_step = Σ_op ( max_b t(op, b) + rest )", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.step)}, of which ${ms(s.rest)} is fill, drain and latency`; } },
    { eq: "t_roofline = max_b Σ_op t(op, b)", value: (ctx) => { const s = state(ctx, at); return s && `${ms(s.roof.t)}, ${lower(s.roof.name)}; the step is ${(s.step / s.roof.t).toFixed(2)} times that`; } },
    { eq: "E_token = (E_moved + P_standing t_step) / tokens", value: (ctx) => { const s = state(ctx, at); return s && `(${(s.energy - s.still).toFixed(2)} J + ${(s.still / s.step).toFixed(1)} W × ${ms(s.step)}) / ${s.tokens} = ${((1e3 * s.energy) / s.tokens).toFixed(0)} mJ`; } },
    { eq: "MFU = Σ_op FLOP / peak / t_step", value: (ctx) => { const s = state(ctx, at); return s?.mxu?.time_floor_s ? `${ms(s.mxu.time_floor_s)} / ${ms(s.step)} = ${((100 * s.mxu.time_floor_s) / s.step).toFixed(0)}%` : null; } },
  ],
  sweeps: [
    { change: "One HBM stack in place of two", edit: [["memory.hbm.stacks", 1]] },
    { change: "One HBM stack and a 16-row weight loader", edit: [["memory.hbm.stacks", 1], ["compute.arrays.weight_load.rows_per_cycle", 16]] },
    { change: "Four arrays in place of eight", edit: [["compute.arrays.count", 4]] },
    { change: "One vector bank per array in place of eight", edit: [["compute.vector.banks_per_array", 1]] },
  ],
};
