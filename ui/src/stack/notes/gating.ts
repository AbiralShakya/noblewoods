import type { Ctx, Note } from "../types";
import { idle, voltage, wakeOf } from "../sheets/gating";
import { n0, s3 } from "../sheets/circuitkit";

const O = { node: 45, flavour: "VTL", temp: 25, idle: 1000, depth: 300, busy: 0.1 };
export const note: Note = {
  equations: [
    { eq: "t_even = E_wake / (P_on − P_gated)", value: (ctx) => { const g = wakeOf(ctx.data, 27); return `${s3(g.wake_j * 1e9)} nJ / ${s3((g.p_on_w - g.p_off_w) * 1e3)} mW = ${n0(g.breakeven_ns)} ns for one INT8 array at 27 °C`; } },
    { eq: "E(V) = a C V² + I_leak V t_cycle(V)", value: (ctx) => { const q = voltage(ctx.data, O), i = q.rows.findIndex((r: any) => r.v === 0.7); return `${((100 * q.tot[i]) / q.tot[q.n]).toFixed(0)}% of the energy at 0.7 V, ${s3(q.rows[i].fo4_ps / q.rows[q.n].fo4_ps)} times the delay`; } },
    { eq: "standby energy per token = P_static · t_step / users", value: (ctx: Ctx) => { const p = idle(ctx); return p ? `${s3(p.static)} W × ${s3(p.step * 1e3)} ms / ${ctx.run!.tokens_per_step} = ${s3(p.mj(p.static))} mJ` : null; } },
  ],
  sweeps: [
    { change: "Lower the voltage of kernels with slack", edit: [["power", { clock_gating: "arrays+vector", dvfs: "array_kernels" }]] },
    { change: "Clock gating only", edit: [["power", { clock_gating: "arrays+vector" }]] },
    { change: "Transistor at 125 °C", set: { temp: 125 } },
  ],
};
