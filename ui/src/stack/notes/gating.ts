import type { Ctx, Note } from "../types";
import { idle, voltage, wakeOf } from "../sheets/gating";
import { n0, s3 } from "../sheets/circuitkit";

const O = { node: 45, flavour: "VTL", temp: 25, idle: 1000, depth: 300, busy: 0.1 };
export const note: Note = {
  limit: "Leakage and standby take 32.1 of the chip's 61.0 W for the whole step, and most of that is HBM standby, refresh and controllers. On the logic die the arrays wait for 31% of the step, and a power gate can use only pauses longer than its break-even: 327 ns for the switch alone, 393 ns with the slow, staggered wake the engine charges.",
  equations: [
    { eq: "t_even = E_wake / (P_on − P_gated)", value: (ctx) => { const g = wakeOf(ctx.data, 27); return `${s3(g.wake_j * 1e9)} nJ / ${s3((g.p_on_w - g.p_off_w) * 1e3)} mW = ${n0(g.breakeven_ns)} ns for one INT8 array at 27 °C`; } },
    { eq: "E(V) = a C V² + I_leak V t_cycle(V)", value: (ctx) => { const q = voltage(ctx.data, O), i = q.rows.findIndex((r: any) => r.v === 0.7); return `${((100 * q.tot[i]) / q.tot[q.n]).toFixed(0)}% of the energy at 0.7 V, ${s3(q.rows[i].fo4_ps / q.rows[q.n].fo4_ps)} times the delay`; } },
    { eq: "standby energy per token = P_static · t_step / users", value: (ctx: Ctx) => { const p = idle(ctx); return p ? `${s3(p.static)} W × ${s3(p.step * 1e3)} ms / ${ctx.run!.tokens_per_step} = ${s3(p.mj(p.static))} mJ` : null; } },
  ],
  consequence: "Slow the arrays down rather than switch them off. Running the products that have slack at down to 0.70 V saves 45 mJ per token over clock gating alone, and switching idle arrays off saves 7.3. Standby falls with step time, so anything that shortens the step also saves 2.0 mJ per token for each millisecond.",
  sweeps: [
    { change: "Lower the voltage of kernels with slack", edit: [["power", { clock_gating: "arrays+vector", dvfs: "array_kernels" }]], result: "194.5 mJ per token (−16%), 263.0 tok/s unchanged" },
    { change: "Clock gating only", edit: [["power", { clock_gating: "arrays+vector" }]], result: "239.4 mJ per token (+3.1%), 263.0 tok/s unchanged" },
    { change: "Transistor at 125 °C", set: { temp: 125 }, result: "456 nA per µm of width in place of 128 at 25 °C, 3.6 times" },
  ],
  open: "Two kinds of transistor are mixed: the bus and Fig. 1 use the low-threshold device, while the delays of the cell library that builds the arrays match the high-threshold one within about 25%. The voltage law is fitted to typical transistors at 25 °C. At the slow corner a gate loses more speed as the supply falls, so the slack at 0.70 V, and with it the 45 mJ, is not verified there. HBM standby is estimated from HBM3 currents, since no HBM4 figure is published; measured H200s allow 6.1 to 14.4 W a stack. Ungating all BF16 clocks at once would dip the supply by 14 to 44 mV, depending on the package, against a budget of 27.5 mV: they must be ungated by rows. The dies are held at 25 °C here. At 85 °C logic leakage is 2.2 times higher.",
};
