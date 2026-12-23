import type { Ctx, Note } from "../types";
import { chosen, linkPj, portWatts } from "../sheets/copper";

/** The channel drawn when the step opens. */
const link = (ctx: Ctx) => { const d = ctx.data ?? ctx.all.copper; return d?.channels ? { d, c: chosen(d, { channel: "KR-CR_CH01_8dBHost_1m26AWG_8dBHost", pkg: 0 }) } : null; };

export const note: Note = {
  equations: [
    { eq: "margin = 20 log₁₀(A_s / N_i), N_i exceeded at a rate of 2 × 10⁻⁴", value: (ctx) => { const x = link(ctx); return x && `20 log₁₀(${x.c.levels_mv.toFixed(2)} mV / ${x.c.interference_mv.toFixed(2)} mV) = ${x.c.margin_db.toFixed(1)} dB`; } },
    { eq: "A_s = 0.95 h₀ / 3", value: (ctx) => { const x = link(ctx); return x && `0.95 × ${x.c.main_mv.toFixed(2)} mV / 3 = ${x.c.levels_mv.toFixed(2)} mV`; } },
    { eq: "e = 0.644 + 0.0551 L", value: (ctx) => { const x = link(ctx); return x && `L = ${x.c.loss_db.toFixed(1)} dB gives ${linkPj(x.d, x.c.loss_db).toFixed(2)} pJ/bit`; } },
    { eq: "P_port = 8 B e, whether or not data is sent", value: (ctx) => { const x = link(ctx), t = ctx.run?.summary.tokens_per_s; if (!x) return null; const p = portWatts(900, linkPj(x.d, x.c.loss_db)); return `B = 900 GB/s each way: ${p.toFixed(1)} W${t ? `, ${((1000 * p) / t).toFixed(0)} mJ per token at ${t.toFixed(1)} tok/s` : ""}`; } },
  ],
  sweeps: [
    { change: "4 dB boards and 1.5 m of cable, 26.6 dB", set: { channel: "KR-CR_CH03_4dBHost_1p5m26AWG_4dBHost" } },
    { change: "10 dB boards, 34.5 dB", set: { channel: "KR-CR_CH02_10dBHost_1m26AWG_10dBHost" } },
    { change: "33 mm package traces in place of 12 mm", set: { pkg: 1 } },
    { change: "Decision feedback off", set: { eq: "ffe" } },
  ],
};
