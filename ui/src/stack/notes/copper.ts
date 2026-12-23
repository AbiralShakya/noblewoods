import type { Ctx, Note } from "../types";
import { chosen, linkPj, portWatts } from "../sheets/copper";

/** The channel drawn when the step opens. */
const link = (ctx: Ctx) => { const d = ctx.data ?? ctx.all.copper; return d?.channels ? { d, c: chosen(d, { channel: "KR-CR_CH01_8dBHost_1m26AWG_8dBHost", pkg: 0 }) } : null; };

export const note: Note = {
  limit: "Loss sets the limit. At 106.25 GBd a 1 m cable with 8 dB boards loses 30.8 dB at Nyquist, which leaves 4.1 mV between a level and its threshold against 0.91 mV rms of error and a margin of 2.1 dB where 3 dB is needed.",
  equations: [
    { eq: "margin = 20 log₁₀(A_s / N_i), N_i exceeded at a rate of 2 × 10⁻⁴", value: (ctx) => { const x = link(ctx); return x && `20 log₁₀(${x.c.levels_mv.toFixed(2)} mV / ${x.c.interference_mv.toFixed(2)} mV) = ${x.c.margin_db.toFixed(1)} dB`; } },
    { eq: "A_s = 0.95 h₀ / 3", value: (ctx) => { const x = link(ctx); return x && `0.95 × ${x.c.main_mv.toFixed(2)} mV / 3 = ${x.c.levels_mv.toFixed(2)} mV`; } },
    { eq: "e = 0.644 + 0.0551 L", value: (ctx) => { const x = link(ctx); return x && `L = ${x.c.loss_db.toFixed(1)} dB gives ${linkPj(x.d, x.c.loss_db).toFixed(2)} pJ/bit`; } },
    { eq: "P_port = 8 B e, whether or not data is sent", value: (ctx) => { const x = link(ctx), t = ctx.run?.summary.tokens_per_s; if (!x) return null; const p = portWatts(900, linkPj(x.d, x.c.loss_db)); return `B = 900 GB/s each way: ${p.toFixed(1)} W${t ? `, ${((1000 * p) / t).toFixed(0)} mJ per token at ${t.toFixed(1)} tok/s` : ""}`; } },
  ],
  consequence: "Loss is taken out of the boards before more equaliser is added: 4 dB boards with 1.5 m of the same cable lose 26.6 dB, reach 2.8 dB of margin and save 0.23 pJ/bit. A port sized for bursts costs its full power all the time, so its bandwidth is set by the traffic of the step and not by the chip's edge.",
  sweeps: [
    { change: "4 dB boards and 1.5 m of cable, 26.6 dB", set: { channel: "KR-CR_CH03_4dBHost_1p5m26AWG_4dBHost" }, result: "Margin 2.8 dB against 2.1 dB. Energy 2.11 pJ/bit against 2.34." },
    { change: "10 dB boards, 34.5 dB", set: { channel: "KR-CR_CH02_10dBHost_1m26AWG_10dBHost" }, result: "Margin 0.7 dB. Receiver noise rises to 41% of the error variance and the level spacing falls to 3.16 mV." },
    { change: "33 mm package traces in place of 12 mm", set: { pkg: 1 }, result: "Margin −0.4 dB. The main cursor falls from 12.9 to 8.2 mV." },
    { change: "Decision feedback off", set: { eq: "ffe" }, result: "Signal over residual ISI falls from 19.8 dB to −5.7 dB, because the FFE leaves a first postcursor of 0.82." },
  ],
  open: "Sequence detection is not modelled; with it the official code gives 4.0 dB on this channel. The energy fit covers 5 to 28 nm parts and misses held-out transceivers by 29% in the median and 48% at worst, so the 16.8 W port is uncertain by about 8 W. The link's area and its place on the die edge are not modelled.",
};
