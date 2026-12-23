import type { Ctx, Note } from "../types";
import { price, setup } from "../sheets/parallel";

const at = { mode: "tp", n: 8, cut: 4, topology: "nvl72", algo: "switch", latency: "a100" };
const one = (ctx: Ctx, change = {}) => { const q = setup(ctx, { ...at, ...change }); return q.refused ? null : price(ctx, q); }, ms = (v: number) => `${(1e3 * v).toPrecision(3)} ms`;

export const note: Note = {
  equations: [
    { eq: "T(N) = C / N + 2 L (a₀ + a₁ + S / (η B))", value: (ctx) => { const r = one(ctx); return r && `${ms(r.compute)} + ${ms(r.comm)} = ${ms(r.step)} on 8 chips`; } },
    { eq: "N* = C / (2 L (a₀ + a₁))", value: (ctx) => { const r = one(ctx), t = ctx.all.collectives?.terms?.all_reduce, C = ctx.run?.summary.step_time_s; return r && t && C ? `${ms(C)} / (${r.ops[0][2]} × ${(t.latency_us + t.latency_per_peer_us).toFixed(1)} µs) = ${(C / (r.ops[0][2] * (t.latency_us + t.latency_per_peer_us) * 1e-6)).toFixed(0)} chips, where network time equals work` : null; } },
    { eq: "pipeline: T = C + N t_send, tokens × N", value: (ctx) => { const r = one(ctx, { mode: "pp" }); return r && `${ms(r.step)} for a token, ${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s on 8 chips`; } },
  ],
  sweeps: [
    { change: "32 chips, tensor", set: { mode: "tp", n: 32 } },
    { change: "32 chips, tensor, ring in place of the switch", set: { mode: "tp", n: 32, algo: "ring" } },
    { change: "8 chips with the latency published for GB200", set: { mode: "tp", n: 8, latency: "gb200" } },
    { change: "8 chips, pipeline", set: { mode: "pp", n: 8 } },
  ],
};
