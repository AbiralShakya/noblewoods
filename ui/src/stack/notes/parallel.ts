import type { Ctx, Note } from "../types";
import { price, setup } from "../sheets/parallel";

const at = { mode: "tp", n: 8, cut: 4, topology: "nvl72", algo: "switch", latency: "a100" };
const one = (ctx: Ctx, change = {}) => { const q = setup(ctx, { ...at, ...change }); return q.refused ? null : price(ctx, q); }, ms = (v: number) => `${(1e3 * v).toPrecision(3)} ms`;

export const note: Note = {
  limit: "Latency of the all-reduce limits a tensor split, not its bytes. Each of the 72 exchanges in a step moves 64 KiB in 0.12 µs and waits 13.7 µs, so the network costs 1.00 ms however many chips there are, while the work falls as 1/N.",
  equations: [
    { eq: "T(N) = C / N + 2 L (a₀ + a₁ + S / (η B))", value: (ctx) => { const r = one(ctx); return r && `${ms(r.compute)} + ${ms(r.comm)} = ${ms(r.step)} on 8 chips`; } },
    { eq: "N* = C / (2 L (a₀ + a₁))", value: (ctx) => { const r = one(ctx), t = ctx.all.collectives?.terms?.all_reduce, C = ctx.run?.summary.step_time_s; return r && t && C ? `${ms(C)} / (${r.ops[0][2]} × ${(t.latency_us + t.latency_per_peer_us).toFixed(1)} µs) = ${(C / (r.ops[0][2] * (t.latency_us + t.latency_per_peer_us) * 1e-6)).toFixed(0)} chips, where network time equals work` : null; } },
    { eq: "pipeline: T = C + N t_send, tokens × N", value: (ctx) => { const r = one(ctx, { mode: "pp" }); return r && `${ms(r.step)} for a token, ${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s on 8 chips`; } },
  ],
  consequence: "Tensor parallel buys latency and pipeline or data parallel buys throughput: on 8 chips a token takes 9.7 ms or 69 ms, at 1,656 or 1,846 tok/s. Groups of four chips keep 95% of the throughput at 18.3 ms a token.",
  sweeps: [
    { change: "32 chips, tensor", set: { mode: "tp", n: 32 }, result: "3.16 ms a token and 5,060 tok/s, 69% of 32 times one chip. The network is 31% of the step." },
    { change: "32 chips, tensor, ring in place of the switch", set: { mode: "tp", n: 32, algo: "ring" }, result: "17.8 ms a token and 900 tok/s. The ring's latency grows with N and takes 88% of the step." },
    { change: "8 chips with the latency published for GB200", set: { mode: "tp", n: 8, latency: "gb200" }, result: "8.88 ms a token and 1,802 tok/s. The network falls from 10% to 2.4% of the step." },
    { change: "8 chips, pipeline", set: { mode: "pp", n: 8 }, result: "1,843 tok/s and 69.5 ms a token. 32 KiB cross the network for each token against 2.25 MiB." },
  ],
  open: "The split is ideal. Simulating one of 16 chips on an earlier version of this chip found 6.6% of the work repeated on every chip, which would make the 32-chip step 7.6 ms in place of 3.2 ms. That fraction has not been measured on the present chip. The latency was fitted on 2 to 4 A100s and is extrapolated to more.",
};
