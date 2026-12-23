import type { Ctx, Note } from "../types";
import { price, setup } from "../sheets/parallel";

const at = { mode: "tp", n: 8, cut: 4, topology: "nvl72", algo: "switch", latency: "a100" };
const one = (ctx: Ctx, change = {}) => { const q = setup(ctx, { ...at, ...change }); return q.refused ? null : price(ctx, q); }, ms = (v: number) => `${(1e3 * v).toPrecision(3)} ms`;

export const note: Note = {
  limit: "Latency of the all-reduce limits a tensor split, not its bytes. Each of the 72 exchanges in a step moves 64 KiB in 0.12 µs and waits 13.7 µs, so the network costs 1.00 ms however many chips there are. The work does not fall as 1/N either: past 8 chips each chip still loads a whole key-value head, and attention stays at 3.7 ms.",
  equations: [
    { eq: "T(N) = C / N + 2 L (a₀ + a₁ + S / (η B))", value: (ctx) => { const r = one(ctx); return r && `${ms(r.compute)} + ${ms(r.comm)} = ${ms(r.step)} on 8 chips`; } },
    { eq: "N* = C / (2 L (a₀ + a₁))", value: (ctx) => { const r = one(ctx), t = ctx.all.collectives?.terms?.all_reduce, C = ctx.run?.summary.step_time_s; return r && t && C ? `${ms(C)} / (${r.ops[0][2]} × ${(t.latency_us + t.latency_per_peer_us).toFixed(1)} µs) = ${(C / (r.ops[0][2] * (t.latency_us + t.latency_per_peer_us) * 1e-6)).toFixed(0)} chips, where network time equals work` : null; } },
    { eq: "pipeline: T = C + N t_send, tokens × N", value: (ctx) => { const r = one(ctx, { mode: "pp" }); return r && `${ms(r.step)} for a token, ${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s on 8 chips`; } },
  ],
  consequence: "Tensor parallel buys latency and pipeline or data parallel buys throughput: on 8 chips a token takes 10.5 ms or 61 ms, at 1,526 or 2,104 tok/s, with each chip's share simulated. A tensor split of this model should stop at 8 chips: twice as many give 14% more speed.",
  sweeps: [
    { change: "32 chips, tensor", set: { mode: "tp", n: 32 }, result: "7.3 ms a token and 2,202 tok/s, 26% of 32 times one chip. An even split would give 2.90 ms and 5,524 tok/s." },
    { change: "32 chips, tensor, ring in place of the switch", set: { mode: "tp", n: 32, algo: "ring" }, result: "The ring's latency grows with N and takes 15.6 ms in place of 1.0: 21.9 ms a token and 731 tok/s with each chip's share simulated." },
    { change: "8 chips with the latency published for GB200", set: { mode: "tp", n: 8, latency: "gb200" }, result: "The 72 exchanges take 0.21 ms in place of 1.00 ms: 9.7 ms a token and 1,649 tok/s with each chip's share simulated." },
    { change: "8 chips, pipeline", set: { mode: "pp", n: 8 }, result: "2,100 tok/s and 61.0 ms a token. 32 KiB cross the network for each token against 2.25 MiB." },
  ],
  open: "The equations and the table's plain rows split the work evenly. The rows marked simulated, and the points, are one chip's own share run through the engine on this chip at 16 sequences and 4,096 tokens; for other workloads only the even split is shown. The latency was fitted on 2 to 4 A100s and is extrapolated to more.",
};
