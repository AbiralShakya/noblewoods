import type { Note } from "../types";
import { loads, priced } from "../sheets/rack";

const at = { n: 0, strategy: "tp", algo: "switch", latency: "a100", port: 1, sw: 1 };

export const note: Note = {
  equations: [
    { eq: "t_step = t_chip / N + 2 L (a₀ + a₁ + S / (η B))", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(1e3 * r.compute).toFixed(2)} ms + ${r.ops[0]?.[2] ?? 0} × ${((1e6 * r.comm) / (r.ops[0]?.[2] ?? 1)).toFixed(1)} µs = ${(1e3 * r.step).toFixed(2)} ms`; } },
    { eq: "port busy = bytes sent / (B t_step)", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(r.parts[0].bytes / 1e6).toFixed(2)} MB / (${(r.levels[0].rate / 1e9).toFixed(0)} GB/s × ${(1e3 * r.step).toFixed(2)} ms) = ${(100 * r.busy[0]).toFixed(2)}%`; } },
    { eq: "E_token = P_rack t_step / tokens", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(r.watts / 1000).toFixed(2)} kW / ${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s = ${(1e3 * r.j_per_token).toFixed(0)} mJ`; } },
    { eq: "I = P / 50 V", value: (ctx) => { const r = priced(ctx, at).r; if (!r) return null; const l = loads(r), p = l.chips + l.links + l.switches + l.fabric + l.cards; return `${(p / 1000).toFixed(2)} kW / 50 V = ${(p / 50).toFixed(0)} A of the bus bar's 1,400 A`; } },
  ],
  sweeps: [
    { change: "One eighth of the port, 113 GB/s", set: { port: 0.125 } },
    { change: "Latency published for GB200", set: { latency: "gb200" } },
    { change: "Eight chips", set: { n: 8 } },
    { change: "18 switch chips a rack as published, and copper at the loss of 0.8 m of cable", edit: [["accuracy.switch_chips", "published"], ["accuracy.copper_loss", "by_length"]] },
    { change: "Half the assumed switch power", set: { sw: 0.5 } },
  ],
};
