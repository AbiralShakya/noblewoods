import type { Note } from "../types";
import { loads, priced } from "../sheets/rack";

const at = { n: 0, strategy: "tp", algo: "switch", latency: "a100", port: 1, sw: 1 };

export const note: Note = {
  limit: "Installed network power sets the energy, not traffic. At 32 chips split by tensor, the switches and copper lanes draw 7.06 kW against 1.75 kW for the chips, and each 900 GB/s port carries data for 0.2% of the step.",
  equations: [
    { eq: "t_step = t_chip / N + 2 L (a₀ + a₁ + S / (η B))", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(1e3 * r.compute).toFixed(2)} ms + ${r.ops[0]?.[2] ?? 0} × ${((1e6 * r.comm) / (r.ops[0]?.[2] ?? 1)).toFixed(1)} µs = ${(1e3 * r.step).toFixed(2)} ms`; } },
    { eq: "port busy = bytes sent / (B t_step)", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(r.parts[0].bytes / 1e6).toFixed(2)} MB / (${(r.levels[0].rate / 1e9).toFixed(0)} GB/s × ${(1e3 * r.step).toFixed(2)} ms) = ${(100 * r.busy[0]).toFixed(2)}%`; } },
    { eq: "E_token = P_rack t_step / tokens", value: (ctx) => { const r = priced(ctx, at).r; return r && `${(r.watts / 1000).toFixed(2)} kW / ${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s = ${(1e3 * r.j_per_token).toFixed(0)} mJ`; } },
    { eq: "I = P / 50 V", value: (ctx) => { const r = priced(ctx, at).r; if (!r) return null; const l = loads(r), p = l.chips + l.links + l.switches + l.fabric + l.cards; return `${(p / 1000).toFixed(2)} kW / 50 V = ${(p / 50).toFixed(0)} A of the bus bar's 1,400 A`; } },
  ],
  consequence: "The port is sized for the exchange, not for the edge of the die. 64 KiB takes 0.12 µs at 900 GB/s behind 13.7 µs of latency, so one eighth of the port costs 2.1% of the speed and cuts the energy of a token from 1,596 to 538 mJ. Lower latency is worth more than bandwidth.",
  sweeps: [
    { change: "One eighth of the port, 113 GB/s", set: { port: 0.125 }, result: "5,410 tok/s against 5,524, and 538 mJ per token against 1,596. Switch chips fall from 18 to 3." },
    { change: "Latency published for GB200", set: { latency: "gb200" }, result: "6,809 tok/s and 1,308 mJ per token. The 72 exchanges take 0.45 ms against 1.00 ms." },
    { change: "Eight chips", set: { n: 8 }, result: "1,861 tok/s and 1,303 mJ per token. The exchanges are 12% of the step against 34%." },
    { change: "18 switch chips a rack as published, and copper at the loss of 0.8 m of cable", edit: [["accuracy.switch_chips", "published"], ["accuracy.copper_loss", "by_length"]], result: "1,002 mJ per token against 1,596 at the same speed. 8 switch chips serve the 32 chips in place of 18, and the lanes go from 339 to 419 W at 200 Gb/s." },
    { change: "Half the assumed switch power", set: { sw: 0.5 }, result: "987 mJ per token at the same 5,524 tok/s. The network draws 3.70 kW." },
  ],
  open: "Switch power is assumed, 374 W a chip by lane count from a 747 W InfiniBand switch, and moves the result most. The published switch chips draw 420 W on the same rule although their lanes run twice as fast; at twice that power they save nothing. Without the options the network is built from 3.2 TB/s switch chips and 100 Gb/s pairs, and copper is priced at an assumed 15 dB. Latency beyond 4 chips is extrapolated. The work is split evenly here; with each chip's own share simulated, 32 chips give 2,202 tok/s (see Splitting a model). Host processors, pumps and power conversion are left out.",
};
