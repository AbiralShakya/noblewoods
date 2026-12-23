import type { Note } from "../types";
import { path } from "../sheets/hierarchy";

export const note: Note = {
  limit: "SRAM ports. At one access a port each 6.02 ns array clock, local SRAM moves 0.34 TB/s and shared SRAM 0.68 TB/s, below the 1.13 TB/s of the bus and the 2.78 TB/s of HBM. Layers that wait for one of the two take 60 of the 61 ms in a step.",
  equations: [
    { eq: "B_level = ports × width × f_array", value: (ctx) => { const v = path(ctx), c = v?.find((l) => l.key === "cells"), l = v?.find((x) => x.key === "local"), s = v?.find((x) => x.key === "sram"); if (!c || !l || !s) return null; const f = c.bw / (2 * c.cap); return `${(f / 1e6).toFixed(1)} MHz × ${Math.round(l.bw / f).toLocaleString("en-US")} B = ${(l.bw / 1e12).toFixed(2)} TB/s local; × ${Math.round(s.bw / f).toLocaleString("en-US")} B = ${(s.bw / 1e12).toFixed(2)} TB/s shared`; } },
    { eq: "t_level = bytes / B_level", value: (ctx) => { const l = path(ctx)?.find((x) => x.key === "local"); return l?.moved ? `${(l.moved / 1e9).toFixed(1)} GB / ${(l.bw / 1e12).toFixed(2)} TB/s = ${((1000 * l.moved) / l.bw).toFixed(1)} ms of a ${((ctx.run?.summary.step_time_s ?? 0) * 1000).toFixed(1)} ms step` : null; } },
    { eq: "re-read factor = HBM bytes / (weights + KV cache)", value: (ctx) => { const b = ctx.run?.boundaries.find((x) => x.name === "hbm")?.bytes_per_step; return b && ctx.run?.request?.model.includes("qwen3_8b") && ctx.run.request.batch === 16 && ctx.run.request.context === 4096 ? `${(b / 1e9).toFixed(1)} GB / 17.3 GB = ${(b / 17.26e9).toFixed(2)}` : null; } },
  ],
  consequence: "Buy port rate, not capacity. SRAM on its own clock would give 346.5 tok/s, 32% more, while doubling the local capacity gives nothing. Decoding needs little shared SRAM: 4 MiB in place of 16 keeps the speed, saves 2.5% of the energy and frees 147 mm².",
  sweeps: [
    { change: "Local 4 MiB, shared 8 MiB (now 2 and 16)", edit: [["overrides", { "hardware.tiers.local.size": "4MiB", "hardware.tiers.sram.size": "8MiB" }]], result: "263.1 tok/s, unchanged, 229.5 mJ per token (−1.1%) and 746 mm² in place of 820." },
    { change: "Local 1 MiB", edit: [["overrides", { "hardware.tiers.local.size": "1MiB" }]], result: "235.3 tok/s (−11%), 248 mJ per token (+7%). Attention works in smaller blocks: 31.9 ms a step against 24.8." },
    { change: "Shared 4 MiB in place of 16", edit: [["overrides", { "hardware.tiers.sram.size": "4MiB" }]], result: "263.1 tok/s, unchanged, and 226 mJ per token (−2.5%). 147 mm² of the die become free." },
    { change: "Activations in HBM in place of SRAM", edit: [["memory.placement", [{ class: "activation", level: "hbm" }]]], result: "268.8 tok/s (+2%) at 232 mJ per token. HBM has more spare bandwidth than the shared SRAM port." },
  ],
  open: "Bandwidth does not grow with capacity here: a 4 MiB local SRAM has twice the macros and the same port width. SRAM read energy leaves out wires inside a macro, about 50% more. The shared-SRAM result was measured for decoding at 16 users, and at 64 users with 128-row arrays. Prefill and training were not measured and hold more activations.",
};
