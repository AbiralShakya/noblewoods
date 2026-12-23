import type { Note } from "../types";
import { path } from "../sheets/hierarchy";

export const note: Note = {
  limit: "SRAM ports. At one access a port each 6.02 ns array clock, local SRAM moves 0.34 TB/s and shared SRAM 0.68 TB/s, below the 1.13 TB/s of the bus and the 2.78 TB/s of HBM. Layers that wait for SRAM take 35 of the 69 ms in a step.",
  equations: [
    { eq: "B_level = ports × width × f_array", value: (ctx) => { const v = path(ctx), c = v?.find((l) => l.key === "cells"), l = v?.find((x) => x.key === "local"), s = v?.find((x) => x.key === "sram"); if (!c || !l || !s) return null; const f = c.bw / (2 * c.cap); return `${(f / 1e6).toFixed(1)} MHz × ${Math.round(l.bw / f).toLocaleString("en-US")} B = ${(l.bw / 1e12).toFixed(2)} TB/s local; × ${Math.round(s.bw / f).toLocaleString("en-US")} B = ${(s.bw / 1e12).toFixed(2)} TB/s shared`; } },
    { eq: "t_level = bytes / B_level", value: (ctx) => { const l = path(ctx)?.find((x) => x.key === "local"); return l?.moved ? `${(l.moved / 1e9).toFixed(1)} GB / ${(l.bw / 1e12).toFixed(2)} TB/s = ${((1000 * l.moved) / l.bw).toFixed(1)} ms of a ${((ctx.run?.summary.step_time_s ?? 0) * 1000).toFixed(1)} ms step` : null; } },
    { eq: "re-read factor = HBM bytes / (weights + KV cache)", value: (ctx) => { const b = ctx.run?.boundaries.find((x) => x.name === "hbm")?.bytes_per_step; return b && ctx.run?.request?.model.includes("qwen3_8b") && ctx.run.request.batch === 16 && ctx.run.request.context === 4096 ? `${(b / 1e9).toFixed(1)} GB / 17.3 GB = ${(b / 17.26e9).toFixed(2)}` : null; } },
  ],
  consequence: "Move SRAM area from shared to local. 4 MiB local with 8 MiB shared uses 746 mm² in place of 820 and gives 260.6 tok/s at 229 mJ per token, 13% faster with 20% less energy.",
  sweeps: [
    { change: "Local 4 MiB, shared 8 MiB (now 2 and 16)", edit: [["overrides", { "hardware.tiers.local.size": "4MiB", "hardware.tiers.sram.size": "8MiB" }]], result: "260.6 tok/s (+13%), 229 mJ per token (−20%). HBM traffic falls from 26.9 to 17.3 GB a step." },
    { change: "Local 1 MiB", edit: [["overrides", { "hardware.tiers.local.size": "1MiB" }]], result: "158.6 tok/s (−31%), 427 mJ per token (+49%). HBM traffic rises to 46.2 GB a step." },
    { change: "Shared 4 MiB in place of 16", edit: [["overrides", { "hardware.tiers.sram.size": "4MiB" }]], result: "230.8 tok/s, unchanged, and 281 mJ per token (−2%). 147 mm² of the die become free." },
    { change: "Activations in HBM in place of SRAM", edit: [["memory.placement", [{ class: "activation", level: "hbm" }]]], result: "235.2 tok/s (+2%) at 287 mJ per token. HBM has more spare bandwidth than the shared SRAM port." },
  ],
  open: "Bandwidth does not grow with capacity here: a 4 MiB local SRAM has twice the macros and the same port width. Local 3 MiB gives no gain over 2, because tile sizes step by powers of two. SRAM read energy leaves out wires inside a macro, about 50% more. The shared-SRAM result is for 16 users and 4,096 tokens of context; larger batches hold more activations.",
};
