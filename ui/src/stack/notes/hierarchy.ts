import type { Note } from "../types";
import { path } from "../sheets/hierarchy";

export const note: Note = {
  equations: [
    { eq: "B_level = ports × width × f_array", value: (ctx) => { const v = path(ctx), c = v?.find((l) => l.key === "cells"), l = v?.find((x) => x.key === "local"), s = v?.find((x) => x.key === "sram"); if (!c || !l || !s) return null; const f = c.bw / (2 * c.cap); return `${(f / 1e6).toFixed(1)} MHz × ${Math.round(l.bw / f).toLocaleString("en-US")} B = ${(l.bw / 1e12).toFixed(2)} TB/s local; × ${Math.round(s.bw / f).toLocaleString("en-US")} B = ${(s.bw / 1e12).toFixed(2)} TB/s shared`; } },
    { eq: "t_level = bytes / B_level", value: (ctx) => { const l = path(ctx)?.find((x) => x.key === "local"); return l?.moved ? `${(l.moved / 1e9).toFixed(1)} GB / ${(l.bw / 1e12).toFixed(2)} TB/s = ${((1000 * l.moved) / l.bw).toFixed(1)} ms of a ${((ctx.run?.summary.step_time_s ?? 0) * 1000).toFixed(1)} ms step` : null; } },
    { eq: "re-read factor = HBM bytes / (weights + KV cache)", value: (ctx) => { const b = ctx.run?.boundaries.find((x) => x.name === "hbm")?.bytes_per_step; return b && ctx.run?.request?.model.includes("qwen3_8b") && ctx.run.request.batch === 16 && ctx.run.request.context === 4096 ? `${(b / 1e9).toFixed(1)} GB / 17.3 GB = ${(b / 17.26e9).toFixed(2)}` : null; } },
  ],
  sweeps: [
    { change: "Local 4 MiB, shared 8 MiB (now 2 and 16)", edit: [["overrides", { "hardware.tiers.local.size": "4MiB", "hardware.tiers.sram.size": "8MiB" }]] },
    { change: "Local 1 MiB", edit: [["overrides", { "hardware.tiers.local.size": "1MiB" }]] },
    { change: "Shared 4 MiB in place of 16", edit: [["overrides", { "hardware.tiers.sram.size": "4MiB" }]] },
    { change: "Activations in HBM in place of SRAM", edit: [["memory.placement", [{ class: "activation", level: "hbm" }]]] },
  ],
};
