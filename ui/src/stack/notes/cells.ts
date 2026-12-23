import type { Ctx, Note } from "../types";
import { clocksOf, gapOf, losses, readPath } from "../sheets/cells";
import { cadence } from "../sheets/hbm4";

const hbm = (ctx: Ctx) => ctx.run?.boundaries.find((b) => b.name === "hbm"), stacks = (ctx: Ctx) => Number(ctx.get("memory.hbm.stacks", 2)) || 2;

export const note: Note = {
  equations: [
    { eq: "columns = t_burst / max(tCCDS, tCCDL / 2, (tCCDS + tCCDR) / 2)", value: (ctx) => { const c = clocksOf(ctx); return `${c.nBL} / ${cadence(c, ctx.all.cells.hbm4.stack_ids)} clocks = ${((100 * c.nBL) / cadence(c, ctx.all.cells.hbm4.stack_ids)).toFixed(0)}%`; } },
    { eq: "share = columns × (1 − tRFC / tREFI)", value: (ctx) => { const c = clocksOf(ctx), q = c.nBL / cadence(c, ctx.all.cells.hbm4.stack_ids), l = losses(ctx, gapOf(ctx), 0, 128); return `${q.toFixed(2)} × (1 − ${c.nRFC / 2} / ${c.nREFI / 2}) = ${(100 * q * (1 - c.nRFC / c.nREFI)).toFixed(1)}%, simulated ${(100 * l.got).toFixed(1)}%`; } },
    { eq: "idle per token = (P_standby + P_refresh) × t_step / tokens", value: (ctx) => { const r = ctx.run; if (!r) return null; const w = (ctx.data.energy.standby_w_per_stack + ctx.data.energy.refresh_w_per_stack) * stacks(ctx), h = hbm(ctx)?.actual_energy_j; return `${w.toFixed(1)} W / ${r.summary.tokens_per_s.toFixed(1)} tok/s = ${((1000 * w) / r.summary.tokens_per_s).toFixed(0)} mJ, against ${h ? ((1000 * h) / r.tokens_per_step).toFixed(0) : "?"} mJ of transfers`; } },
    { eq: "C_BL = I_cell Δt / ΔV,   E = N_col C_BL ΔV V_DD", value: (ctx) => { const q = readPath(ctx); return `${q.cbl.toFixed(0)} fF; ${ctx.data.macro.columns} × ${q.cbl.toFixed(0)} fF × ${(1 - q.end).toFixed(2)} V × 1.0 V = ${q.swing.toFixed(1)} pJ a read`; } },
  ],
  sweeps: [
    { change: "2 clocks between stack IDs in place of 3 (68% to 86% of the pins)", edit: [["memory.hbm.timing", "ramulator_gap_2"]] },
    { change: "One HBM4 stack in place of two", edit: [["memory.hbm.stacks", 1]] },
    { change: "SRAM on its own clock in place of the array clock", set: { view: "sram" }, edit: [["accuracy.sram_clock", null]] },
  ],
};
