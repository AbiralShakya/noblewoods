import type { Ctx, Note } from "../types";
import { clocksOf, gapOf, losses, readPath } from "../sheets/cells";
import { cadence } from "../sheets/hbm4";

const hbm = (ctx: Ctx) => ctx.run?.boundaries.find((b) => b.name === "hbm"), stacks = (ctx: Ctx) => Number(ctx.get("memory.hbm.stacks", 2)) || 2;

export const note: Note = {
  limit: "HBM4 keeps two bank groups per stack ID, reads in one group must be 2.5 ns apart, and all-bank refresh blocks 490 ns of every 3,900 ns. With 3 clocks between stack IDs that leaves 68% of the pins carrying data. It does not limit this chip: the bus to the arrays accepts 1.13 TB/s of the 2.78 TB/s delivered.",
  equations: [
    { eq: "columns = t_burst / max(tCCDS, tCCDL / 2, (tCCDS + tCCDR) / 2)", value: (ctx) => { const c = clocksOf(ctx); return `${c.nBL} / ${cadence(c, ctx.all.cells.hbm4.stack_ids)} clocks = ${((100 * c.nBL) / cadence(c, ctx.all.cells.hbm4.stack_ids)).toFixed(0)}%`; } },
    { eq: "share = columns × (1 − tRFC / tREFI)", value: (ctx) => { const c = clocksOf(ctx), q = c.nBL / cadence(c, ctx.all.cells.hbm4.stack_ids), l = losses(ctx, gapOf(ctx), 0, 128); return `${q.toFixed(2)} × (1 − ${c.nRFC / 2} / ${c.nREFI / 2}) = ${(100 * q * (1 - c.nRFC / c.nREFI)).toFixed(1)}%, simulated ${(100 * l.got).toFixed(1)}%`; } },
    { eq: "idle per token = (P_standby + P_refresh) × t_step / tokens", value: (ctx) => { const r = ctx.run; if (!r) return null; const w = (ctx.data.energy.standby_w_per_stack + ctx.data.energy.refresh_w_per_stack) * stacks(ctx), h = hbm(ctx)?.actual_energy_j; return `${w.toFixed(1)} W / ${r.summary.tokens_per_s.toFixed(1)} tok/s = ${((1000 * w) / r.summary.tokens_per_s).toFixed(0)} mJ, against ${h ? ((1000 * h) / r.tokens_per_step).toFixed(0) : "?"} mJ of transfers`; } },
    { eq: "C_BL = I_cell Δt / ΔV,   E = N_col C_BL ΔV V_DD", value: (ctx) => { const q = readPath(ctx); return `${q.cbl.toFixed(0)} fF; ${ctx.data.macro.columns} × ${q.cbl.toFixed(0)} fF × ${(1 - q.end).toFixed(2)} V × 1.0 V = ${q.swing.toFixed(1)} pJ a read`; } },
  ],
  consequence: "Size the HBM to the bus, not to the arrays' peak. One stack delivers 1.39 TB/s, still above the bus, and removing the other saves 50 mJ per token at the same speed: 10.8 W of standby and refresh and 2.3 W of controller standby. That holds while the model fits 48 GiB. The limit to move next is the SRAM port rate.",
  sweeps: [
    { change: "2 clocks between stack IDs in place of 3 (68% to 86% of the pins)", edit: [["memory.hbm.timing", "ramulator_gap_2"]], result: "263.0 tok/s and 232 mJ per token, both unchanged." },
    { change: "One HBM4 stack in place of two", edit: [["memory.hbm.stacks", 1]], result: "263.0 tok/s, unchanged. Energy falls from 232 to 182 mJ per token and power from 61.0 to 47.8 W. Capacity halves to 48 GiB: Qwen3-8B fits, Qwen4-35B-A3B with its lookup table does not." },
    { change: "SRAM on its own clock in place of the array clock", set: { view: "sram" }, edit: [["accuracy.sram_clock", null]], result: "346.5 tok/s (+32%) and 204 mJ per token (−12%). The clock crossing this needs is not priced." },
  ],
  open: "tRCD, tRP, tRAS and tFAW are Ramulator's estimates of vendor values. A queue of 64 reads a channel in place of 128 gives 57% of the pins, not 68%. Per-bank refresh, which HBM4 allows (280 ns per bank), is not modelled and could recover up to 13% of the pins. HBM4 device energy is scaled from HBM3 currents. Three idle H200s measure 35 to 45 W for six stacks, which puts an HBM4 stack between 6.1 and 14.4 W before refresh, against 9.9 here. As drawn, about 190 of the 18 MiB of SRAM bits would fail to read at the worst corner; pull-downs of 300 nm in place of 205 fix that for 7% more cell area. SRAM read energy leaves out the wires inside a macro, about 50% more for this one, or about 2 mJ per token.",
};
