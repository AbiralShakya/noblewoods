import type { Note } from "../types";
import { bondOf, solve, spacing } from "../sheets/heat";

const N = (v: number, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const O = { cooler: "air", bond: "file", order: "over", sites: 0 };

export const note: Note = {
  equations: [
    { eq: "ΔT_sink = P × R_conv", value: (ctx) => { const s = solve(ctx, O, bondOf(ctx)), r = ctx.all.heat.coolers.air.r; return s && `${N(s.watts)} W × ${r} K/W = ${N(s.watts * r)} K, before spreading`; } },
    { eq: "ΔT_HBM ≈ (P / A) × t / 2k", value: (ctx) => { const s = solve(ctx, O, "side"), k = ctx.all.heat.materials.hbm_stack; if (!s || !ctx.run) return null; const n = Number(ctx.get("memory.hbm.stacks", 2)) || 2, r = ctx.run, e = (x: string) => r.boundaries.find((b) => b.name === x)?.actual_energy_j ?? 0, w = (e("hbm") + e("hbm_attachment")) / r.summary.step_time_s / n + ctx.all.heat.hbm_standby_w; return `${N(w)} W / 156 mm² × 720 µm / (2 × ${N(k)} W/mK) = ${N((w / 156.2e-6) * (720e-6 / (2 * k)))} K`; } },
    { eq: "ΔV = 2 (r I ln(…) / 2π + r_x J L² / 8 + I R_pad)", value: (ctx) => { const q = spacing(ctx, O, bondOf(ctx)); return `${N(q.cell, 0)} µm pads, ${N(1000 * q.both)} mV solved, budget ${N(1000 * q.lim)} mV`; } },
  ],
  sweeps: [
    { change: "HBM on the logic die, same air cooler", edit: [["base", "design:microbump_3d"], ["package", { kind: "microbump_3d" }], ["floorplan.controller_length_mm", undefined]] },
    { change: "Cold plate, 0.011 K/W, in place of air", set: { cooler: "liquid" } },
    { change: "Supply pads every 450 µm in place of 270", set: { sites: 10 } },
  ],
};
