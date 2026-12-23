import type { Note } from "../types";
import { bondOf, solve, spacing } from "../sheets/heat";

const N = (v: number, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const O = { cooler: "air", bond: "file", order: "over", sites: 0 };

export const note: Note = {
  limit: "Heat does not limit this die. 66 W over a 100 mm copper sink into 45 °C air puts the hottest transistor at 51 °C and HBM at 60 °C, against 85 °C allowed. At 42 mW/mm² it runs about 20 times below the power density of a data-centre GPU.",
  equations: [
    { eq: "ΔT_sink = P × R_conv", value: (ctx) => { const s = solve(ctx, O, bondOf(ctx)), r = ctx.all.heat.coolers.air.r; return s && `${N(s.watts)} W × ${r} K/W = ${N(s.watts * r)} K, before spreading`; } },
    { eq: "ΔT_HBM ≈ (P / A) × t / 2k", value: (ctx) => { const s = solve(ctx, O, "side"), k = ctx.all.heat.materials.hbm_stack; if (!s || !ctx.run) return null; const n = Number(ctx.get("memory.hbm.stacks", 2)) || 2, r = ctx.run, e = (x: string) => r.boundaries.find((b) => b.name === x)?.actual_energy_j ?? 0, w = (e("hbm") + e("hbm_attachment")) / r.summary.step_time_s / n + ctx.all.heat.hbm_standby_w; return `${N(w)} W / 156 mm² × 720 µm / (2 × ${N(k)} W/mK) = ${N((w / 156.2e-6) * (720e-6 / (2 * k)))} K`; } },
    { eq: "ΔV = 2 (r I ln(…) / 2π + r_x J L² / 8 + I R_pad)", value: (ctx) => { const q = spacing(ctx, O, bondOf(ctx)); return `${N(q.cell, 0)} µm pads, ${N(1000 * q.both)} mV solved, budget ${N(1000 * q.lim)} mV`; } },
  ],
  consequence: "Air cooling is enough up to about 180 W in this package, 2.7 times today's power, and HBM reaches its limit before the logic does. Spend the margin on speed or on 3D stacking, not on a better cooler.",
  sweeps: [
    { change: "HBM on the logic die, same air cooler", edit: [["base", "design:microbump_3d"], ["package", { kind: "microbump_3d" }], ["floorplan.controller_length_mm", undefined]], result: "Logic at 67.8 °C and HBM at 65.5 °C, from 51.3 and 59.6. HBM stacks add 13.4 K to the logic's path, and 85 °C arrives at 1.8 times this power in place of 2.7." },
    { change: "Cold plate, 0.011 K/W, in place of air", set: { cooler: "liquid" }, result: "Logic at 48.9 °C and HBM at 57.2 °C, 2.4 K cooler. 85 °C arrives at 3.3 times this power. Tokens per second do not change." },
    { change: "Supply pads every 450 µm in place of 270", set: { sites: 10 }, result: "57 mV of static loss, twice the 27.5 mV budget, from 18.4 mV." },
  ],
  open: "The engine holds every die at 25 °C on this page, below the 45 °C coolant, so it understates leakage. Held at 50 °C the chip keeps 230.7 tok/s and takes 291 mJ per token (+1.4%), 67.2 W. This solver runs 3 to 6 °C above HotSpot on a test pair. A finer lattice would allow 315 µm pad spacing (27.2 mV). Load steps, package inductance and electromigration are not in the supply loss.",
};
