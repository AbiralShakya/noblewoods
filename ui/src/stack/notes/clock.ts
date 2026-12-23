import type { Ctx, Note } from "../types";
import { budget, power } from "../sheets/clock";
import { n0, s3 } from "../sheets/circuitkit";

const run = (f: (p: NonNullable<ReturnType<typeof power>>) => string) => (ctx: Ctx) => { const p = power(ctx); return p ? f(p) : null; };

export const note: Note = {
  equations: [
    { eq: "T = t_cq + t_setup + skew + jitter + t_logic", value: (ctx) => { const b = budget(ctx); return `${n0(b.period)} = ${s3(b.c2q)} + ${s3(b.setup)} + ${n0(b.skew)} + ${n0(b.jitter)} + ${n0(b.left)} ps`; } },
    { eq: "P_clk = P_idle · [g (b + (1 − b) r) + 1 − g]", value: run((p) => (p.on ? `${s3(p.full)} W × [0.995 (${s3(p.busy)} + ${s3(1 - p.busy)} × ${s3(p.ratio)}) + 0.005] = ${s3(p.gated)} W, ${s3(p.arrays)} W in the run` : `${s3(p.full)} W, no gates`)) },
    { eq: "the same with b = share of multiplier slots used", value: run((p) => `${s3(p.ideal)} W at b = ${s3(p.used)}`) },
    { eq: "clock energy per token", value: run((p) => `${s3(p.mj(p.arrays + p.vector))} mJ`) },
  ],
  sweeps: [
    { change: "No clock gates, and so no power gates", edit: [["power", { clock_gating: "off" }]] },
    { change: "Gates on the arrays only, no power gates", edit: [["power", { clock_gating: "arrays" }]] },
    { change: "Typical corner for the whole die", edit: [["accuracy", { sram_clock: "array", weight_load: "skewed", expert_weights: "streamed", array_drain: "by_format", array_glitches: "spice", hbm_controller_energy: "by_activation", bus_repeaters: "coupled", bus_cross_section: "m8_m10", package_wires: "solved", fused_stages: "in_series" }]] },
    { change: "Data 6.5 ps later than its setup time, slow corner", set: { view: "flop", node: 45, corner: "slow", edge: 11 } },
  ],
};
