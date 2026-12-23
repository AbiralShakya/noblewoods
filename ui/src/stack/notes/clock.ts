import type { Ctx, Note } from "../types";
import { budget, power } from "../sheets/clock";
import { n0, s3 } from "../sheets/circuitkit";

const run = (f: (p: NonNullable<ReturnType<typeof power>>) => string) => (ctx: Ctx) => { const p = power(ctx); return p ? f(p) : null; };

export const note: Note = {
  limit: "Timing is not limited by the storage cells. At the slow corner a flip-flop, skew and jitter take 292 ps of the 6,025 ps array cycle. Power is: every weight, activation and sum register is clocked while its array counts as busy, and that is 10.5 W, 17% of the chip.",
  equations: [
    { eq: "T = t_cq + t_setup + skew + jitter + t_logic", value: (ctx) => { const b = budget(ctx); return `${n0(b.period)} = ${s3(b.c2q)} + ${s3(b.setup)} + ${n0(b.skew)} + ${n0(b.jitter)} + ${n0(b.left)} ps`; } },
    { eq: "P_clk = P_idle · [g (b + (1 − b) r) + 1 − g]", value: run((p) => (p.on ? `${s3(p.full)} W × [0.995 (${s3(p.busy)} + ${s3(1 - p.busy)} × ${s3(p.ratio)}) + 0.005] = ${s3(p.gated)} W, ${s3(p.arrays)} W in the run` : `${s3(p.full)} W, no gates`)) },
    { eq: "the same with b = share of multiplier slots used", value: run((p) => `${s3(p.ideal)} W at b = ${s3(p.used)}`) },
    { eq: "clock energy per token", value: run((p) => `${s3(p.mj(p.arrays + p.vector))} mJ`) },
  ],
  consequence: "Drive each cell's clock gate from its own valid bit, not from the array's busy signal. Arrays are busy for 69% of the step but use 43% of their multiplier slots, because rows wait for partial sums and weights. By the engine's own gate numbers that would take the arrays' clock from 10.0 to 7.2 W, about 11 mJ per token.",
  sweeps: [
    { change: "No clock gates, and so no power gates", edit: [["power", { clock_gating: "off" }]], result: "262.5 mJ per token (+13%), 263.0 tok/s unchanged" },
    { change: "Gates on the arrays only, no power gates", edit: [["power", { clock_gating: "arrays" }]], result: "247.5 mJ per token (+6.6%)" },
    { change: "Typical corner for the whole die", edit: [["accuracy", { sram_clock: "array", weight_load: "skewed", expert_weights: "streamed", array_drain: "by_format", array_glitches: "spice", hbm_controller_energy: "by_activation", bus_repeaters: "coupled", bus_cross_section: "m8_m10", package_wires: "solved", fused_stages: "in_series" }]], result: "504.8 tok/s (+92%), 173.8 mJ per token (−25%): the period falls from 6,025 to 3,138 ps" },
    { change: "Data 6.5 ps later than its setup time, slow corner", set: { view: "flop", node: 45, corner: "slow", edge: 11 }, result: "The flip-flop keeps the old bit" },
  ],
  open: "No chip-level clock tree is charged to the run. The tree the open tools built spreads arrivals over 67 ns, 21 typical cycles, and takes 0.85 W at the typical clock. A usable one needs a mesh, or a clock per block with crossings between them, whose power and delay are not modelled. The gated-to-running ratio was measured on one cluster of 98 flip-flops and is applied to every cell.",
};
