import type { Note } from "../types";
import { lane, rate } from "../sheets/interposer";

const at = (ctx: Parameters<Note["equations"][number]["value"]>[0]) => lane(ctx, { mm: 4 });

export const note: Note = {
  limit: "Bumps, not wires, set the edge: 50 µm bumps in a field 1.2 mm deep give 373 signals per mm, and the two wiring layers could hold 500. One HBM4 stack takes 5.5 mm. The lane itself closes at 8.25 Gb/s over 4 mm, 3% above what HBM4 needs.",
  equations: [
    { eq: "n = f_signal × depth / p² per mm of edge", value: (ctx) => { const { edge: e } = at(ctx); return `${e.signal_share.toFixed(3)} × ${Math.floor((1000 * e.field_mm) / e.bump_pitch_um + 1e-9)} rows × ${(1000 / e.bump_pitch_um).toFixed(1)} per mm = ${e.bumps_per_mm.toFixed(0)}; tracks ${e.tracks_per_mm.toFixed(0)}`; } },
    { eq: "R = ρ / (w t)", value: (ctx) => { const { hbm: l } = at(ctx); return `16.78 nΩ·m / (${l.width_um} × ${l.thickness_um} µm²) = ${(16.78 / (l.width_um * l.thickness_um)).toPrecision(3)} Ω/mm`; } },
    { eq: "1 / rate = t_flops + 1.2 t_delay", value: (ctx) => { const { hbm: l } = at(ctx), r = rate(l, "quiet"); return `${l.flop_ps.toFixed(1)} + 1.2 × ${((1000 / r - l.flop_ps) / 1.2).toFixed(1)} = ${(1000 / r).toFixed(1)} ps, ${r.toFixed(2)} Gb/s`; } },
    { eq: "E = α/2 × (C_wire + C_pads) V²", value: (ctx) => { const { hbm: l } = at(ctx), c = 4 * l.c_ff_per_mm + 2 * (l.c_pad_ff + l.c_esd_ff); return `¼ × ${c.toFixed(0)} fF × ${(l.vdd * l.vdd).toFixed(2)} V² = ${((c * l.vdd * l.vdd) / 4000).toFixed(3)} pJ/bit, with driver and receiver ${l.energy_pj.toFixed(3)}`; } },
  ],
  consequence: "Keep 2 µm wires at a 4 µm pitch and shield or forward the clock. Finer 0.5 µm lines quadruple the tracks, which the bumps cannot use, and their resistance cuts the lane to 6.2 Gb/s.",
  sweeps: [
    { change: "0.5 µm silicon lines", edit: [["package.technology", "si_interposer"]], result: "Refused: the lane closes at 6.22 Gb/s over 4 mm and HBM4 needs 8." },
    { change: "3 µm lines, as published for HBM routing", edit: [["package.technology", "si_interposer_hbm"]], result: "Refused by 0.1%: 7.993 Gb/s. Its eye at 8 Gb/s is 90% open, wider than the default's 75%, so the refusal comes from the one-bit-in-flight rule." },
    { change: "Organic substrate, C4 bumps", edit: [["package.technology", "organic_c4"]], result: "Refused: 59 signals per mm, so a stack takes 34.8 mm of edge and a side offers 20.3 mm." },
    { change: "Neighbours switching the other way, drawn only", set: { near: "opposite" }, result: "The edge arrives after 55 ps in place of 35. Under the engine's rule the lane would close at 6.88 Gb/s." },
  ],
  open: "The engine times these lanes with still neighbours but sizes the on-die bus for neighbours switching the other way. At a Miller factor of 2 no preset here reaches 8 Gb/s, and this chip's HBM4 would be refused. A source-synchronous link needs only the eye, which stays 75% open at 8 Gb/s without noise or jitter. The RDL and bridge presets cannot be run from a chip file yet.",
};
