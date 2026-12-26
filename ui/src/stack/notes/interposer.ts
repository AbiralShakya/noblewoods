import type { Note } from "../types";
import { lane, rate } from "../sheets/interposer";

const at = (ctx: Parameters<Note["equations"][number]["value"]>[0]) => lane(ctx, { mm: 4 });

export const note: Note = {
  equations: [
    { eq: "n = f_signal × depth / p² per mm of edge", value: (ctx) => { const { edge: e } = at(ctx); return `${e.signal_share.toFixed(3)} × ${Math.floor((1000 * e.field_mm) / e.bump_pitch_um + 1e-9)} rows × ${(1000 / e.bump_pitch_um).toFixed(1)} per mm = ${e.bumps_per_mm.toFixed(0)}; tracks ${e.tracks_per_mm.toFixed(0)}`; } },
    { eq: "R = ρ / (w t)", value: (ctx) => { const { hbm: l } = at(ctx); return `16.78 nΩ·m / (${l.width_um} × ${l.thickness_um} µm²) = ${(16.78 / (l.width_um * l.thickness_um)).toPrecision(3)} Ω/mm`; } },
    { eq: "1 / rate = t_flops + 1.2 t_delay", value: (ctx) => { const { hbm: l } = at(ctx), r = rate(l, "quiet"); return `${l.flop_ps.toFixed(1)} + 1.2 × ${((1000 / r - l.flop_ps) / 1.2).toFixed(1)} = ${(1000 / r).toFixed(1)} ps, ${r.toFixed(2)} Gb/s`; } },
    { eq: "E = α/2 × (C_wire + C_pads) V²", value: (ctx) => { const { hbm: l } = at(ctx), c = 4 * l.c_ff_per_mm + 2 * (l.c_pad_ff + l.c_esd_ff); return `¼ × ${c.toFixed(0)} fF × ${(l.vdd * l.vdd).toFixed(2)} V² = ${((c * l.vdd * l.vdd) / 4000).toFixed(3)} pJ/bit, with driver and receiver ${l.energy_pj.toFixed(3)}`; } },
  ],
  sweeps: [
    { change: "0.5 µm silicon lines: refused, they close at 6.2 Gb/s and HBM4 needs 8", edit: [["package.technology", "si_interposer"]] },
    { change: "3 µm lines, as published for HBM routing: refused, just under 8 Gb/s", edit: [["package.technology", "si_interposer_hbm"]] },
    { change: "Organic substrate, C4 bumps: refused, HBM needs 35 mm of die edge", edit: [["package.technology", "organic_c4"]] },
    { change: "Neighbours switching the other way, drawn only", set: { near: "opposite" } },
  ],
};
