import type { Note } from "../types";
import { pack } from "../sheets/package";

const lane = (ctx: Parameters<Note["equations"][number]["value"]>[0]) => ctx.run?.boundaries.find((b) => b.name === "hbm_attachment");

export const note: Note = {
  equations: [
    { eq: "sites = A_die / p²", value: (ctx) => { const p = pack(ctx), a = ctx.run?.geometry.dies.find((d) => d.role === "logic")?.area_mm2; return a ? `${a.toFixed(0)} mm² / (${p.pitch} µm)² = ${Math.floor((a * 1e6) / p.pitch ** 2).toLocaleString("en-US")}` : null; } },
    { eq: "E_attach = e_lane × 8 × bytes per token", value: (ctx) => { const b = lane(ctx), r = ctx.run; return b?.energy_per_bit_j && b.bytes_per_step && r ? `${(b.energy_per_bit_j * 1e12).toFixed(3)} pJ/bit × 8 × ${(b.bytes_per_step / r.tokens_per_step / 1e9).toFixed(2)} GB = ${((1000 * b.energy_per_bit_j * 8 * b.bytes_per_step) / r.tokens_per_step).toFixed(2)} mJ at random data; the run charges ${((1000 * (b.actual_energy_j ?? 0)) / r.tokens_per_step).toFixed(2)}` : null; } },
  ],
  sweeps: [
    { change: "HBM on the logic die, 50 µm microbumps", edit: [["base", "design:microbump_3d"], ["package", { kind: "microbump_3d" }], ["floorplan.controller_length_mm", undefined]] },
    { change: "A 64 MiB SRAM die hybrid bonded at 9 µm", edit: [["base", "design:hybrid_bond_3d"], ["package", { kind: "hybrid_bond_3d" }]] },
    { change: "Four chips on one interposer", edit: [["base", "design:interposer_4chip"], ["package", { kind: "interposer_4chip" }]] },
  ],
};
