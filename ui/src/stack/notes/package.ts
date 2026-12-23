import type { Note } from "../types";
import { pack } from "../sheets/package";

const lane = (ctx: Parameters<Note["equations"][number]["value"]>[0]) => ctx.run?.boundaries.find((b) => b.name === "hbm_attachment");

export const note: Note = {
  limit: "Side-by-side packaging spends edge: two HBM4 outlines take 28.4 mm of a 29.0 mm die side, and each lane drives 4 mm of wire at 0.25 pJ per bit. Stacking HBM on the die removes both, and gains no speed here, because arrays and SRAM ports set the time.",
  equations: [
    { eq: "sites = A_die / p²", value: (ctx) => { const p = pack(ctx), a = ctx.run?.geometry.dies.find((d) => d.role === "logic")?.area_mm2; return a ? `${a.toFixed(0)} mm² / (${p.pitch} µm)² = ${Math.floor((a * 1e6) / p.pitch ** 2).toLocaleString("en-US")}` : null; } },
    { eq: "E_attach = e_lane × 8 × bytes per token", value: (ctx) => { const b = lane(ctx), r = ctx.run; return b?.energy_per_bit_j && b.bytes_per_step && r ? `${(b.energy_per_bit_j * 1e12).toFixed(3)} pJ/bit × 8 × ${(b.bytes_per_step / r.tokens_per_step / 1e9).toFixed(2)} GB = ${((1000 * b.energy_per_bit_j * 8 * b.bytes_per_step) / r.tokens_per_step).toFixed(2)} mJ at random data; the run charges ${((1000 * (b.actual_energy_j ?? 0)) / r.tokens_per_step).toFixed(2)}` : null; } },
  ],
  consequence: "Choose the package for capacity, edge and heat before speed. The attachment is 2.0 mJ of 232 mJ per token, so moving from 2.5D to microbumps can save at most 0.9%, and the longer average bus route on the die takes back more than that.",
  sweeps: [
    { change: "HBM on the logic die, 50 µm microbumps", edit: [["base", "design:microbump_3d"], ["package", { kind: "microbump_3d" }], ["floorplan.controller_length_mm", undefined]], result: "263.0 tok/s, unchanged. 235 mJ per token (+1.1%): the lane falls from 0.250 to 0.024 pJ per bit, and the on-die bus rises from 0.48 to 0.91 pJ per bit." },
    { change: "A 64 MiB SRAM die hybrid bonded at 9 µm", edit: [["base", "design:hybrid_bond_3d"], ["package", { kind: "hybrid_bond_3d" }]], result: "263.0 tok/s, unchanged. 259 mJ per token (+11%) and 68.0 W: the added SRAM leaks 6.9 W and removes 0.3% of the HBM traffic." },
    { change: "Four chips on one interposer", edit: [["base", "design:interposer_4chip"], ["package", { kind: "interposer_4chip" }]], result: "923.7 tok/s (3.5 times) at 247 mJ per token (+7%) and 228 W." },
  ],
  open: "The lane energy leaves out the PHY: clocking, serialisers and training. Measured interfaces take 0.5 pJ per bit in Intel 4, 1.4 in 32 nm and 5.3 in 45 nm. We found no HBM PHY built in 45 nm; at 1.4 the token here would cost 12 mJ more (5%). Yield and assembly cost are not in these numbers. Every package runs at 25 °C on this page; the heat step gives the temperatures.",
};
