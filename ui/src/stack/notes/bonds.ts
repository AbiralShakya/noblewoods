import type { Note } from "../types";
import { contacts, landing, memoryBandwidth } from "../sheets/bonds";
import { view } from "../views/bonds";

const f = (v: number) => (v >= 100 ? Math.round(v).toLocaleString() : String(Number(v.toPrecision(3)))), of = (ctx: Parameters<Note["equations"][0]["value"]>[0]) => contacts(ctx.all.bonds, view.options);
export const note: Note = {
  limit: "Contact density, which goes as 1 / pitch²: 59 per mm² for C4 bumps, 772 for 36 µm microbumps, 12,346 for a 9 µm hybrid bond. It decides how much bandwidth can enter through the face of a die and how slowly each wire may run.",
  equations: [
    { eq: "C = 2 (C_pad + C_ESD)", value: (c) => of(c).map((x) => `${x.name} ${f(x.c)} fF`).join(", ") },
    { eq: "E = C V² / 4, random data, 1.1 V", value: (c) => of(c).map((x) => `${f(x.fj)}`).join(", ") + " fJ per bit" },
    { eq: "area = BW / (rate × ½ × density), 1 Gb/s each", value: (c) => `${f(memoryBandwidth(c))} TB/s: ` + of(c).map((x) => `${f(landing(x, memoryBandwidth(c), 1))}`).join(", ") + " mm²" },
  ],
  consequence: "At 1 Gb/s per contact, this chip's memory bandwidth takes 10% of the die through microbumps and 0.6% through hybrid bonds. C4 bumps would need more than the whole die, so HBM sits beside the logic on an interposer and runs 2,048 pins at 8 Gb/s. Stacked SRAM and DRAM use hybrid bonds and run at the core clock without serialisers.",
  sweeps: [
    { change: "Hybrid bond pitch 9 to 3 µm", set: { hybrid: 3, focus: "hybrid" }, result: "12,346 to 111,111 contacts per mm²; landing area for 4.1 TB/s 5.3 to 0.59 mm²" },
    { change: "5 V ESD rating on the microbump, from 30 V", set: { esd: "5", focus: "micro" }, result: "Load 58.9 to 17.4 fF, energy 17.8 to 5.3 fJ per bit" },
    { change: "Heat flux 0.5 to 1.5 W/mm²", set: { heat: 1.5 }, result: "Drop across the joint: microbump 4.0 to 12 K, hybrid 0.48 to 1.4 K" },
  ],
  open: "Clocking, receivers and repair are not in these energies. ESD load above 5 V is scaled in proportion from one cell. The microbump's heat was measured at 50 µm pitch and is applied to all pitches. No bond yield is modelled.",
};
