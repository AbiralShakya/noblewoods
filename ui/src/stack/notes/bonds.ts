import type { Note } from "../types";
import { contacts, landing, memoryBandwidth } from "../sheets/bonds";
import { view } from "../views/bonds";

const f = (v: number) => (v >= 100 ? Math.round(v).toLocaleString() : String(Number(v.toPrecision(3)))), of = (ctx: Parameters<Note["equations"][0]["value"]>[0]) => contacts(ctx.all.bonds, view.options);
export const note: Note = {
  equations: [
    { eq: "C = 2 (C_pad + C_ESD)", value: (c) => of(c).map((x) => `${x.name} ${f(x.c)} fF`).join(", ") },
    { eq: "E = C V² / 4, random data, 1.1 V", value: (c) => of(c).map((x) => `${f(x.fj)}`).join(", ") + " fJ per bit" },
    { eq: "area = BW / (rate × ½ × density), 1 Gb/s each", value: (c) => `${f(memoryBandwidth(c))} TB/s: ` + of(c).map((x) => `${f(landing(x, memoryBandwidth(c), 1))}`).join(", ") + " mm²" },
  ],
  sweeps: [
    { change: "Hybrid bond pitch 9 to 3 µm", set: { hybrid: 3, focus: "hybrid" } },
    { change: "5 V ESD rating on the microbump, from 30 V", set: { esd: "5", focus: "micro" } },
    { change: "Heat flux 0.5 to 1.5 W/mm²", set: { heat: 1.5 } },
  ],
};
