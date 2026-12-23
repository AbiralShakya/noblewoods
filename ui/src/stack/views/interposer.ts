import { createElement } from "react";
import type { StackView } from "../types";
import { InterposerSheet, lane, rate } from "../sheets/interposer";
import { WIRING } from "./package";

const NEAR: Array<[string, string]> = [["random", "Own random data"], ["quiet", "Held still (shielded)"], ["opposite", "Always opposite"], ["same", "Always the same"]];

export const view: StackView = {
  id: "interposer", order: 65, title: "Wires in the package", about: "The lanes between the logic die and HBM: cross-section, signal at the receiver, and what the die edge carries.",
  options: { mm: 4, rate: 8, near: "random" },
  sheet: (ctx, o) => createElement(InterposerSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const p = lane(ctx, o);
    return [
      { type: "select", label: "Wiring", options: WIRING, value: p.tech, set: (k) => ctx.edit([["package.technology", k === "derived" ? undefined : k]]) },
      { type: "select", label: "Length", options: p.lengths.map((k) => [k, `${k} mm${k === "4" ? ", the HBM route" : ""}`]), value: String(p.mm), set: (v) => set({ mm: Number(v) }) },
      { type: "select", label: "Data rate", options: [4, 8, 12, 16, 32].map((r) => [r, `${r} Gb/s${r === 8 ? ", HBM4" : ""}`]), value: o.rate, set: (v) => set({ rate: Number(v) }) },
      { type: "select", label: "Neighbours in the eye", options: NEAR, value: o.near, set: (near) => set({ near }) },
    ];
  },
  facts: (ctx, o) => {
    const p = lane(ctx, o), { l } = p, d = ctx.data;
    return {
      rows: [["Driver, times the smallest inverter", l.driver.toFixed(0)], ["Driver resistance", `${l.r_drv_ohm.toFixed(0)} Ω`], ["Pad and ESD at each end", `${(l.c_pad_ff + l.c_esd_ff).toFixed(0)} fF`], ["Flip-flops at both ends", `${l.flop_ps.toFixed(1)} ps`], ["Inductance", `${l.l_nh_per_mm.toFixed(2)} nH/mm`], ["Rate with neighbours still", `${rate(l, "quiet").toFixed(2)} Gb/s`]],
      notes: [`Real INT8 weights move neighbours together often enough for a mean Miller factor of ${d.miller.delay.miller_delay_mean.toFixed(2)}, but one transfer in a thousand puts a wire at 2.`, `Check: our 2 µm RDL line loses ${d.channels.ours_cowos_r_db_per_mm.toFixed(2)} dB/mm at 4.6 GHz; TSMC's CoWoS-R line is reported at ${d.channels.cowos_r.db_per_mm} dB/mm. Its exact size is not given.`, "Length, rate and neighbours change the drawing only. Wiring changes the chip file."],
      sources: ["Dimensions and their status, published or assumed: data/packaging/technologies.json", "Capacitance: FasterCap field solutions, data/fastercap", "Driver, timing and energy: silicon/links.py, vlsr/package_lines.py", "Three coupled lossy lines, checked against ngspice: vlsr/stack/steps/interposer.py, tests/test_stack_links.py", ...d.phys.map((x: any) => `${x.authors} ${x.title}. ${x.venue}. ${x.url}`), d.channels.cowos_r.source, d.channels.hbm_edge.source],
    };
  },
};
