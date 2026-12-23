import type { StackView } from "../types";
import { createElement } from "react";
import { LENGTHS, LowSwingSheet, breakEven, crossing, margins, onBus, price } from "../sheets/lowswing";

const f1 = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));

export const view: StackView = {
  id: "lowswing", order: 12, title: "Low-swing drivers and receivers", chip: true, about: "A 300 mV link beside a repeated full-swing wire: the transistors, the solved node voltages, and the length at which the clocked receiver pays for itself.",
  options: { node: 45, length: 7.25, swing: 0.3, size: 2.5, activity: 0.5 },
  sheet: (ctx, o) => createElement(LowSwingSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const sizes: number[] = ctx.data.sizes[o.node];
    return [
      { type: "select", label: "Channel", options: LENGTHS, value: o.length, set: (v) => set({ length: Number(v) }) },
      { type: "select", label: "Swing", options: ctx.data.swing.map((s: number) => [s, `${s * 1000} mV`]), value: o.swing, set: (v) => set({ swing: Number(v) }) },
      { type: "select", label: "Receiver size", options: sizes.map((s) => [s, `${s} × minimum`]), value: o.size, set: (v) => set({ size: Number(v) }) },
      { type: "slider", label: "Bits that change", min: 0.05, max: 1, step: 0.05, value: o.activity, format: (v) => `${Math.round(100 * v)}%`, set: (activity) => set({ activity }) },
      { type: "select", label: "Process", options: [[45, "45 nm, FreePDK45, 1.1 V"], [7, "7 nm, ASAP7, 0.7 V"]], value: o.node, set: (v) => set({ node: Number(v), size: Number(v) === 45 ? 2.5 : 28 }) },
    ];
  },
  facts: (ctx, o) => {
    const d = ctx.data, s = price(d, o), lanes = onBus(ctx, o)?.lanes ?? 27168, m = margins(s, o, lanes), b = breakEven(d, o), x = crossing(d, o), mm = Number(o.length);
    return {
      rows: [["Low swing", `${f1(s.low)} fJ/bit`], ["Full swing, with its flop", `${f1(s.full_fj)} fJ/bit`], ["Break-even, formula", `${b.L.toFixed(1)} mm`], ["Break-even, solved", x === null ? "not by 14.5 mm" : `${x.toFixed(1)} mm`], ["Delay to half swing", s.hops > 1 ? `${s.hops} clocks` : `${s.link.half_ps.toFixed(0)} ps`], ["Delay, full swing", `${s.full.delay_ps.toFixed(0)} ps`],
        ["Margin at the strobe, slow", `${m.m.toFixed(0)} mV`], ["Less noise and reference", `${m.left.toFixed(0)} mV`], ["Offset, one sigma", `${s.offset.sigma_mv.toFixed(1)} mV`], ["Margin in sigma", `${m.z.toFixed(1)}, needs ${m.need.toFixed(1)}`], ["Dies with every lane good", m.z < 2 ? "none" : m.y > 0.999999 ? "over 99.9999%" : `${(100 * m.y).toPrecision(4)}%`]],
      bars: { unit: "fJ", parts: [["Wire", s.wire], ["Driver gates", s.driver], ["Comparator and hold latch", s.latch], ["Strobe buffer", s.clock]] },
      warning: s.link.errors ? `${s.link.errors} of 8 bits are read wrong. The comparator's own switching kicks a line this small past the reference.` : m.ok ? undefined : `The margin is ${m.z.toFixed(1)} sigma and ${m.need.toFixed(1)} are needed. Raise the swing or the receiver size.`,
      equations: ["E_low  = (a/2) c L V V_sw + E_clk", "E_full = (a/2) c L V² (1 + o)", "L* = E_clk / ((a/2) c V (V(1+o) − V_sw))", `   = ${b.clk.toFixed(1)} fJ / (${((o.activity / 2) * b.c).toFixed(1)} fF/mm × …) = ${b.L.toFixed(2)} mm`, `   c = ${b.c.toFixed(0)} fF/mm, o = ${b.over.toFixed(2)}`, "σ(V_T) = A_VT / √(W L)"],
      notes: [
        `Yield counts ${lanes.toLocaleString("en-US")} lanes × ${s.hops} comparator${s.hops > 1 ? "s" : ""}. Noise is 8 mV (1 mV rms, assumed) and the reference is off by 10% (assumed). Threshold mismatch is ${d.a_vt[o.node]} mV·µm, assumed: neither design kit gives it.`,
        Number(o.node) === 45 ? "An earlier Monte Carlo of this comparator gave 13.3 mV at 2.5× minimum. It moved the model's delvto setting, which acts about 1.2 times stronger than a true threshold shift. Here each threshold is shifted exactly." : "At 7 nm the offset falls slower than one over root size, because the reset devices and the strobe buffer do not grow with the latch. The wire has 12 times the resistance of the 45 nm one, so it needs a clocked stage every 1.6 mm or less.",
        `The swing rail is charged from the full supply through a linear regulator, so its energy is Q × V. Clock ${d.period_ps.toLocaleString("en-US")} ps. The full-swing chain has a repeater every 1.81 mm.`,
        mm && s.hops === 1 && Number(o.node) === 45 ? `At half this clock period one 7.25 mm stage keeps only ${d.twice[0].margin_slow_mv.toFixed(0)} mV of margin at the slow corner. Two stages keep ${d.twice[1].margin_slow_mv.toFixed(0)} mV and cost ${d.twice[1].fj.toFixed(0)} fJ.` : "",
      ].filter(Boolean),
      sources: ["Decks: vlsr/stack/steps/_vlsi_spice.py, ngspice, one hash per run in _lowswing.json", ...d.sources.filter((x: string) => !x.startsWith("Lanes:")), "Lanes: this run"],
    };
  },
};
