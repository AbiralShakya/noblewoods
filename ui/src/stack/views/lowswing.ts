import type { Ctx, Opt, Scene, StackView } from "../types";
import { build, pick } from "../scenes/lowswing";
import { chart, sigmas, tail, traces } from "../scenes/vlsi";

const LENGTHS: Array<[number, string]> = [[0, "Hybrid bond, 9 µm"], [1.8125, "Wire, 1.81 mm"], [3.625, "Wire, 3.63 mm"], [7.25, "Wire, 7.25 mm"], [14.5, "Wire, 14.5 mm"]];
const LANES = 51232, TRACKS = 36108, REACH = 0.99999;
const f1 = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));

/** Energy per bit of both links at this activity, in fJ. Every term is a solved charge times the supply. */
function price(d: any, o: Opt, node = Number(o.node), L = Number(o.length)) {
  const s: any = pick(d, node, L, o.swing, o.size), a = o.activity, k = s.link, h = s.hops, sum = (x: number[]) => h * (x[0] + a * x[1]);
  const wire = sum(k.wire), driver = sum(k.driver), latch = sum(k.latch) + sum(k.sr), clock = sum(k.clock), flop = d.flop_fj[node] * h;
  return { ...s, wire, driver, latch, clock, low: wire + driver + latch + clock, flop, full_fj: a * s.full.toggle_fj + s.full.leak_fj + flop };
}
function margins(s: any, o: Opt) {
  const m = s.link.margin_slow_mv, noise = 8, ref = 0.1 * o.swing * 500, left = m - noise - ref, z = left / s.offset.sigma_mv, count = LANES * s.hops, need = sigmas((1 - REACH) / count), y = z > 0 ? Math.exp(-count * tail(z)) : 0;
  return { m, noise, ref, left, z, need, count, y, ok: z >= need && s.link.errors === 0 };
}
/** L* = E_clk / ((a/2) c V (V (1 + o) - V_sw)): the clocked energy both ends pay, over what each mm saves. */
function breakEven(d: any, o: Opt) {
  const node = Number(o.node), V = d.supply[node], w = d.wire[node], c = w.cg + 2 * w.cc, one = price(d, o, node, 1.8125), full = d.full.find((x: any) => x.node === node && x.length === 7.25), over = full.toggle_fj / (0.5 * c * 7.25 * V * V) - 1;
  const clk = (one.link.latch[0] + one.link.clock[0] + one.link.sr[0] + one.link.wire[0] + one.link.driver[0]) - d.flop_fj[node];
  return { clk, c, over, L: clk / ((o.activity / 2) * c * V * (V * (1 + over) - o.swing)) };
}
/** Where the solved energies cross, by straight lines between the solved lengths. */
function crossing(d: any, o: Opt) {
  const xs = LENGTHS.map((x) => x[0]), g = xs.map((L) => { const p = price(d, o, Number(o.node), L); return p.low - p.full_fj; });
  for (let i = 1; i < xs.length; i++) if (g[i - 1] > 0 && g[i] <= 0) return `${(xs[i - 1] + ((xs[i] - xs[i - 1]) * g[i - 1]) / (g[i - 1] - g[i])).toFixed(1)} mm`;
  return g[0] <= 0 ? "always" : "not by 14.5 mm";
}

export const view: StackView = {
  id: "lowswing", order: 12, title: "Low-swing drivers and receivers", chip: true, about: "The same bit sent two ways, device by device. Colours are node voltages solved in ngspice.",
  options: { node: 45, length: 7.25, swing: 0.3, size: 2.5, activity: 0.5, focus: "all", colour: "swing", at: 0.02, play: true, graph: "wave" },
  build: (ctx, o) => build(ctx.data, o) as unknown as Scene,
  controls: (ctx, o, set) => {
    const sizes: number[] = ctx.data.sizes[o.node];
    return [
      { type: "select", label: "Process", options: [[45, "45 nm, FreePDK45, 1.1 V"], [7, "7 nm, ASAP7, 0.7 V"]], value: o.node, set: (v) => set({ node: Number(v), size: Number(v) === 45 ? 2.5 : 28 }) },
      { type: "select", label: "Channel", options: LENGTHS, value: o.length, set: (v) => set({ length: Number(v) }) },
      { type: "select", label: "Swing", options: ctx.data.swing.map((s: number) => [s, `${s * 1000} mV`]), value: o.swing, set: (v) => set({ swing: Number(v) }) },
      { type: "select", label: "Receiver size", options: sizes.map((s) => [s, `${s} × minimum`]), value: o.size, set: (v) => set({ size: Number(v) }) },
      { type: "slider", label: "Bits that change", min: 0.05, max: 1, step: 0.05, value: o.activity, format: (v) => `${Math.round(100 * v)}%`, set: (activity) => set({ activity }) },
      { type: "select", label: "Colours span", options: [["swing", "Swing, on the line"], ["supply", "Supply, everywhere"]], value: o.colour, set: (colour) => set({ colour }) },
      { type: "slider", label: "Time", min: 0, max: 1, step: 0.005, value: o.at, format: () => "", set: (at) => set({ at, play: false }) },
      { type: "select", label: "Plot", options: [["wave", "Voltage"], ["energy", "Energy"]], value: o.graph, set: (graph) => set({ graph }) },
    ];
  },
  tools: (_, o, set, look, scene) => [
    { type: "select", label: "Zoom to", options: [["all", "All"], ["driver", "Driver"], ["latch", "Receiver"]], value: o.focus, set: (focus) => { set({ focus }); if (scene) look(scene.focus[focus]); } },
    { type: "check", label: "Play", value: o.play, set: (play) => set({ play }) },
  ],
  facts: (ctx: Ctx, o) => {
    const d = ctx.data, s = price(d, o), m = margins(s, o), b = breakEven(d, o), wins = s.low < s.full_fj, mm = Number(o.length), bus = ctx.run?.boundaries.find((x) => x.name === "logic_controller_to_bank");
    const rows: Array<[string, string]> = [
      ["Low swing", `${f1(s.low)} fJ/bit`], ["Full swing, with its flop", `${f1(s.full_fj)} fJ/bit`], ...(mm ? [["Low swing, fJ/bit/mm", (s.low / mm).toFixed(1)] as [string, string]] : []), ["Low swing against full", wins ? `${(s.full_fj / s.low).toFixed(1)} × less` : `${(s.low / s.full_fj).toFixed(1)} × more`],
      ["Break-even length, formula", `${b.L.toFixed(1)} mm`], ["Break-even length, solved", crossing(d, o)], ["Delay to half swing", `${s.hops > 1 ? `${s.hops} clocks` : `${s.link.half_ps.toFixed(0)} ps`}`], ["Delay, full swing", `${s.full.delay_ps.toFixed(0)} ps`], ["Comparator decides in", `${s.link.decide_ps?.toFixed(0) ?? "none"} ps`],
      ["Margin at the strobe, slow", `${m.m.toFixed(0)} mV`], ["Less noise and reference", `${m.left.toFixed(0)} mV`], ["Input offset, one sigma", `${s.offset.sigma_mv.toFixed(1)} mV`], ["Margin in sigma", `${m.z.toFixed(1)}, needs ${m.need.toFixed(1)}`], ["Dies with every lane good", m.z < 2 ? "none" : m.y > 0.999999 ? "over 99.9999%" : `${(100 * m.y).toPrecision(5).replace(/0+$/, "").replace(/\.$/, "")}%`],
      ...d.art.map((x: any) => [x.label, x.value] as [string, string]),    ];
    const notes = [
      wins ? "Low swing wins here: a long wire's charge costs more than clocking a comparator every cycle." : "Low swing loses here: the comparator is clocked every cycle whether or not the bit changes, and this channel has little charge to save.",
      `Yield counts ${LANES.toLocaleString()} lanes × ${s.hops} comparator${s.hops > 1 ? "s" : ""}. Noise is 8 mV (1 mV rms, assumed) and the reference is off by 10% (assumed). Threshold mismatch is ${d.a_vt[o.node]} mV·µm, assumed: neither design kit gives it.`,
      Number(o.node) === 45 ? "An earlier Monte Carlo of this comparator gave 21.1 mV at minimum size and 13.3 mV at 2.5×. It moved the model's delvto setting, which acts about 1.2 times stronger than a true threshold shift, so those numbers are on the high side. Here each threshold is shifted exactly." : "At 7 nm the offset falls slower than one over root size: the reset devices and the strobe buffer do not grow with the latch, so the cross-coupled pair still adds more than its share. The 7 nm wire also has 12 times the resistance, so it needs a clocked stage every 1.6 mm or less, and the formula, which counts one stage, puts break-even too early.",
      "The swing rail is charged from the full supply through a linear regulator, so its energy is Q × V. The next lane is active and shielded. Clock 3,138 ps. The full-swing chain has a repeater every 1.81 mm.",
    ];
    if (bus?.actual_energy_j && ctx.run) {
      const same = (ctx.get<string | number>("process.node", "nangate45") === "nangate45") === (Number(o.node) === 45), ratio = ctx.get<number>("floorplan.bus_clock_ratio", 1), twice = ratio === 2 && Number(o.node) === 45;
      if (same && (ratio === 1 || twice)) {
        const bits = (bus.bytes_per_step ?? 0) * 8, now = bus.energy_per_bit_j! * 1e15, fj = twice ? d.twice[1].fj : price(d, { ...o, activity: 0.5 }, Number(o.node), 7.25).low, all = ctx.run.summary.step_energy_j, save = (bits * (now - fj) * 1e-15) / all;
        notes.push(`On this run the full-swing bus costs ${now.toFixed(0)} fJ/bit, ${((100 * bus.actual_energy_j) / all).toFixed(1)}% of the energy. A low-swing link over the same 7.25 mm costs ${fj.toFixed(0)} fJ/bit${twice ? `, in two stages: this chip runs the bus at twice the clock, and one stage would have only ${d.twice[0].margin_slow_mv.toFixed(0)} mV of margin` : ""}. With random bits that would save ${(100 * save).toFixed(1)}% per token. It also needs a shield per lane, ${(2 * LANES).toLocaleString()} tracks where metal 8 has ${TRACKS.toLocaleString()}, so the same layers would carry half the bits. The engine keeps full swing.`);
      }
    }
    return {
      rows, bars: { unit: "fJ", parts: [["Wire", s.wire], ["Driver gates", s.driver], ["Comparator and hold latch", s.latch], ["Strobe buffer", s.clock]] }, notes,
      warning: s.link.errors ? `${s.link.errors} of 8 bits are read wrong. The comparator's own switching kicks a line this small past the reference.` : m.ok ? undefined : `Not a safe design: the margin is ${m.z.toFixed(1)} sigma and ${m.need.toFixed(1)} are needed. Raise the swing or the receiver size.`,
      equations: ["E_low  = (a/2) c L V V_sw + E_clk", "E_full = (a/2) c L V² (1 + o)", "L* = E_clk / ((a/2) c V (V(1+o) − V_sw))", `   = ${b.clk.toFixed(1)} fJ / (${((o.activity / 2) * b.c).toFixed(1)} fF/mm × …) = ${b.L.toFixed(2)} mm`, `   c = ${b.c.toFixed(0)} fF/mm, o = ${b.over.toFixed(2)}`, "σ(V_T) = A_VT / √(W L)"],
      sources: ["Decks: vlsr/stack/steps/_vlsi_spice.py, ngspice, one hash per run in _lowswing.json", ...d.sources],
    };
  },
  plot: {
    title: (_, o) => (o.graph === "wave" ? "Voltages at the receiver (V)" : "Energy per bit against length (fJ)"), height: 150,
    note: (_, o) => (o.graph === "wave" ? "Time from the clock edge that launches a 1. Playback slows down at each edge." : "Dots: solved. Lines join them. Dashed: the break-even length from the formula."),
    draw: (c, w, h, ctx, o, scene, css) => {
      const d = ctx.data;
      if (o.graph === "energy") {
        const xs = [0, 1.8125, 3.625, 7.25, 14.5], P = xs.map((L) => price(d, o, Number(o.node), L)), top = Math.max(...P.map((p) => Math.max(p.low, p.full_fj))), st = [20, 50, 100, 200, 500].find((s) => top / s < 5) ?? 500; if (scene) scene.paint = undefined;
        chart(c, w, h, css, [["low swing", xs, P.map((p) => p.low), "--s2"], ["full swing", xs, P.map((p) => p.full_fj), "--s1"]], { x0: 0, x1: 14.5, y0: 0, y1: top, xl: "mm", yl: "", xt: [0, 2, 4, 6, 8, 10, 12, 14].map((v) => [v, String(v)]), yt: Array.from({ length: Math.floor(top / st) + 1 }, (_, i) => [i * st, String(i * st)]), marks: [[breakEven(d, o).L, ""]], dots: xs.flatMap((x, i) => [[x, P[i].low, "--s2"], [x, P[i].full_fj, "--s1"]]) }); return;
      }
      if (!scene?.waves) return; const { wl, wf, t, v } = scene.waves, end = Object.keys(wf).pop()!, S: any = [["low-swing line", t, wl.far, "--s2"], ["comparator +", t, wl.on, "--s3"], ["comparator −", t, wl.op, "--s7"], ["full-swing end", t, wf[end], "--s1"]];
      scene.paint = () => traces(c, w, h, css, S, t[0], t[t.length - 1], v * 1.05, scene.now(), "ps", [[d.period_ps, "strobe"], [2 * d.period_ps, ""]]); scene.paint();
    },
  },
};
