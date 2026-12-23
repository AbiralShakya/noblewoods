import type { Ctx, Opt, Scene, StackView } from "../types";
import { amp, build, energyAt, leakOf, supplyRows } from "../scenes/gating";
import { chart, traces } from "../scenes/vlsi";

const FLAVOURS: Record<number, Array<[string, string]>> = { 45: [["VTL", "Low threshold (this chip)"], ["VTG", "Standard threshold"], ["VTH", "High threshold"]], 7: [["slvt", "Super low threshold"], ["lvt", "Low threshold"], ["rvt", "Regular (this chip's cells)"], ["sram", "Memory, highest"]] };
const time = (ns: number) => (ns >= 1000 ? `${(ns / 1000).toFixed(1)} µs` : `${ns.toFixed(0)} ns`);

/** Alpha-power law fitted to the solved delays above 0.7 V at 45 nm and 0.55 V at 7 nm. */
function law(rows: any[], node: number) {
  const hi = rows.filter((r) => r.v >= (node === 45 ? 0.7 : 0.55)); let best = { err: 9, vt: 0, a: 1, k: 1 };
  for (let vt = 0.1; vt < 0.5; vt += 0.01) for (let a = 0.8; a < 2; a += 0.02) { const k = Math.exp(hi.reduce((s, r) => s + Math.log((r.fo4_ps * (r.v - vt) ** a) / r.v), 0) / hi.length), err = Math.max(...hi.map((r) => Math.abs(Math.log((r.fo4_ps * (r.v - vt) ** a) / (k * r.v))))); if (err < best.err) best = { err, vt, a, k }; }
  return { ...best, at: (v: number) => (v > best.vt + 0.03 ? (best.k * v) / (v - best.vt) ** best.a : null) };
}
function mode(ctx: Ctx) { return ctx.get<string>("power.power_gating", "off") === "race_to_idle" ? "gate" : ctx.get<string>("power.dvfs", "off") === "array_kernels" ? "dvfs" : "off"; }

export const view: StackView = {
  id: "gating", order: 16, title: "Leakage, power gating and voltage", chip: true, about: "What a chip burns while it waits, and the three ways to burn less.",
  options: { view: "leak", node: 45, flavour: "VTL", temp: 25, idle: 1000, depth: 300, busy: 0.1, at: 0.02, play: true },
  build: (ctx, o) => build(ctx.data, o) as unknown as Scene,
  controls: (ctx, o, set) => [
    { type: "select", label: "Show", options: [["leak", "Leakage in one transistor"], ["header", "Power gate"], ["supply", "Supply voltage"], ["back", "Power from the back"]], value: o.view, set: (view) => set({ view }) },
    ...(o.view === "leak" || o.view === "supply" ? [{ type: "select" as const, label: "Process", options: [[45, "45 nm, FreePDK45"], [7, "7 nm, ASAP7"]] as Array<[number, string]>, value: o.node, set: (v: string) => set({ node: Number(v), flavour: Number(v) === 45 ? "VTL" : "rvt" }) }] : []),
    ...(o.view === "leak" ? [{ type: "select" as const, label: "Threshold", options: FLAVOURS[o.node], value: o.flavour, set: (flavour: string) => set({ flavour }) }, { type: "slider" as const, label: "Temperature", min: 0, max: 125, step: 5, value: o.temp, unit: "°C", set: (temp: number) => set({ temp }) }] : []),
    ...(o.view === "header" || o.view === "supply" ? [{ type: "select" as const, label: "Temperature", options: (o.view === "header" ? [[27, "27 °C"], [85, "85 °C"]] : [[25, "25 °C"], [85, "85 °C"]]) as Array<[number, string]>, value: o.temp > 56 ? 85 : o.view === "header" ? 27 : 25, set: (v: string) => set({ temp: Number(v) }) }] : []),
    ...(o.view === "header" ? [{ type: "slider" as const, label: "Idle for", min: 50, max: 4000, step: 50, value: o.idle, format: time, set: (idle: number) => set({ idle }) }] : []),
    ...(o.view === "supply" ? [{ type: "slider" as const, label: "Gates per cycle", min: 20, max: 300, step: 10, value: o.depth, set: (depth: number) => set({ depth }) }, { type: "slider" as const, label: "Gates that switch", min: 0.02, max: 0.5, step: 0.02, value: o.busy, format: (v: number) => `${Math.round(100 * v)}%`, set: (busy: number) => set({ busy }) }] : []),
    { type: "select", label: "When arrays wait", options: [["off", "Clock gating only"], ["gate", "Finish early, then power off"], ["dvfs", "Slow down, lower the voltage"]], value: mode(ctx), set: (m) => ctx.edit([["power.power_gating", m === "gate" ? "race_to_idle" : undefined], ["power.dvfs", m === "dvfs" ? "array_kernels" : undefined], ...(m !== "off" && !ctx.get<string>("power.clock_gating", "off").includes("arrays") ? ([["power.clock_gating", "arrays+vector"]] as Array<[string, unknown]>) : [])]) },
  ],
  tools: (_, o, set) => (o.view === "header" ? [{ type: "slider", label: "Time", min: 0, max: 1, step: 0.005, value: o.at, format: () => "", set: (at) => set({ at, play: false }) }, { type: "check", label: "Play", value: o.play, set: (play) => set({ play }) }] : []),
  facts: (ctx, o: Opt) => {
    const d = ctx.data, art = (n: number[]) => n.map((i) => [d.art[i].label, d.art[i].value] as [string, string]), w: any = ctx.run?.background.by_component_w, now: Array<[string, string]> = w && ctx.run ? [["Leakage and standby, this run", `${w.static.toFixed(1)} W`], ["Share of its power", `${((100 * w.static) / ctx.run.summary.power_w).toFixed(0)}%`]] : [];
    const chip = "This run's standby power also holds the memory stacks' standby and refresh, which no setting here touches.";
    if (o.view === "leak") {
      const k = leakOf(d, o.node, o.flavour, o.temp), a = leakOf(d, o.node, o.flavour, 25), z = leakOf(d, o.node, o.flavour, 125), sum = (x: any) => x.channel + x.gate_off + x.body, c = d.idvg.find((x: any) => x.node === o.node && x.flavour === o.flavour && x.temp === 25), i = c.vg.findIndex((v: number) => v >= (o.node === 45 ? 0.1 : 0.12)), S = (1000 * (c.vg[i + 1] - c.vg[i - 1])) / (c.log_i[i + 1] - c.log_i[i - 1]), biggest = k.channel >= k.gate_off && k.channel >= k.body ? "The channel" : k.gate_off >= k.body ? "Tunnelling through the gate oxide" : "Leakage from drain to body";
      return {
        rows: [["Channel, off", amp(k.channel)], ["Gate oxide, off", amp(k.gate_off)], ["Gate oxide, on", amp(k.gate_on)], ["Drain to body", amp(k.body)], ["Total when off", amp(sum(k))], ["Growth, 25 to 125 °C", `${(sum(z) / sum(a)).toFixed(1)} ×`], ["Gate voltage per 10 × current", `${S.toFixed(0)} mV`], ...now],
        equations: ["I_off ∝ exp(−(V_T − η V_DS) / (n kT/q))", "S = n (kT/q) ln 10, at least 60 mV at 25 °C"],
        notes: [`Currents are per ${o.node === 45 ? "µm of gate width" : "fin"}, solved from the design kit's own model at the full supply. ${biggest} is the largest path here.`, "The arrows' width follows the log of the current. Raising the threshold cuts the channel current by orders of magnitude and leaves gate tunnelling almost alone.", o.node === 45 ? "This card models almost no junction or band-to-band current, so the path into the body is a lower bound." : "A fin gated on three sides turns off almost ideally. What is left in the channel is thermal and grows fast with heat; the path into the body hardly changes.", chip],
        sources: d.sources,
      };
    }
    if (o.view === "header") {
      const g = d.wake.find((x: any) => x.temp === (o.temp > 56 ? 85 : 27)), save = (g.p_on_w - g.p_off_w) * o.idle * 1e-9 - g.wake_j, cyc = g.breakeven_ns / d.period_ns, s7 = d.gate_7.find((x: any) => x.temp === g.temp), eng = ctx.get<string | number>("process.node", "nangate45");
      return {
        rows: [["Leakage, on", `${(g.p_on_w * 1000).toFixed(1)} mW`], ["Leakage, gated", `${(g.p_off_w * 1e6).toFixed(1)} µW`], ["Energy to wake", `${(g.wake_j * 1e9).toFixed(2)} nJ`], ["Break-even", `${time(g.breakeven_ns)}, ${cyc.toFixed(0)} cycles`], [`Saved over ${time(o.idle)}`, `${(save * 1e9).toFixed(1)} nJ`], ["Peak wake current", `${(g.peak_a * 1000).toFixed(0)} mA`], ["Wake to 95%", g.wake_ns ? time(g.wake_ns) : "never reaches it"], ["7 nm break-even, same heat", time(s7.breakeven_ns)], ...now, ...art([3])],
        equations: ["t_even = E_wake / (P_on − P_gated)", `       = ${(g.wake_j * 1e9).toFixed(2)} nJ / ${((g.p_on_w - g.p_off_w) * 1000).toFixed(1)} mW = ${g.breakeven_ns.toFixed(0)} ns`],
        warning: save < 0 ? "This pause is too short: waking costs more than sleeping saves." : g.wake_ns == null ? "At 85 °C the array leaks more, and this header, sized at 27 °C, only brings the rail to 96% of what it should. A real one is sized hot." .replace("96%", `${((100 * g.rail_on) / g.supply).toFixed(0)}%`).replace(" of what it should", " of the supply") : undefined,
        notes: [`Nothing in the array survives: the rail falls to ${(1000 * g.rail[59]).toFixed(0)} mV. Weights are loaded again from the on-die memory, and anything else must move to memory or to a retention flop, a second small latch on the live supply.`, "The header is sized for the array's leakage, not its working current, so it can feed a sleeping array and not a computing one. A header for full work would be many times wider and cost more to switch.", `The engine gates pauses longer than ${d.engine_breakeven_ns} ns, because arrays must wake a few at a time to keep the supply steady.${eng !== "nangate45" ? " It uses that 45 nm break-even at this node too. The 7 nm study above says it should be much longer when cool, so the saving shown for this chip is too good." : ""}`, chip],
        sources: d.sources,
      };
    }
    if (o.view === "supply") {
      const rows = supplyRows(d, o.node, o.temp), nom = o.node === 45 ? 1.1 : 0.7, E = rows.map((r: any) => energyAt(r, o.depth, o.busy)), tot = E.map((e: any) => e.dyn + e.leak), n = rows.findIndex((r: any) => r.v === nom), b = tot.indexOf(Math.min(...tot)), f = law(rows, o.node);
      return {
        rows: [["Least energy at", `${rows[b].v} V`], ["Energy there", `${((100 * tot[b]) / tot[n]).toFixed(0)}%`], ["Time there", `${(E[b].cyc / E[n].cyc).toFixed(1)} ×`], ["Leakage share, nominal", `${((100 * E[n].leak) / tot[n]).toFixed(1)}%`], ["Leakage share, least energy", `${((100 * E[b].leak) / tot[b]).toFixed(0)}%`], ["Fitted threshold", `${f.vt.toFixed(2)} V`], ["Fitted exponent", f.a.toFixed(2)], ["Fit error in its range", `${(100 * f.err).toFixed(1)}%`], ...now, ...art([4])],
        equations: ["delay ∝ V / (V − V_T)^α", "E = a C V² + I_leak V · t_cycle"],
        notes: ["Blue is switching and red is leakage, for one gate over one cycle. Lower voltage cuts switching by its square, but the cycle stretches and leakage runs longer, so the total turns up again.", `The array's cycle is about 300 gate delays at 45 nm. The engine lowers the voltage only to 0.70 V, where its fitted law holds.`, "Near the threshold a small change in threshold moves the delay a lot. These curves have no mismatch between devices, so real minimum voltages are higher, and memory cells fail before logic does.", chip],
        sources: d.sources,
      };
    }
    return {
      rows: [["Drop on our 45 nm grid, worst", `${d.ir_mv.worst} mV`], ["Budget", `${d.ir_mv.budget} mV`], ["Share of the 1.1 V supply", `${((100 * d.ir_mv.worst) / 1100).toFixed(1)}%`], ...art([0, 1, 2])],
      notes: ["From the front, current crosses every metal layer to reach a transistor and takes tracks the signals need. From the back it goes through short thick wires, and the front is left to signals.", "The order of the layers is right. Thickness, width and count are not to scale, and the 18A and A16 drawings follow the makers' public descriptions, not a layout.", "The engine has no backside power option. This view is for comparison only and changes nothing in the run.", "Thinned silicon spreads heat less well, so a die like this needs its cooling designed with it."],
      sources: d.sources,
    };
  },
  plot: {
    title: (_, o) => ({ leak: "Channel current against gate voltage (A)", header: "Array supply (V) and current drawn (A)", supply: "Gate delay against supply (ps)", back: "" } as Record<string, string>)[o.view] || "Supply drop, ours against budget (mV)", height: 140,
    note: (_, o) => ({ leak: o.node === 45 ? "Per µm of width, drain at 1.1 V. Current at 0 V is the leakage." : "Per fin, drain at 0.7 V. Current at 0 V is the leakage.", header: "Gated at 0, woken at 2 µs. Current is scaled so its peak fills the axis.", supply: "One gate driving four like it. Dashed: the fitted law.", back: "45 nm die grid, supply plus ground, at the memory controllers." } as Record<string, string>)[o.view],
    draw: (c, w, h, ctx, o, scene, css) => {
      const d = ctx.data; if (scene && o.view !== "header") scene.paint = undefined;
      if (o.view === "leak") { const g = (T: number) => d.idvg.find((x: any) => x.node === o.node && x.flavour === o.flavour && x.temp === T), a = g(25), b = g(125), p = (x: any) => x.log_i.map((v: number) => 10 ** v), top = o.node === 45 ? 1e-2 : 1e-4, bot = 10 ** Math.floor(Math.min(...a.log_i)); chart(c, w, h, css, [["25 °C", a.vg, p(a), "--s1"], ["125 °C", b.vg, p(b), "--s2"]], { x0: 0, x1: a.vg[a.vg.length - 1], y0: bot, y1: top, log: true, xl: "V", yl: "", xt: (o.node === 45 ? [0, 0.2, 0.4, 0.6, 0.8, 1] : [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).map((v) => [v, String(v)]), yt: [[1e-12, "1 p"], [1e-9, "1 n"], [1e-6, "1 µ"], [1e-3, "1 m"]].filter(([v]) => Number(v) <= top && Number(v) >= bot) }); return; }
      if (o.view === "header") { if (!scene?.w) return; const g = scene.w, k = g.supply / g.peak_a; scene.paint = () => traces(c, w, h, css, [["array supply", g.t, g.rail, "--s1"], ["current", g.t, g.current.map((x: number) => x * k), "--s2"], ["sleep signal", g.t, g.gate, "--ink-3"]], 0, g.t[g.t.length - 1], g.supply * 1.05, scene.now(), "ns", [[g.off_ns, ""]]); scene.paint(); return; }
      if (o.view === "supply") { const r = supplyRows(d, o.node, o.temp), f = law(r, o.node), xs = Array.from({ length: 80 }, (_, i) => r[0].v + (i * (r[r.length - 1].v - r[0].v)) / 79); chart(c, w, h, css, [["solved", r.map((x: any) => x.v), r.map((x: any) => x.fo4_ps), "--s1"], ["law", xs, xs.map(f.at), "--s2", true]], { x0: r[0].v, x1: r[r.length - 1].v, y0: 8, y1: Math.max(...r.map((x: any) => x.fo4_ps)), log: true, xl: "V", yl: "", xt: r.filter((_: any, i: number) => i % 2 === 0).map((x: any) => [x.v, String(x.v)]), yt: [10, 30, 100, 300, 1000].map((v) => [v, String(v)]).filter(([v]) => Number(v) < Math.max(...r.map((x: any) => x.fo4_ps))), dots: r.map((x: any) => [x.v, x.fo4_ps, "--s1"]) }); return; }
      const { worst, budget } = d.ir_mv, X = (v: number) => 90 + (v / 30) * (w - 130); c.clearRect(0, 0, w, h); c.textAlign = "left"; [["Worst drop", worst, "--s1"], ["Budget", budget, "--ink-3"]].forEach(([n, v, col], i) => { const y = 34 + i * 40; c.fillStyle = css("--ink-2"); c.fillText(String(n), 6, y + 12); c.fillStyle = css(String(col)); c.fillRect(90, y, X(Number(v)) - 90, 16); c.fillStyle = css("--ink"); c.fillText(String(v), X(Number(v)) + 6, y + 12); });
    },
  },
};
