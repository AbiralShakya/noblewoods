import type { StackView } from "../types";
import { createElement } from "react";
import { FLAVOURS, GatingSheet, fit, idle, law, modeOf, offOf, swing, voltage, wakeOf } from "../sheets/gating";

const time = (ns: number) => (ns >= 1000 ? `${(ns / 1000).toFixed(1)} µs` : `${ns.toFixed(0)} ns`);

export const view: StackView = {
  id: "gating", order: 16, title: "Leakage, power gating and voltage", chip: true, about: "What the chip burns while it waits: the leakage of one transistor, a power gate and its break-even, and energy against supply voltage.",
  options: { node: 45, flavour: "VTL", temp: 25, idle: 1000, depth: 300, busy: 0.1 },
  sheet: (ctx, o) => createElement(GatingSheet, { ctx, o }),
  controls: (ctx, o, set) => [
    { type: "select", label: "When arrays wait", options: [["off", "Clock gating only"], ["gate", "Finish early, then power off"], ["dvfs", "Slow down, lower the voltage"]], value: modeOf(ctx), set: (m) => ctx.edit([["power.power_gating", m === "gate" ? "race_to_idle" : undefined], ["power.dvfs", m === "dvfs" ? "array_kernels" : undefined], ...(m !== "off" && !ctx.get<string>("power.clock_gating", "off").includes("arrays") ? ([["power.clock_gating", "arrays+vector"]] as Array<[string, unknown]>) : [])]) },
    { type: "select", label: "Process", options: [[45, "45 nm, FreePDK45"], [7, "7 nm, ASAP7"]], value: o.node, set: (v) => set({ node: Number(v), flavour: Number(v) === 45 ? "VTL" : "rvt" }) },
    { type: "select", label: "Threshold", options: FLAVOURS[Number(o.node)], value: fit(o).flavour, set: (flavour) => set({ flavour }) },
    { type: "slider", label: "Temperature", min: 0, max: 125, step: 5, value: o.temp, unit: "°C", set: (temp) => set({ temp }) },
    { type: "slider", label: "Array idle for", min: 50, max: 1500, step: 50, value: Math.min(1500, o.idle), format: time, set: (v) => set({ idle: v }) },
    { type: "slider", label: "Gate delays per cycle", min: 20, max: 300, step: 10, value: o.depth, set: (depth) => set({ depth }) },
    { type: "slider", label: "Gates that switch", min: 0.02, max: 0.5, step: 0.02, value: o.busy, format: (v) => `${Math.round(100 * v)}%`, set: (busy) => set({ busy }) },
  ],
  facts: (ctx, given) => {
    const o = fit(given), d = ctx.data, node = Number(o.node), g = wakeOf(d, o.temp), q = voltage(d, o), f = law(q.rows, node), p = idle(ctx), save = (g.p_on_w - g.p_off_w) * o.idle * 1e-9 - g.wake_j;
    return {
      rows: [["Growth of leakage, 25 to 125 °C", `${(offOf(d, node, o.flavour, 125) / offOf(d, node, o.flavour, 25)).toFixed(1)} ×`], ["Gate voltage per 10 × current", `${swing(d, node, o.flavour, 25).toFixed(0)} mV`], ["Break-even of the header", `${time(g.breakeven_ns)}, ${(g.breakeven_ns / d.period_ns).toFixed(0)} cycles`], [`Saved over ${time(o.idle)}`, `${(save * 1e9).toFixed(1)} nJ`], ["Peak wake current", `${(g.peak_a * 1000).toFixed(0)} mA`], ["Fitted threshold and exponent", `${f.vt.toFixed(2)} V, ${f.a.toFixed(2)}`], ["Fit error in its range", `${(100 * f.err).toFixed(1)}%`], ...(p ? [["Leakage and standby, this run", `${p.static.toFixed(1)} W`]] as Array<[string, string]> : [])],
      warning: save < 0 ? "This pause is too short: waking costs more than sleeping saves." : undefined,
      equations: ["I_off ∝ exp(−(V_T − η V_DS) / (n kT/q))", "t_even = E_wake / (P_on − P_gated)", `       = ${(g.wake_j * 1e9).toFixed(2)} nJ / ${((g.p_on_w - g.p_off_w) * 1000).toFixed(1)} mW = ${g.breakeven_ns.toFixed(0)} ns`, "delay ∝ V / (V − V_T)^α", "E = a C V² + I_leak V · t_cycle"],
      notes: [
        node === 45 ? "The 45 nm card models almost no junction or band-to-band current, so its leakage into the body is a lower bound. Gate tunnelling is part of the off current and hardly changes with temperature." : "A fin gated on three sides turns off almost ideally. What is left in the channel is thermal and grows fast with heat.",
        "Nothing in a gated array survives. Weights are loaded again from the on-die memory. The header is sized for the array's leakage, not its working current: one that carries full work would be many times wider and cost more to switch.",
        "The solved header was studied at 27 and 85 °C. Temperatures below 57 °C use the first, the rest the second. The voltage curves are at 25 and 85 °C.",
        String(ctx.get<string | number>("process.node", "nangate45")) !== "nangate45" ? "The engine uses the 45 nm break-even at this node too unless accuracy.power_gate_breakeven says by_node. The 7 nm header needs 5.9 µs when cool." : "",
        `Supply drop on the 45 nm die grid is ${d.ir_mv.worst} mV at worst against a budget of ${d.ir_mv.budget} mV. It is not in these curves.`,
      ].filter(Boolean),
      sources: d.sources,
    };
  },
};
