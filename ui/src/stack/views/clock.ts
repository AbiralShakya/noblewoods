import type { StackView } from "../types";
import { createElement } from "react";
import { ClockSheet, budget, flopOf, power, worst } from "../sheets/clock";

const ps = (x: number) => `${x.toFixed(1)} ps`;
const GATE: Array<[string, string]> = [["off", "Never stopped"], ["arrays", "Idle matrix arrays"], ["vector", "Idle vector banks"], ["arrays+vector", "Both"]];

export const view: StackView = {
  id: "clock", order: 14, title: "Clocks, latches and timing", chip: true, about: "The cells that hold a bit between cycles, solved around one clock edge, and the tree that has to bring that edge to every block.",
  options: { view: "flop", node: 45, corner: "typical", edge: 4 },
  sheet: (ctx, o) => createElement(ClockSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const view = o.view === "tree" ? "flop" : o.view, list = flopOf(ctx.data, o.node, o.corner).edges as any[];
    return [
      { type: "select", label: "Cell", options: [["flop", "Flip-flop"], ["latch", "Latch"], ["gate", "Clock gate"]], value: view, set: (v) => set({ view: v }) },
      { type: "select", label: "Cell library", options: (view === "latch" ? [[45, "45 nm, NanGate45"]] : [[45, "45 nm, NanGate45"], [7, "7 nm, ASAP7"]]) as Array<[number, string]>, value: view === "latch" ? 45 : o.node, set: (v: string) => set({ node: Number(v) }) },
      ...(view === "flop" ? [
        { type: "select" as const, label: "Corner", options: ["slow", "typical", "fast"].map((c) => { const q: any = flopOf(ctx.data, o.node, c); return [c, `${c[0].toUpperCase()}${c.slice(1)}, ${q.supply} V, ${q.temp} °C`] as [string, string]; }), value: o.corner, set: (corner: string) => set({ corner }) },
        { type: "slider" as const, label: "Data arrives", min: 0, max: list.length - 1, step: 1, value: Math.min(o.edge, list.length - 1), format: (i: number) => { const x = list[i].lead_ps; return x >= 0 ? `${x.toFixed(0)} ps early` : `${(-x).toFixed(0)} ps late`; }, set: (edge: number) => set({ edge }) }] : []),
      { type: "select", label: "Clock gating", options: GATE, value: ctx.get<string>("power.clock_gating", "off"), set: (v) => ctx.edit([["power.clock_gating", v], ...(v === "off" || v === "vector" ? ([["power.power_gating", undefined], ["power.dvfs", undefined]] as Array<[string, unknown]>) : [])]) },
    ];
  },
  facts: (ctx, o) => {
    const d = ctx.data, q = d.tree, b = budget(ctx), p = power(ctx), w = worst(flopOf(d, o.node, o.corner)), fast = worst(flopOf(d, o.node, "fast"));
    return {
      rows: [["Clock to output", ps(w.c2q)], ["Setup", ps(w.setup)], ["Hold", ps(w.hold)], ["Hold margin before skew, fast", ps(fast.c2q - fast.hold)], ["Left for logic, slow corner", `${b.left.toFixed(0)} ps`], ...(p ? [["Arrays' clock", `${p.arrays.toFixed(1)} W`], ["Vector lanes' clock", `${p.vector.toFixed(2)} W`]] as Array<[string, string]> : [])],
      warning: fast.c2q - fast.hold < d.skew_ps ? `Two flip-flops with nothing between them would fail hold at the ${d.skew_ps} ps of skew allowed across the die. Such paths need delay buffers, or a local clock with less skew.` : undefined,
      equations: ["T ≥ t_cq + t_logic + t_setup + skew + jitter", "t_cq + t_logic(min) ≥ t_hold + skew", "P = P_idle · [g (b + (1 − b) r) + 1 − g]", `g = 0.9954,  r = ${(d.gate_fj["45"][1] / d.gate_fj["45"][0]).toFixed(3)}`],
      notes: [
        "Setup and hold are where the output becomes 10% slower than with early data, the worse of rising and falling data.",
        Number(o.node) === 7 ? `These are bare transistors. With the cell's own wiring the 7 nm flip-flop takes ${d.extracted_7.c2q_ps} ps at typical, about twice as long.` : "These are bare transistors, without the cell's own wiring.",
        `The engine's own balanced-tree estimate for the same blocks is ${q.model.buffers.toLocaleString("en-US")} buffers, ${(q.model.wire_mm / 1000).toFixed(1)} m of wire, ${q.model.insertion_ns.toFixed(1)} ns to arrive, ${(q.model.skew_ns * 1000).toFixed(0)} ps of skew and ${q.model.power_w.toFixed(2)} W at the typical clock. The built tree takes ${q.power_w.toFixed(2)} W. Neither is charged to the run: its clock energy is inside the arrays and vector banks.`,
        "Fill, drain and waiting inside a kernel count as busy in the gating model, so its saving is a lower bound for gates that follow each cell's valid bit.",
      ],
      sources: d.sources,
    };
  },
};
