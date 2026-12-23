import type { Ctx, Opt, Scene, StackView } from "../types";
import { build, cellCount, cellKey, flopOf } from "../scenes/clock";
import { chart, traces } from "../scenes/vlsi";

const ps = (x: number | null | undefined) => (x == null ? "none" : `${x.toFixed(1)} ps`);
const worst = (f: any) => ({ c2q: Math.max(f.rise.c2q_ps, f.fall.c2q_ps), setup: Math.max(f.rise.setup_ps, f.fall.setup_ps), hold: Math.max(f.rise.hold_ps, f.fall.hold_ps) });
const GATE: Array<[string, string]> = [["off", "Never stopped"], ["arrays", "Idle matrix arrays"], ["vector", "Idle vector banks"], ["arrays+vector", "Both"]];

/** Where a step's energy goes, by the run's own split. */
function split(ctx: Ctx): Array<[string, number]> | null {
  const r = ctx.run, w: any = r?.background.by_component_w; if (!r || !w) return null;
  const perTok = (x: number) => (x * r.summary.j_per_token) / r.summary.power_w * 1000, a = w["clock:mxu"] ?? 0, b = w["clock:vpu"] ?? 0, s = Object.entries(w).filter(([k]) => !k.startsWith("clock:")).reduce((q, [, v]) => q + Number(v), 0);
  return [["Idle clocks, matrix arrays", perTok(a)], ["Idle clocks, vector banks", perTok(b)], ["Leakage and standby", perTok(s)], ["Computing and moving data", perTok(r.summary.power_w - a - b - s)]];
}

export const view: StackView = {
  id: "clock", order: 14, title: "Clocks, latches and timing", chip: true, about: "The cells that hold a bit between cycles, and the tree that tells them when.",
  options: { view: "flop", node: 45, corner: "typical", edge: 4, at: 0.05, play: true, posts: true, graph: "wave" },
  build: (ctx, o) => build(ctx.data, { ...o, dark: ctx.dark }) as unknown as Scene,
  controls: (ctx, o, set) => {
    const f: any = flopOf(ctx.data, o), tree = o.view === "tree", list = f.edges as any[];
    return [
      { type: "select", label: "Show", options: [["flop", "Flip-flop"], ["latch", "Latch"], ["gate", "Clock gate"], ["tree", "Clock tree on the die"]], value: o.view, set: (view) => set({ view, at: view === "tree" ? 0.4 : 0.05 }) },
      ...(tree ? [] : [{ type: "select" as const, label: "Cell library", options: (o.view === "latch" ? [[45, "45 nm, NanGate45"]] : [[45, "45 nm, NanGate45"], [7, "7 nm, ASAP7"]]) as Array<[number, string]>, value: o.view === "latch" ? 45 : o.node, set: (v: string) => set({ node: Number(v) }) }]),
      ...(o.view === "flop" ? [
        { type: "select" as const, label: "Corner", options: ["slow", "typical", "fast"].map((c) => { const q: any = ctx.data.flops.find((x: any) => x.node === o.node && x.corner === c); return [c, `${c[0].toUpperCase()}${c.slice(1)}, ${q.supply} V, ${q.temp} °C`] as [string, string]; }), value: o.corner, set: (corner: string) => set({ corner }) },
        { type: "slider" as const, label: "Data arrives (ps)", min: 0, max: list.length - 1, step: 1, value: Math.min(o.edge, list.length - 1), format: (i: number) => { const x = list[i].lead_ps; return x >= 0 ? `${x.toFixed(1)} early` : `${(-x).toFixed(0)} late`; }, set: (edge: number) => set({ edge }) },
        { type: "select" as const, label: "Plot", options: [["wave", "Voltages"], ["curve", "Delay against arrival"]] as Array<[string, string]>, value: o.graph, set: (graph: string) => set({ graph }) }] : []),
      { type: "select", label: "Clock gating", options: GATE, value: ctx.get<string>("power.clock_gating", "off"), set: (v) => ctx.edit([["power.clock_gating", v], ...(v === "off" || v === "vector" ? ([["power.power_gating", undefined], ["power.dvfs", undefined]] as Array<[string, unknown]>) : [])]) },
      { type: "select", label: "Bus clock", options: [[1, "Same as the arrays"], [2, "Twice the arrays"], [3, "Three times, one flop on the way"]], value: ctx.get("floorplan.bus_clock_ratio", 1), set: (n) => ctx.edit([["floorplan.bus_clock_ratio", Number(n)]]) },
      { type: "select", label: "Chip process", options: [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, "5 nm, scaling rules"], [3, "3 nm, scaling rules"]], value: ctx.get<string | number>("process.node", "nangate45"), set: (v) => ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]]) },
    ];
  },
  tools: (_, o, set) => [{ type: "slider", label: "Time", min: 0, max: 1, step: 0.005, value: o.at, format: () => "", set: (at) => set({ at, play: false }) }, { type: "check", label: "Play", value: o.play, set: (play) => set({ play }) }, ...(o.view === "tree" ? [{ type: "check" as const, label: "Arrival posts", value: o.posts, set: (posts: boolean) => set({ posts }) }] : [])],
  facts: (ctx, o: Opt) => {
    const d = ctx.data, P = d.period_ns * 1000, energy = split(ctx), clk = energy ? (100 * (energy[0][1] + energy[1][1])) / energy.reduce((s, x) => s + x[1], 0) : null, clkRow: Array<[string, string]> = clk == null ? [] : [["Idle clocks in this run", `${clk.toFixed(1)}% of a token`]], art = d.art.map((x: any) => [x.label, x.value] as [string, string]);
    if (o.view === "tree") {
      const T = d.tree;
      return {
        rows: [["Buffers", T.buffers.toLocaleString()], ["Buffers from pin to block", String(T.depth)], ["Buffers that drive nothing", T.dead_ends.toLocaleString()], ["Blocks clocked", T.sinks.toLocaleString()], ["Clock wire", `${(T.wire_mm / 1000).toFixed(1)} m`], ["Tree power, typical", `${T.power_w.toFixed(2)} W`], ["Arrival, first to last, ours", `${T.ours_ns[0].toFixed(1)} to ${T.ours_ns[1].toFixed(1)} ns`], ["The same, OpenSTA", `${T.sta_ns[0].toFixed(1)} to ${T.sta_ns[1].toFixed(1)} ns`], ["Edges in the tree at once", (T.ours_ns[1] / d.period_ns).toFixed(0)], ["Skew a balanced tree is allowed", `${d.skew_ps} ps`], ...clkRow, ...art],
        bars: energy ? { unit: "mJ", parts: energy } : undefined,
        warning: `This tree does not work: blocks see the same edge up to ${(T.ours_ns[1] - T.ours_ns[0]).toFixed(0)} ns apart, ${((T.ours_ns[1] - T.ours_ns[0]) / d.period_ns).toFixed(0)} whole cycles. It is what the open tools built by default on a ${(T.die_um[0] / 1000).toFixed(0)} mm die.`,
        equations: ["t_wire = ln 2 · r L (c L / 2 + C_in)", "t_stage = t_buffer(slew, load) + t_wire"],
        notes: [`Every buffer has the same depth, ${T.depth}, but the wires between them do not have the same length. A real die this large uses a mesh or a hand-balanced tree on thick top metal, or gives each block its own clock.`, `The engine's own balanced-tree estimate for the same blocks is ${T.model.buffers.toLocaleString()} buffers, ${(T.model.wire_mm / 1000).toFixed(1)} m of wire, ${T.model.insertion_ns.toFixed(1)} ns to arrive, ${(T.model.skew_ns * 1000).toFixed(0)} ps of skew and ${T.model.power_w.toFixed(2)} W. The run does not charge a chip-level tree: its clock energy is inside the arrays and vector banks.`, "Orange is clock high and blue is low. Block outlines and buffer places are from the layout; the height of a post is its arrival time."],
        sources: d.sources,
      };
    }
    const f: any = flopOf(d, o), w = worst(f), e = f.edges[Math.min(o.edge, f.edges.length - 1)], slow = worst(d.flops.find((x: any) => x.node === o.node && x.corner === "slow")), left = P - slow.c2q - slow.setup - d.skew_ps - d.jitter_ps, g = d.gate_fj[o.node];
    const count = cellCount(cellKey(o as any));
    if (o.view === "flop") {
      const by = (c: string) => worst(d.flops.find((x: any) => x.node === o.node && x.corner === c));
      return {
        rows: [["Transistors", String(count)], ["This case, clock to output", e.c2q_ps == null ? "old bit kept" : ps(e.c2q_ps)], ["Early data, clock to output", ps(w.c2q)], ["Setup time", ps(w.setup)], ["Hold time", ps(w.hold)], ["Clock to output, slow / fast", `${by("slow").c2q.toFixed(0)} / ${by("fast").c2q.toFixed(0)} ps`], ["Hold margin before skew, fast", `${(by("fast").c2q - by("fast").hold).toFixed(0)} ps`], ...clkRow, ...art],
        bars: { unit: "ps", parts: [["Clock to output, slow", slow.c2q], ["Left for logic", left], ["Setup, slow", slow.setup], ["Skew allowed", d.skew_ps], ["Jitter allowed", d.jitter_ps]] },
        equations: ["T ≥ t_cq + t_logic + t_setup + skew + jitter", "t_cq + t_logic(min) ≥ t_hold + skew"],
        warning: by("fast").c2q - by("fast").hold < d.skew_ps ? `Two flops with nothing between them would fail hold at the ${d.skew_ps} ps of skew allowed across the die. Such paths need delay buffers, or a local clock with less skew.` : undefined,
        notes: ["Setup and hold are where the output becomes 10% slower than with early data, worst of rising and falling data. Past that the master node has no time to pass its trip point, and close to the limit the flop hesitates.", `The bar is one ${P.toFixed(0)} ps clock cycle. The period is set by logic, not by the flop. Skew is 5% of the period, for a balanced tree; jitter is assumed.`, o.node === 7 ? `These are bare transistors. With the cell's own wiring the 7 nm flop takes ${d.extracted_7.c2q_ps} ps at typical, about twice as long.` : "These are bare transistors, without the cell's own wiring, so a laid-out flop is slower.", "Orange is the supply, blue is ground. Grey joins two stacked devices and was not kept."],
        sources: d.sources,
      };
    }
    if (o.view === "latch") return { rows: [["Transistors", String(count)], ["Open while the clock is", "high"], ...clkRow, ...art], notes: ["While the clock is high the output follows every change of the data. When it falls the input switch shuts and the keeper holds the last value. A flip-flop is two of these, open on opposite phases.", "Latches let a slow stage borrow time from the next one, but anything that arrives early also races through."], bars: energy ? { unit: "mJ", parts: energy } : undefined, sources: d.sources };
    return {
      rows: [["Transistors", String(count)], ["98 flops, clock running", `${g[0].toFixed(0)} fJ/cycle`], ["98 flops, clock stopped", `${g[1].toFixed(g[1] < 10 ? 2 : 0)} fJ/cycle`], ["Saved when stopped", `${(100 * (1 - g[1] / g[0])).toFixed(0)}%`], ["Clock gates in the arrays", "49,152"], ["Clock gates in the vector banks", "32"], ...clkRow, ...art], bars: energy ? { unit: "mJ", parts: energy } : undefined,
      equations: ["E = E_run · busy + E_stopped · (1 − busy)"],
      notes: ["The enable is latched while the clock is low, so a change in the middle of a high phase cannot cut a pulse short. In the trace the enable moves twice while the clock is high, and the gated clock ignores both.", "Clock gating stops the switching of idle flops. It does not stop their leakage: that takes a power gate. Change the setting to rerun the chip."], sources: d.sources,
    };
  },
  plot: {
    title: (_, o) => (o.view === "tree" ? "When each block sees the edge" : o.view === "flop" && o.graph === "curve" ? "Clock to output (ps) against data arrival" : "Voltages (V)"), height: 140,
    note: (_, o) => (o.view === "tree" ? "Blocks by arrival time. Dashed: one clock cycle, and the time shown." : o.view === "flop" ? (o.graph === "curve" ? "ps before the edge is to the left. Blue: the new bit is stored. Orange: the old bit is kept." : "ps from the clock edge") : "Several clock cycles, 800 ps each here."),
    draw: (c, w, h, ctx, o, scene, css) => {
      const d = ctx.data;
      if (o.view === "tree") {
        if (!scene?.sinks) return; const max = Math.ceil(d.tree.ours_ns[1] / 10) * 10, n = 45, bins = Array(n).fill(0); for (const s of scene.sinks) bins[Math.min(n - 1, Math.floor((s[2] / max) * n))]++; const top = Math.max(...bins), xs: number[] = [], ys: number[] = []; bins.forEach((b, i) => { xs.push((i * max) / n, ((i + 1) * max) / n); ys.push(b, b); });
        scene.paint = () => chart(c, w, h, css, [["blocks", xs, ys, "--s1"]], { x0: 0, x1: max, y0: 0, y1: top, xl: "ns", yl: "", xt: [0, 20, 40, 60, 80].map((v) => [v, String(v)]), yt: [[0, "0"], [top, String(top)]], marks: [[d.period_ns, ""], [scene.now(), ""]] }); scene.paint(); return;
      }
      if (o.view === "flop" && o.graph === "curve") {
        const f: any = flopOf(d, o), a = f.edges.filter((e: any) => e.c2q_ps != null), b = f.held.filter((e: any) => e[1] != null), e = f.edges[Math.min(o.edge, f.edges.length - 1)], y = [...a.map((q: any) => q.c2q_ps), ...b.map((q: any) => q[1])], y0 = Math.floor(Math.min(...y) / 10) * 10, y1 = Math.ceil(Math.max(...y) / 10) * 10; if (scene) scene.paint = undefined;
        chart(c, w, h, css, [["new bit", a.map((q: any) => -q.lead_ps), a.map((q: any) => q.c2q_ps), "--s1"], ["old bit", b.map((q: any) => q[0]), b.map((q: any) => q[1]), "--s2"]], { x0: -100, x1: 60, y0, y1, xl: "data edge, ps from the clock edge", yl: "", xt: [-100, -80, -60, -40, -20, 0, 20, 40, 60].map((v) => [v, String(v)]), yt: [y0, (y0 + y1) / 2, y1].map((v) => [v, v.toFixed(0)]), marks: [[-f.rise.setup_ps, "setup"], [-e.lead_ps, ""]], dots: e.c2q_ps != null ? [[-e.lead_ps, e.c2q_ps, "--s1"]] : [] }); return;
      }
      if (!scene?.waves) return; const { w: v, t, v: V } = scene.waves, S = o.view === "flop" ? [["data", t, v.d, "--s4"], ["clock", t, v.ck, "--ink-3"], ["master", t, v.m, "--s3"], ["output", t, o.node === 7 ? v.q.map((x: number) => V - x) : v.q, "--s1"]] : o.view === "latch" ? [["data", t, v.d, "--s4"], ["clock", t, v.ck, "--ink-3"], ["held, inverted", t, v.m, "--s3"], ["output", t, v.q, "--s1"]] : [["enable", t, v.d, "--s4"], ["clock", t, v.ck, "--ink-3"], ["held enable", t, v.m, "--s3"], ["gated clock", t, v.q, "--s1"]];
      scene.paint = () => traces(c, w, h, css, S, t[0], t[t.length - 1], V * 1.05, scene.now(), "ps", o.view === "flop" ? [[0, ""]] : []); scene.paint();
    },
  },
};
