import type { Control, Ctx, Facts, Opt, Scene, StackView } from "../types";
import { buildWire } from "../scenes/wire";
import { lineDelay, solve, type Inverter, type Solved, type Wire } from "../scenes/wireSolve";

interface Route { id: string; label: string; layer: string; width: number; space: number; r: number; cg: number; cc: number; source: string }
interface Case { id: string; corner: string; r: number; c: number; mm: number; n: number; k: number; ngspice: { delay_ps: number; fj_per_bit: number } }
const PROCESS: Array<[string | number, string]> = [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, "5 nm, scaling rules"], [3, "3 nm, scaling rules"]];
const SWING = 0.3, n0 = (x: number) => Math.round(x).toLocaleString();
const nodeOf = (ctx: Ctx) => { const v = String(ctx.get<string | number>("process.node", "nangate45")); return ["7", "5", "3"].includes(v) ? v : "45"; };

/** The wire on screen: from the chip file where the engine has a setting, from this step's controls elsewhere. */
function setup(ctx: Ctx, o: Opt) {
  const key = nodeOf(ctx), node = ctx.data.nodes[key], route: Route = node.routes.find((r: Route) => r.id === o.layer) ?? node.routes[0];
  const ratio = Number(ctx.get("floorplan.bus_clock_ratio", 1)) || 1, bus = ctx.data.ratios[String(ratio)] ?? ctx.data.ratios["1"], full = Number(ctx.get("floorplan.controller_length_mm", 7.25)) || 7.25;
  const stages: number = bus.stages, mm = full / stages, chip = node.default ?? { k: bus.k, spacing: bus.spacing }, low = o.swing === "low";
  const k: number = o.repeaters === "own" || o.repeaters === "none" ? o.k : chip.k, spacing: number = o.repeaters === "own" ? o.spacing : chip.spacing, n = low || o.repeaters === "none" ? 1 : Math.max(1, Math.round(mm / spacing));
  const quiet = route.cg + 2 * route.cc, against = route.cg + 4 * route.cc, swing = low ? SWING : undefined, period: number = ctx.data.period_ps / ratio;
  const tt: Inverter = ctx.data.inverter[node.tt], ss: Inverter = ctx.data.inverter[node.ss], typical: Wire = { r: route.r, c: quiet, mm, n, k, swing }, slow: Wire = { ...typical, r: route.r * node.rhot, c: against };
  return { key, node, route, ratio, bus, full, stages, mm, k, n, quiet, against, low, period, budget: period - node.overhead_ps, tt, ss, typical, slow };
}
const kept = new Map<string, Solved>();
function run(q: Inverter, w: Wire): Solved {
  const id = JSON.stringify([q.vdd, q.c_gate_ff, w]), old = kept.get(id); if (old) return old;
  const s = solve(q, w); if (kept.size > 90) kept.delete(kept.keys().next().value!); kept.set(id, s); return s;
}
const show = (s: number) => (Number.isFinite(s) ? `${n0(s)} ps` : "never arrives");

const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "wire", order: 10, title: "Transistor and wire", chip: true,
  about: "The metal over the transistors, cut open, and one wire of the chip's memory bus. Its colour is the solved voltage: blue is 0, orange is the full level.",
  options: { layer: "", repeaters: "chip", k: 8, spacing: 1, swing: "full", when: "typical", focus: "all", plot: "time" },
  build: (ctx, o) => {
    const w = setup(ctx, o), slow = o.when === "slow", sol = slow ? run(w.ss, w.slow) : run(w.tt, w.typical);
    return { ...buildWire(w.node, w.route, sol, { mm: w.mm, k: w.k, swing: w.low, focus: o.focus, seconds: 9 }), sol } as unknown as Scene;
  },
  controls: (ctx, o, set) => {
    const w = setup(ctx, o), out: Control[] = [
      pick("Process", PROCESS, ctx.get<string | number>("process.node", "nangate45"), (v) => { ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]]); set({ layer: "" }); }),
      { type: "slider", label: "Bus length", min: 2, max: 15, step: 0.25, value: w.full, unit: "mm", set: (v) => ctx.edit([["floorplan.controller_length_mm", v]]) },
      pick("Bus clock", [[1, "319 MHz, as the arrays"], [2, "637 MHz, twice"], [3, "About 1 GHz, two stages"]], w.ratio, (v) => ctx.edit([["floorplan.bus_clock_ratio", Number(v)]])),
      pick("Wire", w.node.routes.map((r: Route) => [r.id, r.label] as [string, string]), w.route.id, (layer) => set({ layer })),
      pick("Signal", [["full", "Full swing"], ["low", "300 mV, no repeaters"]], o.swing, (swing) => set({ swing })),
      pick("Conditions", [["typical", "Typical, quiet neighbours"], ["slow", "Slow, hot, neighbours opposed"]], o.when, (when) => set({ when })),
    ];
    if (!w.low) out.push(pick("Repeaters", [["chip", "As designed for this bus"], ["own", "Set here"], ["none", "None"]], o.repeaters, (repeaters) => set({ repeaters, ...(o.repeaters === "chip" ? { k: w.k } : {}) })));
    if (!w.low && o.repeaters === "own") out.push({ type: "slider", label: "Repeater spacing", min: 0.1, max: 4, step: 0.1, value: o.spacing, unit: "mm", set: (spacing) => set({ spacing }) });
    if (w.low || o.repeaters !== "chip") out.push({ type: "slider", label: w.low || o.repeaters === "none" ? "Driver size" : "Repeater size", min: 1, max: 64, step: 1, value: w.k, format: (v) => `${v}×`, set: (k) => set({ k, repeaters: o.repeaters === "chip" ? "own" : o.repeaters }) });
    out.push(pick("Plot", [["time", "Voltage against time"], ["length", "Delay against length"]], o.plot, (plot) => set({ plot })));
    return out;
  },
  tools: (_, o, set, look, scene) => [
    pick("Zoom to", [["all", "All"], ["gates", "Transistors"], ["stack", "Metal"], ["wire", "Wire"]], o.focus, (focus) => { set({ focus }); if (scene) look(scene.focus[focus]); }),
  ],
  facts: (ctx, o) => {
    const w = setup(ctx, o), t = run(w.tt, w.typical), s = run(w.ss, w.slow), bare = w.n > 1 ? run(w.tt, { ...w.typical, n: 1 }) : t, v = w.tt.vdd, fresh = String((ctx.run?.process as { node_nm?: number } | null)?.node_nm ?? 45) === w.key, b = !fresh ? undefined : ctx.run?.boundaries.find((x) => x.name === "logic_controller_to_bank");
    const wire = (w.quiet * w.mm * v * (w.low ? SWING : v)) / 4 * w.stages, drivers = Math.max(0, t.fjPerBit * w.stages - wire), ends: number = w.low ? ctx.data.comparator_fj[w.key] * w.stages : w.key === "45" ? 7.2 * (w.stages + 1) : 1.42 * (w.stages + 1), all = wire + drivers + ends;
    const late = !(s.delay <= w.budget), bytes = b?.bandwidth_bytes_per_s ?? null, rate = 1e3 / w.period, lanes = bytes ? Math.round((bytes * 8) / (rate * 1e9)) : null, pitch = w.route.width + w.route.space, near: Case | undefined = ctx.data.cases.filter((c: Case) => c.corner === w.node.tt)[0];
    const area = !fresh ? null : ctx.run?.geometry.dies.find((d) => d.role === "logic")?.area_mm2 ?? null, arrays = Number(ctx.get("compute.arrays.count", 8)) || 8, fit = area ? arrays * Math.floor((Math.sqrt(area / arrays) * 1000 * 0.5) / pitch) : null;
    const rows: Facts["rows"] = [
      ["Resistance", `${n0(w.route.r)} Ω/mm`], ["Capacitance, neighbours quiet", `${w.quiet.toFixed(0)} fF/mm`],
      [w.stages > 1 ? "Delay, one of two stages" : `Delay over ${w.mm} mm`, `${show(t.delay)}, ${n0(t.delay / w.mm)} per mm`],
      ...(w.n > 1 ? [["Same driver, no repeaters", show(bare.delay)] as [string, string]] : []), ["0.38 r c L², wire alone", `${n0(lineDelay(w.route.r, w.quiet, w.mm))} ps`],
      ["Slow corner, of the time allowed", `${Number.isFinite(s.delay) ? n0(s.delay) : "never"} of ${n0(w.budget)} ps`],
      ["Energy per bit", `${all.toFixed(0)} fJ, ${(all / w.full).toFixed(0)} per mm`],
      ...(b?.energy_per_bit_j ? [["Energy the engine charges", `${(b.energy_per_bit_j * 1e15).toFixed(0)} fJ/bit`] as [string, string]] : []),
      ...(bytes && lanes ? [["The chip's bus", `${(bytes / 1e12).toFixed(2)} TB/s`] as [string, string], ["Wires that takes", `${lanes.toLocaleString()} at ${rate.toFixed(2)} Gb/s`] as [string, string]] : []),
      ...(fit && lanes ? [["Tracks free at this pitch", fit.toLocaleString()] as [string, string]] : []),
    ];
    const warn: string[] = []; if (late) warn.push(`At the slow corner this wire misses its clock by ${Number.isFinite(s.delay) ? `${n0(s.delay - w.budget)} ps` : "more than the time simulated"} when every neighbour switches the other way.`);
    if (fit && lanes && fit < lanes) warn.push(`This wire's pitch leaves room for ${fit.toLocaleString()} tracks in half of one layer, fewer than the bus needs.`);
    return {
      rows, warning: warn.join(" ") || undefined, bars: { unit: "fJ/bit", parts: [["Charging the wire", wire], [w.low ? "Driver, beyond the wire" : "Repeaters and receiver", drivers], [w.low ? "Clocked comparator" : "Flip-flops at the ends", ends]] },
      equations: [w.low ? `E = c L V Vs / 4,  Vs = ${SWING} V` : "E = (c L + repeaters) V² / 4   per random bit", `time allowed = ${n0(w.period)} − ${w.node.overhead_ps} ps`, "tracks = arrays × ½ √(die / arrays) / pitch"],
      notes: [
        `${w.node.status} The voltage is solved here: each wire segment is a ladder of resistors and capacitors, and each inverter's current is read from a table ngspice made from the transistor models.`,
        near ? `Checked against transistor-level ngspice: ${near.id.replace(" um", " µm").replace(" x", " of size ")} gives ${n0(run(w.tt, near).delay)} ps here and ${n0(near.ngspice.delay_ps)} ps there. Of eight cases, seven agree within 0.5% in delay and 2.1% in energy. The fastest, densely repeated wire reads 2.5% fast and 5.3% low.` : "",
        `Slow corner: slow transistors, supply down 10%, 125 °C, copper hotter, and both neighbours switching the other way, which counts their capacitance twice. The time allowed is one bus clock less ${w.node.overhead}.`,
        w.key === "45" && w.ratio === 2 && o.repeaters === "chip" && !w.low ? `With only the two nearest wires opposed, ngspice gives ${n0(ctx.data.coupled["4 repeaters x4"])} ps, still late. Repeaters of size 6 close it at ${n0(ctx.data.coupled["4 repeaters x6"])} to ${n0(run(w.ss, { ...w.slow, k: 6 }).delay)} ps for about 4% more energy.` : "",
        w.low ? `The low rail is assumed to come from the main supply through a linear regulator, so each charge costs the full ${v} V. The comparator must see half of 300 mV; its shields and offset are not modelled here.` : "",
        b?.energy_per_bit_j && w.key === "45" && o.repeaters === "chip" && !w.low && w.route.id === "M8" ? `The engine charges ${Math.abs(100 * ((b.energy_per_bit_j * 1e15) / all - 1)).toFixed(0)}% ${b.energy_per_bit_j * 1e15 > all ? "more" : "less"} than this: it sizes its own driver chain with a hand model and scales it by the clock option.` : "",
        "The wire, signal, conditions and repeater settings are for study: the engine picks its own repeaters. Process, length and bus clock are in the chip file.",
        w.key !== "45" && o.repeaters === "chip" && !w.low ? "The repeaters here are our 7 nm bus design for the 319 MHz clock (data/techpacks/asap7.yaml), not resized for the others." : "",
        w.key !== "45" ? `At this node the engine scales the 45 nm bus energy by ${w.key === "7" ? "the ratio of our simulated 7 nm and 45 nm buses" : "wire capacitance and supply voltage"} and keeps the 45 nm wire count.` : "",
        w.key === "5" || w.key === "3" ? "The roadmap gives one capacitance. Its split between ground and neighbours, the layer thickness and the number of layers are assumptions." : "",
        "Widths, thicknesses, gate pitch and layer heights are to scale. Wire length and repeaters are not. Every track is drawn full; insulators and power wires are left out.",
        `State of the art. ${ctx.data.published.filter((p: any) => p.node === "all" || p.node === w.key || (p.node === "7" && w.key !== "45")).map((p: any) => `${p.maker}: ${p.what}.`).join(" ")} Ours: ${(all / w.full).toFixed(0)} fJ per bit per mm and ${n0(t.delay / w.mm)} ps per mm at ${v} V. Leading chips now feed power from below; this stack does not.`,
      ].filter(Boolean),
      sources: [`Stack: ${w.node.stack_source}`, `This wire: ${w.route.source}`, "Repeaters and clock options: data/derivations/bus_clock_options.json", "Current tables and ngspice cases: vlsr/stack/steps/_wire_spice.py", ...ctx.data.published.map((p: any) => p.source)],
    };
  },
  plot: {
    height: 176,
    title: (_, o) => (o.plot === "length" ? "Delay against length" : o.when === "slow" ? "Voltage, slow corner" : "Voltage, typical"),
    note: (ctx, o) => { const w = setup(ctx, o); return o.plot === "length" ? `${w.n > 1 ? "Same repeater size and spacing" : "Same driver"} at every length, ${o.when === "slow" ? "slow corner" : "typical"}.` : `One rise and one fall of the input. ${w.n % 2 ? "An odd number of inverters turns the signal over." : "The dashed line is half the level, where delay is read."}`; },
    draw(c, W, H, ctx, o, scene, css) {
      const w = setup(ctx, o), slow = o.when === "slow", q = slow ? w.ss : w.tt, base = slow ? w.slow : w.typical, L = 38, R = W - 8, T = 18, B = H - 26, ink = css("--ink-3"), rule = css("--rule"), s1 = css("--s1"), s2 = css("--s2"), s3 = css("--s3");
      c.clearRect(0, 0, W, H); c.lineWidth = 1; c.textBaseline = "middle"; const text = (t: string, x: number, y: number, col = ink, al: CanvasTextAlign = "left") => { c.fillStyle = col; c.textAlign = al; c.fillText(t, x, y); };
      const line = (pts: Array<[number, number]>, col: string, dash: number[] = [], wide = 1.6) => { c.strokeStyle = col; c.lineWidth = wide; c.setLineDash(dash); c.beginPath(); pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.stroke(); c.setLineDash([]); };
      const legend = (items: Array<[string, string, number[]]>) => { let x = L; for (const [t, col, dash] of items) { line([[x, 7], [x + 16, 7]], col, dash); text(t, x + 20, 7); x += 32 + c.measureText(t).width; } };
      if (o.plot === "length") {
        const top = 15, at = Array.from({ length: 16 }, (_, i) => 0.5 + (i * (top - 0.5)) / 15), seg = w.mm / w.n, rep = w.low ? null : at.map((mm) => run(q, { ...base, mm, n: Math.max(1, Math.round(mm / seg)) }).delay), bare = at.map((mm) => run(q, { ...base, mm, n: 1 }).delay), hand = at.map((mm) => lineDelay(base.r, base.c, mm));
        const now = run(q, base).delay, want = Math.max(2.2 * (Number.isFinite(now) ? now : 1000), slow ? 1.25 * w.budget : 0), mark = [100, 200, 500, 1000, 2000, 5000, 1e4, 2e4].find((q) => want / q <= 4) ?? 5e4, max = Math.ceil(want / mark) * mark, X = (mm: number) => L + ((R - L) * mm) / top, Y = (p: number) => B - ((B - T) * p) / max, unit = max > 4000 && mark >= 1000;
        c.save(); c.beginPath(); c.rect(L, T - 4, R - L, B - T + 4); c.clip(); line(at.map((m, i) => [X(m), Y(hand[i])]), ink, [2, 3], 1.2); line(at.map((m, i) => [X(m), Y(Math.min(bare[i], max * 3))]), s2); if (rep && w.n > 1) line(at.map((m, i) => [X(m), Y(Math.min(rep[i], max * 3))]), s1); if (slow) line([[L, Y(w.budget)], [R, Y(w.budget)]], s3, [5, 3], 1.2); c.restore();
        line([[L, T], [L, B], [R, B]], rule, [], 1); for (let m = 0; m <= 15; m += 5) text(`${m} mm`, X(m), B + 12, ink, m === 15 ? "right" : "center"); for (let p = 0; p <= max; p += mark) text(unit ? `${p / 1000}` : n0(p), L - 5, Y(p), ink, "right"); text(unit ? "ns" : "ps", L + 4, T + 2);
        if (Number.isFinite(now)) { c.fillStyle = css("--ink"); c.beginPath(); c.arc(X(w.mm), Y(now), 3.5, 0, 7); c.fill(); }
        legend([...(rep && w.n > 1 ? [["Repeated", s1, []] as [string, string, number[]]] : []), ["No repeaters", s2, []], ["0.38 r c L²", ink, [2, 3]], ...(slow ? [["Allowed", s3, [5, 3]] as [string, string, number[]]] : [])]);
        if (scene) scene.state.onframe = null; return;
      }
      const s: Solved = run(q, base), span = s.frames * s.dt, X = (p: number) => L + ((R - L) * p) / span, Y = (v: number) => B - ((B - T) * v) / (q.vdd * 1.04), get = (j: number) => Array.from({ length: s.frames }, (_, f) => [X((f + 1) * s.dt), Y(s.v[f * s.nodes + j])] as [number, number]);
      line([[L, T], [L, B], [R, B]], rule, [], 1); line([[L, Y(s.high / 2)], [R, Y(s.high / 2)]], ink, [2, 3], 1); line(Array.from({ length: s.frames }, (_, f) => [X((f + 1) * s.dt), Y(s.input[f])]), ink, [], 1.1); line(get(0), s1); line(get(s.nodes - 1), s2);
      text("0", L - 5, Y(0), ink, "right"); text(`${q.vdd} V`, L - 5, Y(q.vdd), ink, "right"); const ns = span / 1000, step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200].find((x) => ns / x <= 6) ?? 1000; for (let x = step; x <= ns; x += step) text(`${+x.toFixed(1)} ns`, Math.min(R - 12, X(x * 1000)), B + 12, ink, "center");
      if (slow && w.budget < span / 2) { line([[X(w.budget), T], [X(w.budget), B]], s3, [5, 3], 1.4); }
      legend([["Input", ink, []], ["Driver output", s1, []], ["Far end", s2, []], ...(slow && w.budget < span / 2 ? [["Time allowed", s3, [5, 3]] as [string, string, number[]]] : [])]);
      // the moving line follows the frame the drawing shows
      const cv = c.canvas, still = c.getImageData(0, 0, cv.width, cv.height), z = cv.width / W; if (scene) scene.state.onframe = (f: number) => { if (!cv.isConnected) return; c.putImageData(still, 0, 0); c.strokeStyle = css("--ink"); c.lineWidth = 1; c.beginPath(); c.moveTo(X((f + 1) * s.dt), T); c.lineTo(X((f + 1) * s.dt), B); c.stroke(); void z; };
    },
  },
};
