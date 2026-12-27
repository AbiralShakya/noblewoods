import type { Control, Ctx, Facts, StackView } from "../types";
import { asap5 } from "../sheets/kit";
import { createElement } from "react";
import { lineDelay } from "../scenes/wireSolve";
import { SWING, WireSheet, busOf, energy, run, setup, type Route } from "../sheets/wire";

interface Case { id: string; corner: string; r: number; c: number; mm: number; n: number; k: number; ngspice: { delay_ps: number; fj_per_bit: number } }
const PROCESS = (ctx: Ctx): Array<[string | number, string]> => [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, asap5(ctx) ? "5 nm, ASAP5, an estimate" : "5 nm, scaling rules"], [3, "3 nm, scaling rules"]];
const n0 = (x: number) => Math.round(x).toLocaleString("en-US"), show = (s: number) => (Number.isFinite(s) ? `${n0(s)} ps` : "never arrives");
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "wire", order: 10, title: "Transistor and wire", chip: true,
  about: "The metal stack in cross-section, and one lane of the bus between the HBM controllers and the SRAM: its circuit, its solved voltages and the clock it has to meet.",
  options: { layer: "", repeaters: "chip", k: 8, spacing: 1, swing: "full", when: "slow" },
  sheet: (ctx, o) => createElement(WireSheet, { ctx, o, w: setup(ctx, o) }),
  controls: (ctx, o, set) => {
    const w = setup(ctx, o), mhz = (r: number) => n0((1e6 / w.period / w.ratio) * r), out: Control[] = [
      pick("Conditions", [["slow", "Slow, hot, neighbours opposed"], ["typical", "Typical, quiet neighbours"]], o.when, (when) => set({ when })),
      { type: "slider", label: "Bus length", min: 2, max: 15, step: 0.25, value: w.full, unit: "mm", set: (v) => ctx.edit([["floorplan.controller_length_mm", v]]) },
      pick("Bus clock", [[1, `${mhz(1)} MHz, as the arrays`], [2, `${mhz(2)} MHz, twice`], [3, `${mhz(3)} MHz, two stages`]], w.ratio, (v) => ctx.edit([["floorplan.bus_clock_ratio", Number(v)]])),
      pick("Wire", w.node.routes.map((r: Route) => [r.id, r.label] as [string, string]), w.route.id, (layer) => set({ layer })),
      pick("Signal", [["full", "Full swing"], ["low", "300 mV, no repeaters"]], o.swing, (swing) => set({ swing })),
    ];
    if (!w.low) out.push(pick("Repeaters", [["chip", "As designed for this bus"], ["own", "Set here"], ["none", "None"]], o.repeaters, (repeaters) => set({ repeaters, ...(o.repeaters === "chip" ? { k: w.k } : {}) })));
    if (!w.low && o.repeaters === "own") out.push({ type: "slider", label: "Repeater spacing", min: 0.1, max: 4, step: 0.1, value: o.spacing, unit: "mm", set: (spacing) => set({ spacing }) });
    if (w.low || o.repeaters !== "chip") out.push({ type: "slider", label: w.low || o.repeaters === "none" ? "Driver size" : "Repeater size", min: 1, max: 64, step: 1, value: w.k, format: (v) => `${v}×`, set: (k) => set({ k, repeaters: o.repeaters === "chip" ? "own" : o.repeaters }) });
    out.push(pick("Process", PROCESS(ctx), ctx.get<string | number>("process.node", "nangate45"), (v) => { ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]]); set({ layer: "" }); }));
    return out;
  },
  facts: (ctx, o) => {
    const w = setup(ctx, o), t = run(w.tt, w.typical), s = run(w.ss, w.slow), bare = w.n > 1 ? run(w.tt, { ...w.typical, n: 1 }) : t, v = w.tt.vdd, e = energy(ctx, w), b = busOf(ctx, w), late = !(s.delay <= w.budget), near: Case | undefined = ctx.data.cases.filter((c: Case) => c.corner === w.node.tt)[0];
    const rows: Facts["rows"] = [
      ["Delay, typical", show(t.delay)], ["Delay, slow corner", `${show(s.delay)} of ${n0(w.budget)} allowed`], ...(w.n > 1 ? [["Same driver, no repeaters", show(bare.delay)] as [string, string]] : []), ["0.38 r c L², wire alone", `${n0(lineDelay(w.route.r, w.quiet, w.mm))} ps`],
      ["Energy per bit, solved here", `${e.all.toFixed(0)} fJ`], ...(b ? [["Energy the engine charges", `${b.fj.toFixed(0)} fJ`] as [string, string]] : []),
    ];
    return {
      rows, warning: late ? `At the slow corner this wire misses its clock by ${Number.isFinite(s.delay) ? `${n0(s.delay - w.budget)} ps` : "more than the time simulated"} when every neighbour switches the other way.` : undefined,
      bars: { unit: "fJ/bit", parts: [["Charging the wire", e.wire], [w.low ? "Driver, beyond the wire" : "Repeaters and receiver", e.drivers], [w.low ? "Clocked comparator" : "Flip-flops at the ends", e.ends]] },
      equations: [w.low ? `E = c L V Vs / 4,  Vs = ${SWING} V` : "E = (c L + repeaters) V² / 4   per random bit", `time allowed = ${n0(w.period)} − ${w.node.overhead_ps} ps`],
      notes: [
        `${w.node.status} The voltage is solved here: each wire segment is a ladder of resistors and capacitors, and each inverter's current is read from a table ngspice made from the transistor models.`,
        near ? `Checked against transistor-level ngspice: ${near.id.replace(" um", " µm").replace(" x", " of size ")} gives ${n0(run(w.tt, near).delay)} ps here and ${n0(near.ngspice.delay_ps)} ps there. Of eight cases, seven agree within 0.5% in delay and 2.1% in energy. The fastest, densely repeated wire reads 2.5% fast and 5.3% low.` : "",
        `Slow corner: slow transistors, supply down 10%, 125 °C, copper hotter, and both neighbours switching the other way, which counts their capacitance twice. Taken off the clock: ${w.node.overhead}.`,
        w.period > w.design + 1 ? `The repeaters were sized to close ${n0(w.design)} ps at the slow corner. The chip file then slows the array clock 1.92 times for the same corner and the bus follows it, so the slow corner is counted twice for the bus.` : "",
        w.low ? `The low rail is assumed to come from the main supply through a linear regulator, so each charge costs the full ${v} V. The comparator must see half of 300 mV. Shields and offset are in the next step.` : "",
        b && w.key === "45" && o.repeaters === "chip" && !w.low && w.route.id === "M8" ? `The engine charges ${Math.abs(100 * (b.fj / e.all - 1)).toFixed(0)}% ${b.fj > e.all ? "more" : "less"} than the energy solved here: it sizes its own driver chain with a hand model and scales it by the clock option.` : "",
        "Lanes on metal 10 are priced as metal 8. Wire, signal, conditions and repeater settings are for study. Process, length and bus clock are in the chip file.",
        w.key !== "45" ? `At this node the engine scales the 45 nm bus energy by ${w.borrowed ? "the ratio of our simulated 7 nm and 45 nm buses, times the node table's step to 5 nm" : w.key === "7" ? "the ratio of our simulated 7 nm and 45 nm buses" : "wire capacitance and supply voltage"}. The repeaters are our 7 nm bus design (data/techpacks/asap7.yaml), not resized.` : "",
        w.key === "5" || w.key === "3" ? "The roadmap gives one capacitance. Its split between ground and neighbours, the layer thickness and the number of layers are assumptions." : "",
      ].filter(Boolean),
      sources: [`Stack: ${w.node.stack_source}`, `This wire: ${w.route.source}`, "Repeaters and clock options: data/derivations/bus_clock_options.json, vlsr/bus_clock.py", "Current tables and ngspice cases: vlsr/stack/steps/_wire_spice.py", ...ctx.data.published.map((p: any) => p.source), "J. Wilson et al. (NVIDIA), A 6.5-to-23.3fJ/b/mm Balanced Charge-Recycling Bus in 16nm FinFET CMOS, ISSCC 2016"],
    };
  },
};
