import type { Control, Ctx, Opt, StackView } from "../types";
import { asap5, kitOf } from "../sheets/kit";
import { createElement } from "react";
import { FORMATS, floats } from "../scenes/macBits";
import { BLOCK, MacSheet, NAMES, costs, setup, sumOf, type Fmt } from "../sheets/mac";

const PROCESS = (ctx: Ctx): Array<[string | number, string]> => [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, asap5(ctx) ? "5 nm, ASAP5, an estimate" : "5 nm, scaling rules"], [3, "3 nm, scaling rules"]];
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const num = (v: number) => (Number.isInteger(v) || Math.abs(v) >= 1e4 ? Math.round(v).toLocaleString("en-US") : `${+v.toPrecision(6)}`).replace("-", "−"), pj = (x: number) => (x >= 0.1 ? x.toFixed(2) : x.toPrecision(2)) + " pJ";

export const view: StackView = {
  id: "mac", order: 20, title: "Multiply-add cell", chip: true,
  about: "One cell of a matrix array, bit by bit, and what each number format costs in area, energy and delay in our routed 45 nm blocks.",
  options: { format: "int8", partial: "plain", width: { int8: 32, int4: 17, fp4: 14, fp8: 43 }, values: { int8: { a: -93, w: 57, s: 12345 }, int4: { a: -93, w: 5, s: 1234 }, fp4: { a: 12, w: 4, s: 7.5 }, fp8: { a: 160, w: 90, s: 12.5 }, bf16: { a: 1.7, w: -0.42, s: 3.25 } } },
  sheet: (ctx, o) => createElement(MacSheet, { ctx, o, q: setup(ctx, o) }),
  controls: (ctx, o, set) => {
    const { f, base, W, v } = setup(ctx, o), F = FORMATS[base], put = (patch: Opt) => set({ values: { ...o.values, [base]: { ...v, ...patch } } }), float = base === "fp4" || base === "fp8", ints = base === "int8" || base === "int4", most = base === "int8" ? 1_000_000 : base === "int4" ? 56_000 : 1000, list = float ? floats(base as "fp4" | "fp8") : [];
    const value = (label: string, key: "a" | "w", top: number): Control => float ? { type: "slider", label, min: 0, max: list.length - 1, step: 1, value: v[key], format: (i) => num(list[i].v), set: (i) => put({ [key]: i }) } : { type: "slider", label, min: ints ? -top : -8, max: ints ? top : 8, step: ints ? 1 : 0.01, value: v[key], format: num, set: (x) => put({ [key]: x }) };
    const out: Control[] = [
      pick("Number format", NAMES.map(([k, name]) => [k, name]), f, (format) => set({ format })), value("Activation", "a", F.top[0]), value("Weight", "w", F.top[1]),
      { type: "slider", label: "Sum so far", min: -most, max: most, step: ints ? 1 : 0.25, value: v.s, format: num, set: (s) => put({ s }) },
    ];
    if (f !== "bf16") out.push({ type: "slider", label: "Sum register", min: base === "fp8" ? 38 : 12, max: 48, step: 1, value: W, unit: "bits", set: (w) => set({ width: { ...o.width, [f]: w } }) });
    if (ints) out.push(pick("Partial products", [["plain", "Plain, as routed"], ["booth", "Booth, half the rows"]], o.partial, (partial) => set({ partial })));
    out.push(pick("Process", PROCESS(ctx), ctx.get<string | number>("process.node", "nangate45"), (x) => ctx.edit([["process.node", x === "nangate45" ? x : Number(x)]])));
    return out;
  },
  facts: (ctx, o) => {
    const { f, base, W, need, terms, m, key } = setup(ctx, o), d = ctx.data, n = kitOf(ctx), c = costs(d, key, n).find((x) => x.id === f)!, u = d.cell_um2, k = m.count, routed = BLOCK[f as Fmt], F = FORMATS[base], regs = f === "bf16" ? 0 : F.a + 3 * F.w + 8 + W, gates = regs * u.DFF_X1 + k.fa * u.FA_X1 + k.ha * u.HA_X1 + k.and * u.AND2_X1 + k.mux * u.MUX2_X1 + k.xor * u.XOR2_X1, notes: string[] = [];
    if (routed && W !== routed[1]) notes.push(`The cell was routed with a ${routed[1]}-bit sum, and the area and energy shown are for that width. Between the routed 21-bit and 32-bit INT8 cells each sum bit costs ${((d.blocks.w32.area_um2 - d.blocks.w21.area_um2) / 11).toFixed(1)} µm² and ${((1000 * (d.blocks.w32.pj_per_mac - d.blocks.w21.pj_per_mac)) / 11).toFixed(0)} fJ.`);
    if (routed && W === routed[1]) notes.push(`The gates drawn, with ${regs} flip-flops for operands, weights, control and sum, add up to ${gates.toFixed(0)} µm² of the ${d.blocks[routed[0]].area_um2.toFixed(0)} µm² routed at 45 nm. The rest is buffers, clock cells and the synthesis tool's own gate choice, which the record does not split.`);
    notes.push("The engine's INT8 array starts from the recorded Gemmini block (at 45 nm 1,230 µm² and 1.14 pJ a cell without glitches) and takes only ratios from the format blocks, whose INT8 cell in the same shape is 1,513 µm² and 0.94 pJ.", "Glitch energy: gate-level simulation with cell delays, times the 42% that SPICE keeps when partial swings count at their size. BF16 was never simulated with delays, so it borrows the FP8 cell's ratio.");
    if (key !== "45") notes.push(`At ${key} nm every value is the 45 nm cell times one factor (energy ${n.energy.toFixed(3)}, area ${n.area.toFixed(3)}).${asap5(ctx) ? " ASAP5 has no multiply-add cell: the area is our synthesis from four of its cells, the energy our 7 nm ratio times the node table's step." : key === "7" ? " The factor was measured on arrays routed at both nodes." : " At 7 nm the same rule is 10 to 38% low for energy."}`);
    return {
      rows: [["Result", num(m.after)], ["Area of one cell", `${sumOf(c.area) < 100 ? sumOf(c.area).toFixed(1) : Math.round(sumOf(c.area)).toLocaleString("en-US")} µm²`], ["Energy, glitches included", pj(sumOf(c.pj))], ["Clock, every cycle", pj(sumOf(c.idle))], ...(c.ns ? [["Shortest period, typical", `${c.ns.toFixed(2)} ns${c.clocks > 1 ? `, ${c.clocks} clocks deep` : ""}`]] as Array<[string, string]> : []), ...(f !== "bf16" ? [["Sum bits needed", `${need} for ${terms} products`]] as Array<[string, string]> : [])],
      warning: m.overflow ? `The true sum does not fit in ${W} bits, so the register wraps and the result is wrong.` : W < need && f !== "bf16" ? `${W} bits can overflow within ${terms} products.` : undefined,
      equations: f === "bf16" ? ["sum = round(sum + a × w), one rounding"] : ["W = floor(log2(K A B)) + 2", `K A B = ${terms} × ${F.top[0].toLocaleString("en-US")} × ${F.top[1].toLocaleString("en-US")}`, `W = ${need} bits`], notes,
      sources: ["Cells and feet: data/number_formats/nangate45_format_blocks.json; circuits in physical/openroad/number_formats", "BF16 and the engine's INT8: data/openroad/nangate45_gemmini_blocks.json", "7 nm: data/process_nodes/asap7.json. Scaling: vlsr/node_scaling.py", "Whole-chip rows: python -m vlsr.number_formats on this chip", "Sum width: docs/results/number_formats.md", d.published.horowitz.source, d.published.google7.source, ...d.state_of_art.map((s: any) => s.source)],
    };
  },
};
