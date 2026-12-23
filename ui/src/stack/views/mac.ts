import type { Control, Ctx, Facts, Opt, Scene, StackView } from "../types";
import { buildMac } from "../scenes/mac";
import { FORMATS, floats, mac, needed, toBf16, type Format, type Mac } from "../scenes/macBits";

const PROCESS: Array<[string | number, string]> = [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, "5 nm, scaling rules"], [3, "3 nm, scaling rules"]];
const nodeOf = (ctx: Ctx) => { const v = String(ctx.get<string | number>("process.node", "nangate45")); return ["7", "5", "3"].includes(v) ? v : "45"; };
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const num = (v: number) => (Number.isInteger(v) || Math.abs(v) >= 1e4 ? Math.round(v).toLocaleString("en-US") : `${+v.toPrecision(6)}`).replace("-", "−"), pj = (x: number) => (x >= 0.1 ? x.toFixed(2) : x.toPrecision(2)) + " pJ";
const F4 = floats("fp4"), F8 = floats("fp8"), listOf = (f: Format) => (f === "fp4" ? F4 : F8);
/** Routed block and the sum width it was routed with. */
const ROUTED: Record<Format, [block: string, width: number]> = { int8: ["w32", 32], int4: ["i4i8", 17], fp4: ["fp4", 14], fp8: ["fp8", 43], bf16: ["", 32] };

function setup(ctx: Ctx, o: Opt) {
  const f = o.format as Format, F = FORMATS[f], shape = ctx.get<any>("compute.arrays.shape", [64, 64]), rows = Array.isArray(shape) ? Number(shape[0]) || 64 : 64, terms = f === "fp4" ? 32 : rows, need = f === "bf16" ? 32 : needed(f, terms), W: number = f === "bf16" ? 32 : (o.width[f] as number);
  const code = (i: number, bits: number) => (f === "bf16" ? toBf16(i) : f === "int8" || f === "int4" ? i & ((1 << bits) - 1) : listOf(f)[i].code);
  const v = o.values[f] as { a: number; w: number; s: number }, m: Mac = mac(f, code(v.a, F.a), code(v.w, F.w), f === "bf16" ? v.s : BigInt(Math.round(v.s / F.unit)), W, o.partial === "booth");
  return { f, F, rows, terms, need, W, v, m, key: nodeOf(ctx) };
}
/** Energy and area of a routed cell at sum width W, 45 nm. INT8 was routed at 32 and 21 bits; the line through them carries the other widths and formats. */
function cell(d: any, f: Format, W: number) {
  if (f === "bf16") { const b = d.gemmini.bf16; return { pj: b.pj_per_mac, glitch: null as number | null, idle: b.idle_pj_per_cycle, area: b.area_um2, flops: null as number | null, how: "measured" }; }
  const [name, at] = ROUTED[f], b = d.blocks[name], hi = d.blocks.w32, lo = d.blocks.w21, per = (k: string) => (hi[k] - lo[k]) / 11, x = W - at, hit = x === 0 || (f === "int8" && W === 21), use = f === "int8" && W === 21 ? lo : b, dx = hit ? 0 : x;
  return { pj: use.pj_per_mac + dx * per("pj_per_mac"), glitch: use.pj_per_mac_with_glitches - use.pj_per_mac, idle: use.idle_pj_per_cycle + dx * per("idle_pj_per_cycle"), area: use.area_um2 + dx * per("area_um2"), flops: use.sequential_um2 as number, how: hit ? "measured" : f === "int8" && W > 21 && W < 32 ? "between" : "beyond" };
}
export const view: StackView = {
  id: "mac", order: 20, title: "Multiply-add cell", chip: true,
  about: "One cell of a matrix array at work. Each box is a gate with its true 45 nm footprint; the gaps are ours. A raised, coloured box holds a 1, and the ones column is on the right.",
  options: { format: "int8", partial: "plain", width: { int8: 32, int4: 17, fp4: 14, fp8: 43 }, values: { int8: { a: -93, w: 57, s: 12345 }, int4: { a: -93, w: 5, s: 1234 }, fp4: { a: 12, w: 4, s: 7.5 }, fp8: { a: 160, w: 90, s: 12.5 }, bf16: { a: 1.7, w: -0.42, s: 3.25 } } },
  build: (ctx, o) => {
    const { f, F, need, W, m } = setup(ctx, o), booth = o.partial === "booth" && (f === "int8" || f === "int4"), n = f === "int8" ? 8 : f === "bf16" ? 8 : 4;
    return buildMac(m, { dark: ctx.dark, need: f === "bf16" ? 99 : need, span: f === "bf16" ? 16 : f === "int8" || f === "int4" ? F.a + F.w : 8, hold: f === "bf16" ? null : [["Next weight", F.w], ["Weight passing through", F.w], ["Control", 8]], aText: `${num(m.a)}, ${F.a} bits`, wText: `${num(m.w)}, ${F.w} bits`, partials: booth ? `${F.w / 2} rows, Booth coded` : `${n} rows, one per bit`, sumText: f === "bf16" ? "FP32" : `${W} flip-flops` }) as unknown as Scene;
  },
  controls: (ctx, o, set) => {
    const { f, F, W, v } = setup(ctx, o), put = (patch: Opt) => set({ values: { ...o.values, [f]: { ...v, ...patch } } }), float = f === "fp4" || f === "fp8", ints = f === "int8" || f === "int4", most = f === "int8" ? 1_000_000 : f === "int4" ? 56_000 : f === "fp4" ? 1000 : 1000;
    const value = (label: string, key: "a" | "w", top: number): Control => float ? { type: "slider", label, min: 0, max: listOf(f).length - 1, step: 1, value: v[key], format: (i) => num(listOf(f)[i].v), set: (i) => put({ [key]: i }) } : { type: "slider", label, min: ints ? -top : -8, max: ints ? top : 8, step: ints ? 1 : 0.01, value: v[key], format: num, set: (x) => put({ [key]: x }) };
    const out: Control[] = [
      pick("Process", PROCESS, ctx.get<string | number>("process.node", "nangate45"), (x) => ctx.edit([["process.node", x === "nangate45" ? x : Number(x)]])),
      pick("Number format", (Object.keys(FORMATS) as Format[]).map((k) => [k, FORMATS[k].name]), f, (format) => set({ format })), value("Activation", "a", F.top[0]), value("Weight", "w", F.top[1]),
      { type: "slider", label: "Sum so far", min: -most, max: most, step: ints ? 1 : 0.25, value: v.s, format: num, set: (s) => put({ s }) },
    ];
    if (f !== "bf16") out.push({ type: "slider", label: "Sum register", min: f === "fp8" ? 38 : 12, max: 48, step: 1, value: W, unit: "bits", set: (w) => set({ width: { ...o.width, [f]: w } }) });
    if (ints) out.push(pick("Partial products", [["plain", "Plain, as routed"], ["booth", "Booth, half the rows"]], o.partial, (partial) => set({ partial })));
    return out;
  },
  facts: (ctx, o) => {
    const { f, F, rows, terms, need, W, m, key } = setup(ctx, o), d = ctx.data, c = cell(d, f, W), n = d.factors[key], k = m.count, H = d.published.horowitz, G = d.published.google7, up = (1.1 / 0.9) ** 2, int = f === "int8" || f === "int4";
    const fresh = String((ctx.run?.process as { node_nm?: number } | null)?.node_nm ?? 45) === key, unit = fresh ? ctx.run?.compute.find((u) => u.unit === "mxu") : undefined, r7 = d.routed7[f === "bf16" ? "bf16" : "int8"], same = f === "int8" || f === "bf16";
    const regs = f === "bf16" ? 0 : F.a + 3 * F.w + 8 + W, drawn = regs * d.cell_um2.DFF_X1 + k.fa * d.cell_um2.FA_X1 + k.ha * d.cell_um2.HA_X1 + k.and * d.cell_um2.AND2_X1 + k.mux * d.cell_um2.MUX2_X1 + k.xor * d.cell_um2.XOR2_X1;
    const out: Facts["rows"] = [
      ["This multiply-add", `${num(m.before)} + (${num(m.a)} × ${num(m.w)})`], ["Result", num(m.after)],
      ["Area of one cell", `${c.area * n.area < 100 ? (c.area * n.area).toFixed(1) : Math.round(c.area * n.area).toLocaleString("en-US")} µm²`],
      ...(f !== "bf16" ? [["Sum bits needed", `${need} for ${terms} terms`], ["Bits wasted", W > need ? `${W - need}, ${((100 * (W - need) * (d.blocks.w32.area_um2 - d.blocks.w21.area_um2)) / 11 / c.area).toFixed(0)}% of the area` : "none"]] as Array<[string, string]> : []),
      ...(unit?.energy_per_op_j ? [["The engine's arrays, this model", pj(2 * unit.energy_per_op_j * 1e12)] as [string, string]] : []),
    ];
    const theirs45 = f === "int8" ? H.mul8 + H.add32 : f === "bf16" ? H.fmul16 + H.fadd32 : null, theirs7 = f === "int8" ? G.mul8 + G.add32 : f === "bf16" ? G.bf16_mul + G.fadd32 : null, notes: string[] = [];
    if (key === "45" && theirs45) {
      const at = theirs45 * up, moving = f === "int8" ? ((8 + W) * d.flop_data_ff * 1.21) / 4000 : 0; out.push(["Published units, at 1.1 V", pj(at)]);
      notes.push(f === "int8" ? `Against Horowitz (2014): an 8-bit multiply and a 32-bit add are ${H.mul8} + ${H.add32} pJ at 0.9 V, or ${pj(at)} at our 1.1 V. Ours is ${(c.pj / at).toFixed(1)} times that. Moving the activation and the sum into ${8 + W} flip-flops adds about ${pj(moving)} if half the bits change. The other ${pj(c.pj - at - moving)} is routed wire and gate choice that our record does not split, so it is not explained.`
        : `Against Horowitz (2014): a 16-bit float multiply and a 32-bit float add are ${H.fmul16} + ${H.fadd32} pJ at 0.9 V, or ${pj(at)} at our 1.1 V. Ours is ${(c.pj / at).toFixed(1)} times that. It is a fused unit with two pipeline stages, but registers cannot account for a gap this large. It is not explained.`);
    } else if (key === "7" && theirs7) { out.push(["Published units, about 7 nm", pj(theirs7)]); notes.push(`Against Google's 7 nm table (2021): ${f === "int8" ? `an INT8 multiply and an INT32 add are ${G.mul8} + ${G.add32}` : `a BF16 multiply and an FP32 add are ${G.bf16_mul} + ${G.fadd32}`} pJ. Our own routed 7 nm cell takes ${pj(r7.pj_per_mac)} with its registers and wires, ${(r7.pj_per_mac / theirs7).toFixed(1)} times that${f === "bf16" ? ". The gap is not explained" : ""}.`); }
    const how = key !== "45" ? "" : c.how === "measured" ? "Energy and area are from our routed, simulated 45 nm cell." : c.how === "between" ? "INT8 was routed at 21 and 32 bits; this width is read off the line between them." : "This width was not routed: the change per bit is taken from the INT8 cells at 21 and 32 bits.";
    if (how) notes.unshift(how); else notes.unshift(key === "7" ? `Our 45 nm cell times the ratio measured on arrays we routed at both nodes (energy ${n.energy.toFixed(3)}). ${same ? "" : "This format was not routed at 7 nm. "}The kit is predictive.` : `Our 45 nm cell times a scaling rule (energy ${n.energy.toFixed(3)}, likely range ${n.band[0].toFixed(3)} to ${n.band[1].toFixed(3)}). At 7 nm the same rule came out 10 to 38% low for energy, so the step from 7 nm to here is not reliable.`);
    notes.push(c.glitch === null ? "Glitches, the extra switching while signals settle, are left out. They were not measured for this format." : `Glitches, the extra switching while signals settle, are left out of the engine's energy. At 45 nm they add ${pj(c.glitch)} to this cell${c.how === "measured" ? "" : " at its routed width"}, simulated with gate delays but no wire delays.`);
    if (f !== "bf16") notes.push(o.partial === "booth" && int ? "Booth coding turns pairs of weight bits into −2 to 2 times the activation. Drawn for comparison: our routed cell uses plain products." : `The gates drawn come to ${drawn.toFixed(0)} µm²${c.how === "measured" ? ` of the ${Math.round(c.area).toLocaleString("en-US")} µm² routed at 45 nm; ${f === "int8" ? `the ${regs} flip-flops match its registers (${c.flops!.toFixed(0)} µm²). The rest is ` : "the rest is "}buffers, clock and control` : " at 45 nm"}. The synthesis tool may arrange its tree differently.`, `Counted for ${terms === 32 ? "a block of 32 terms" : `the array's ${rows} rows`}, every term at its largest. The engine's own cells keep 32 bits${f === "int8" ? ", and their weight registers are as wide, so there the 11 spare bits are 23% of the area" : ""}.`);
    else notes.push("The significand multiplier is drawn gate by gate. Alignment, addition and rounding are shown as rows of bits; their gates and the pipeline registers are not drawn.");
    if (!int && f !== "bf16") notes.push(`The sum is exact: a whole number of ${f === "fp4" ? "quarters" : "2⁻¹⁸ steps"}, so nothing is rounded inside the array. The unit that scales a finished block is not drawn.`);
    notes.push("Rows light up in the order signals pass through them, not at true speed. The format, values and sum width are for study; the engine's arrays are INT8 and BF16, and a model's mix of the two sets the figure above. The engine charges their clock apart.", `State of the art. ${d.state_of_art.map((s: any) => s.text).join(" ")}`);
    return {
      bars: { unit: "pJ", parts: [["Multiply and add", c.pj * n.energy], ["Clock, every cycle", c.idle * n.idle], ...(c.glitch !== null && key === "45" ? [["Glitches, not in the engine", c.glitch] as [string, number]] : [])] },
      rows: out, warning: m.overflow ? `The true sum does not fit in ${W} bits, so the register wraps and the result is wrong.` : W < need && f !== "bf16" ? `${W} bits can overflow within ${terms} terms.` : undefined,
      equations: f === "bf16" ? ["sum = round(sum + a × w), one rounding"] : ["W = floor(log2(K A B)) + 2", `K A B = ${terms} × ${F.top[0].toLocaleString("en-US")} × ${F.top[1].toLocaleString("en-US")}`, `W = ${need} bits`], notes,
      sources: ["Cells: data/number_formats/nangate45_format_blocks.json", "BF16: data/openroad/nangate45_gemmini_blocks.json", "7 nm: data/process_nodes/asap7.json", "Scaling: vlsr/node_scaling.py", H.source, G.source, ...d.state_of_art.map((s: any) => s.source)],
    };
  },
  plot: {
    height: 204,
    title: (ctx, o) => { const { m } = setup(ctx, o); return `${num(m.a)} × ${num(m.w)} = ${num(m.product)}`; },
    draw(c, W, H, ctx, o, _scene, css) {
      const { m, f } = setup(ctx, o), n = m.terms.length, dy = Math.min(16, H / n), left = 112, widest = Math.max(...m.terms.map((t) => t.bits.length + t.col)), dx = Math.min(8.5, (W - left - 2) / widest), ink = css("--ink"), faint = css("--ink-3"), blue = css("--s1");
      c.clearRect(0, 0, W, H); c.textBaseline = "middle";
      m.terms.forEach((t, i) => {
        const y = dy * (i + 0.5), strong = /^(product|sum after|a|w)$|^(a|w), |FP32/.test(t.name); c.font = "11px Inter, sans-serif"; c.textAlign = "left"; c.fillStyle = strong ? ink : faint; c.fillText(t.name, 0, y); c.font = `${Math.min(11, dx * 1.5)}px ui-monospace, monospace`; c.textAlign = "center";
        [...t.bits].forEach((b, j) => { const x = W - (t.bits.length - 1 - j + t.col + 0.5) * dx; c.fillStyle = b === "1" ? blue : faint; c.globalAlpha = b === "1" ? 1 : 0.55; c.fillText(b, x, y); }); c.globalAlpha = 1;
        if (t.name === "product" || (t.name === "sum after" || t.name.startsWith("sum after"))) { c.strokeStyle = css("--rule"); c.lineWidth = 1; c.beginPath(); c.moveTo(left, y - dy / 2); c.lineTo(W, y - dy / 2); c.stroke(); }
      }); void f;
    },
    note: (ctx, o) => { const { m, f } = setup(ctx, o); return !m.ok ? "These bits do not match plain arithmetic." : (f === "int8" || f === "int4") && o.partial === "booth" ? "Two's complement. Each row's top bit is inverted, and negative rows are completed by a 1 in the next row; a constant corrects them." : f === "int8" || f === "int4" ? "Two's complement. Each row starts under its own bit; products with one sign bit are inverted, and the constant corrects them." : f === "bf16" ? "Exponents and signs are handled beside these rows." : "Magnitudes; the sign is applied before the sum."; },
  },
};
