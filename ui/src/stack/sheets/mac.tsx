import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { FORMATS, floats, mac, needed, toBf16, type Format, type Mac } from "../scenes/macBits";
import { BG, Dim, EDGE, INK, INK2, INK3, Key, Ln, Pair, Plate, RULE, Sheet, T, Table, lin, n0, s3 } from "./circuitkit";
import { asap5, kitOf, nodeName, nodeOf, type Kit } from "./kit";

/** The formats of the sheet. Block-scaled ones use the FP4 or FP8 cell and a foot shared by a block of cells. */
export type Fmt = "int4" | "int8" | "fp8" | "mxfp8" | "mxfp4" | "nvfp4" | "bf16";
export const NAMES: Array<[Fmt, string, Format]> = [["int8", "INT8", "int8"], ["int4", "INT4 weight × INT8", "int4"], ["fp8", "FP8 (E4M3)", "fp8"], ["mxfp8", "MXFP8, blocks of 32", "fp8"], ["mxfp4", "MXFP4, blocks of 32", "fp4"], ["nvfp4", "NVFP4, blocks of 16", "fp4"], ["bf16", "BF16, FP32 sum", "bf16"]];
export const BLOCK: Partial<Record<Fmt, [block: string, width: number]>> = { int8: ["w32", 32], int4: ["i4i8", 17], fp8: ["fp8", 43], mxfp8: ["fp8", 43], mxfp4: ["fp4", 14], nvfp4: ["nvfp4", 13] };
export const baseOf = (f: Fmt): Format => NAMES.find(([k]) => k === f)?.[2] ?? "int8";
/** Terms one cell's sum may collect: a block for the scaled formats, else the rows of the array. */
export const termsOf = (f: Fmt, rows: number) => (f === "mxfp4" || f === "mxfp8" ? 32 : f === "nvfp4" ? 16 : rows);
export { nodeOf };

export interface Cost { id: string; name: string; fmt: Fmt; area: { reg: number; logic: number; foot: number }; pj: { mac: number; glitch: number; foot: number }; idle: { cell: number; foot: number }; ns: number | null; clocks: number }
/** Routed cost per cell at 45 nm, times the engine's factors at other nodes. Glitches keep the share SPICE keeps. */
export function costs(d: any, key: string, n: Kit): Cost[] {
  const F = d.feet, share = d.glitch_share as number, at45 = key === "45";
  const one = (id: string, name: string, fmt: Fmt, block: string, foot?: string): Cost => { const b = d.blocks[block], f = foot ? F[foot] : null, per = f ? 1 / f.cells : 0; return {
    id, name, fmt, clocks: 1, ns: at45 ? d.period_ns - b.setup_slack_ns : null, area: { reg: b.sequential_um2 * n.area, logic: (b.area_um2 - b.sequential_um2) * n.area, foot: f ? f.area_um2 * per * n.area : 0 },
    pj: { mac: b.pj_per_mac * n.energy, glitch: share * (b.pj_per_mac_with_glitches - b.pj_per_mac) * n.energy, foot: f ? (f.pj_per_op + share * (f.pj_per_op_with_glitches - f.pj_per_op)) * per * n.energy : 0 }, idle: { cell: b.idle_pj_per_cycle * n.idle, foot: f ? f.idle_pj_per_cycle * per * n.idle : 0 } }; };
  const B = d.gemmini.bf16, fp8 = d.blocks.fp8, ratio = share * (fp8.pj_per_mac_with_glitches / fp8.pj_per_mac - 1);
  return [one("mxfp4", "MXFP4, 14-bit sum", "mxfp4", "fp4", "mxfp4"), one("nvfp4", "NVFP4, 13-bit sum", "nvfp4", "nvfp4", "nvfp4"), one("int4", "INT4 × INT8, 17-bit sum", "int4", "i4i8"), one("int8x", "INT8, 21-bit sum", "int8", "w21"), one("int8", "INT8, 32-bit sum", "int8", "w32"), one("fp8", "FP8, 43-bit sum", "fp8", "fp8"), one("mxfp8", "MXFP8, 43-bit sum", "mxfp8", "fp8", "mxfp8"),
    { id: "bf16", name: "BF16, FP32 sum", fmt: "bf16", clocks: B.clocks, ns: at45 ? B.min_period_ns : null, area: { reg: 0, logic: B.area_um2 * n.area, foot: 0 }, pj: { mac: B.pj_per_mac * n.energy, glitch: B.pj_per_mac * ratio * n.energy, foot: 0 }, idle: { cell: B.idle_pj_per_cycle * n.idle, foot: 0 } }];
}
export const sumOf = (x: Record<string, number>) => Object.values(x).reduce((a, b) => a + b, 0);

export interface Setup { f: Fmt; base: Format; W: number; need: number; terms: number; m: Mac; key: string; v: { a: number; w: number; s: number } }
export function setup(ctx: Ctx, o: Opt): Setup {
  const f: Fmt = NAMES.some(([k]) => k === o.format) ? o.format : "int8", base = baseOf(f), F = FORMATS[base], shape = ctx.get<any>("compute.arrays.shape", [64, 64]), rows = Array.isArray(shape) ? Number(shape[0]) || 64 : 64, terms = termsOf(f, rows), W: number = f === "bf16" ? 32 : (o.width[f] ?? BLOCK[f]![1]), need = f === "bf16" ? 32 : needed(base, terms);
  const code = (i: number, bits: number) => (base === "bf16" ? toBf16(i) : base === "int8" || base === "int4" ? i & ((1 << bits) - 1) : floats(base as "fp4" | "fp8")[i].code), v = o.values[base];
  return { f, base, W, need, terms, key: nodeOf(ctx), v, m: mac(base, code(v.a, F.a), code(v.w, F.w), base === "bf16" ? v.s : BigInt(Math.round(v.s / F.unit)), W, o.partial === "booth") };
}

type Bit = { v: number; g: number };
/** The compressor tree column by column: every stage's dots and the threes that enter a full adder. Same rule as macBits. */
export function stages(cols: number[][], width: number): { dots: Bit[][]; fa: number }[] {
  const out: { dots: Bit[][]; fa: number }[] = []; let c = cols;
  for (;;) {
    const go = Math.max(...c.map((x) => x.length)) > 2; let fa = 0;
    out.push({ dots: c.map((x) => x.map((v, j) => { const g = go && j < x.length - (x.length % 3) ? Math.floor(j / 3) : -1; if (g >= 0 && j % 3 === 0) fa++; return { v, g }; })), fa }); if (!go) return out;
    const next: number[][] = Array.from({ length: width }, () => []); c.forEach((b, i) => { let j = 0; for (; j + 2 < b.length; j += 3) { const t = b[j] + b[j + 1] + b[j + 2]; next[i].push(t & 1); if (i + 1 < width) next[i + 1].push(t >> 1); } for (; j < b.length; j++) next[i].push(b[j]); }); c = next;
  }
}

const REG = "var(--s1)", UNUSED = "var(--s4)", LOG = "var(--s3)", FOOT = "var(--s2)";
function Dots({ q, d, booth }: { q: Setup; d: any; booth: boolean }) {
  const at45 = q.key === "45", um = (a: number) => (at45 ? `, ${s3(a)} µm²` : ""), { m, base, W, need } = q, F = FORMATS[base], bf = base === "bf16", part = m.rows.filter((r) => r.part === "partial"), P = bf ? 16 : base === "int8" ? 16 : base === "int4" ? 12 : 8, cols: number[][] = Array.from({ length: P }, () => []); part.forEach((r) => r.cells.forEach((c) => c.col < P && cols[c.col].push(c.v)));
  const st = stages(cols, P), u = d.cell_um2, span = bf ? 32 : Math.max(W, P), rp = 9.5, hs = st.map((s) => Math.max(...s.dots.map((c) => c.length))), after = m.rows.filter((r) => ["shift", "sign", "before", "add", "sum"].includes(r.part));
  const pc = booth && m.count.mux ? `${m.count.mux} Booth selectors` : `${m.count.and} AND2_X1${um(m.count.and * u.AND2_X1)}`, chain = m.rows.find((r) => r.part === "carry")!;
  const top = 30, gap = 15, body = hs.reduce((a, h) => a + h * rp + gap, 0), rowH = 17, H = top + body + rowH * (after.length + 1) + 26;
  const cost = (p: string, n: number) => (p === "add" && !bf ? `${W} FA_X1${um(W * u.FA_X1)}` : p === "sum" && !bf ? `${W} DFF_X1${um(W * u.DFF_X1)}` : p === "shift" && !bf ? `${n} MUX2_X1` : p === "sign" ? `${n} XOR2_X1` : "");
  return <Plate n={1} height={H} title={`Dot diagram of the ${bf ? "BF16" : F.name} multiply-add${bf ? " with an FP32 sum" : ""}: every bit, column by column`}
    caption={<>{at45 ? "" : "Gates are counted and named as at 45 nm; no such cell was drawn at this node, so no areas. "}One column per power of two, the least significant bit at the right. A dot is one bit, filled when it is 1 for the operands chosen. A box round three dots is a full adder: it returns one bit to its column and one to the next. {!bf && W > need ? `The sum of ${q.terms} products never needs more than ${need} bits, so ${W - need} flip-flops and full adders are never used.` : !bf && W < need ? `${need} bits are needed for ${q.terms} products, so ${W} bits can overflow.` : bf ? "The significand product is 16 bits. Aligning, normalising and rounding the FP32 sum is most of the cell." : `The register is exactly wide enough for ${q.terms} products.`}</>}
    draw={(w) => {
      const wide = w > 760, L = wide ? 168 : 132, R = wide ? 172 : 128, cw = Math.min(17, (w - L - R) / span), x0 = L + (w - L - R + cw * span) / 2, X = (c: number) => x0 - (c + 0.5) * cw, r = Math.min(3.3, cw * 0.36), out: ReactElement[] = []; let y = top, shiftN = 0;
      const name = (p: string) => (p === "shift" ? (bf ? "Align to exponent" : `Shift by ${2 ** shiftN++} or 0`) : p === "sign" ? "Apply the sign" : p === "before" ? (bf ? "FP32 sum in, aligned" : "Sum from above") : p === "add" ? (bf ? "Add and normalise" : `Adder, ${W} bits`) : bf ? "FP32 register" : `Sum register, ${W} bits`);
      const lab = (yy: number, a: string, b: string) => <g key={`l${yy}`}><T x={L - 10} y={yy} a="end">{a}</T><T x={x0 + 10} y={yy} c={INK3} s={10.5}>{b}</T></g>;
      st.forEach((s, k) => {
        const h = hs[k] * rp; if (k) out.push(<Ln key={`r${k}`} d={`M${X(span - 0.5)} ${y - gap / 2 - 3}H${x0}`} c={RULE} />);
        s.dots.forEach((c, i) => { for (let g = 0; g * 3 + 2 < c.length && c[g * 3].g >= 0; g++) out.push(<rect key={`g${k}-${i}-${g}`} x={X(i) - Math.min(5.2, cw * 0.46)} y={y + g * 3 * rp - 4.6} width={2 * Math.min(5.2, cw * 0.46)} height={2 * rp + 9.2} rx={3.5} fill="none" stroke={INK3} strokeWidth={0.9} />); c.forEach((b, j) => out.push(<circle key={`d${k}-${i}-${j}`} cx={X(i)} cy={y + j * rp} r={r} fill={b.v ? REG : BG} stroke={b.v ? REG : INK3} strokeWidth={0.9} />)); });
        out.push(lab(y + h / 2 - 1, k === 0 ? (booth ? "Booth partial products" : "Partial products") : k === st.length - 1 ? "Two rows left" : `After stage ${k}`, k === 0 ? pc : s.fa ? `${s.fa} FA_X1${um(s.fa * u.FA_X1)}` : "")); if (k === 0 && s.fa) out.push(<T key="fa0" x={x0 + 10} y={y + h / 2 + 12} c={INK3} s={10.5}>{`${s.fa} FA_X1${um(s.fa * u.FA_X1)}`}</T>);
        y += h + gap;
      });
      const line = (key: string, cells: Array<{ col: number; v: number }>, a: string, b: string, square: boolean, unused = 999) => { const yy = y; out.push(lab(yy + 3.5, a, b)); cells.forEach((c) => c.col < span && out.push(square ? <rect key={`${key}${c.col}`} x={X(c.col) - cw / 2 + 0.7} y={yy - 6} width={cw - 1.4} height={12} fill={c.v ? (c.col >= unused ? UNUSED : REG) : BG} fillOpacity={0.85} stroke={c.col >= unused ? UNUSED : INK2} strokeWidth={0.9} /> : <circle key={`${key}${c.col}`} cx={X(c.col)} cy={yy} r={r} fill={c.v ? REG : BG} stroke={c.v ? REG : INK3} strokeWidth={0.9} />)); y += rowH; };
      line("c", chain.cells, `Carry chain, ${chain.cells.length} bits`, `${chain.cells.length} FA_X1, HA_X1`, true); after.forEach((q0, i) => line(`a${i}`, q0.cells, name(q0.part), cost(q0.part, q0.cells.length), q0.part !== "before", q0.part === "sum" || q0.part === "add" ? (bf ? 999 : need) : 999));
      const yb = y + 4; return <>{Array.from({ length: Math.floor(span / 4) + 1 }, (_, i) => i * 4).filter((c) => c < span).map((c) => <g key={c}><Ln d={`M${X(c)} ${top - 9}V${y - 10}`} c={RULE} o={0.7} /><T x={X(c)} y={top - 14} a="middle" s={10} c={INK3}>{c}</T></g>)}<T x={L - 10} y={top - 14} a="end" s={10.5} c={INK3}>Bit</T>{out}
        {!bf && <Dim x1={X(Math.min(need, W) - 0.5)} y1={yb} x2={x0} y2={yb} label={`${Math.min(need, W)} bits hold ${q.terms} products`} side={15} />}{!bf && W > need && <Dim x1={X(W - 0.5)} y1={yb} x2={X(need - 0.5)} y2={yb} label={`${W - need} never used`} side={15} />}</>;
    }}>
    <Key items={[[<circle cx={8} cy={5} r={3.3} fill={REG} />, "1"], [<circle cx={8} cy={5} r={3.3} fill={BG} stroke={INK3} />, "0"], [<rect x={4} y={0.5} width={8} height={9} rx={3} fill="none" stroke={INK3} />, "Three bits into a full adder"], [<rect x={2} y={0.5} width={11} height={9} fill={BG} stroke={INK2} />, "One gate or flip-flop"], ...(W > need && !bf ? [[<rect x={2} y={0.5} width={11} height={9} fill={UNUSED} />, "Bits no sum can reach"] as [ReactElement, string]] : [])]} />
  </Plate>;
}

/** Placed cell area of every format, drawn as squares to one scale. */
function Footprints({ c, f, key45 }: { c: Cost[]; f: Fmt; key45: boolean }) {
  const list = c.filter((x) => x.id !== "int8x"), side = (x: Cost) => Math.sqrt(sumOf(x.area)), big = Math.max(...list.map(side));
  return <Plate n={2} height={(w) => 78 + big * scaleOf(w)} title={`Standard-cell area of one cell, squares to one scale${key45 ? "" : ", scaled from 45 nm"}`}
    caption={`Placed cells without fill. At the routed blocks' 50% density a cell takes twice this on the die. Blue is flip-flops, orange the share of the scaling foot. For BF16 the record does not split registers from logic, and its cell also holds Gemmini's second dataflow.`}
    draw={(w, h) => {
      const k = scaleOf(w), base = h - 48, gap = 7, slot = (q: Cost) => Math.max(38, side(q) * k), tot = list.reduce((a, q) => a + slot(q), 0) + gap * (list.length - 1); let x = Math.max(2, (w - tot) / 2); const bar = [100, 50, 20, 10, 5, 2].find((v) => v <= big * 0.55) ?? 1;
      return <>{list.map((q) => { const s = side(q), px = s * k, A = sumOf(q.area), X = x + (slot(q) - px) / 2, on = q.fmt === f, hr = (q.area.reg / A) * px, hf = (q.area.foot / A) * px; x += slot(q) + gap; return <g key={q.id}>
        <rect x={X} y={base - px} width={px} height={px} fill="color-mix(in srgb, var(--s3) 34%, var(--bg))" />{hr > 0 && <rect x={X} y={base - hr} width={px} height={hr} fill={REG} opacity={0.75} />}{hf > 0 && <rect x={X} y={base - px} width={px} height={hf} fill={FOOT} opacity={0.85} />}<rect x={X} y={base - px} width={px} height={px} fill="none" stroke={INK} strokeWidth={on ? 2 : 1} />
        <T x={X + px / 2} y={base + 14} a="middle" s={10.5} c={on ? INK : INK2} b={on}>{q.name.split(/[ ,]/)[0]}</T><T x={X + px / 2} y={base + 27} a="middle" s={10} c={INK3}>{A >= 1000 ? n0(A) : s3(A)}</T>{q.id === "bf16" && <Dim x1={X} y1={base - px - 9} x2={X + px} y2={base - px - 9} label={`${s3(s)} µm`} side={-6} />}</g>; })}
        <Ln d={`M8 26V20H${8 + bar * k}V26`} c={INK} w={1.3} /><T x={8} y={14} c={INK}>{`${bar} µm`}</T><T x={w / 2} y={h - 4} a="middle" s={10.5} c={INK3}>µm² of standard cells</T></>;
    }} />;
}
let widest = 290; const scaleOf = (w: number) => Math.min(2.6, Math.max((w - 7 * 45) / 101, 0.6), (w - 60) / widest);

/** Energy, clock and delay of every format, with BF16 cut where it leaves the scale. */
function Bars({ c, f, period }: { c: Cost[]; f: Fmt; period: number }) {
  const rh = 23, top = 34, H = top + c.length * rh + 34, others = c.filter((x) => x.id !== "bf16");
  const panes: Array<{ name: string; unit: string; max: number; get: (x: Cost) => Array<[number, string]>; text: (x: Cost) => string }> = [
    { name: "Multiply-add", unit: "pJ", max: 1.25 * Math.max(...others.map((x) => sumOf(x.pj))), get: (x) => [[x.pj.mac, REG], [x.pj.glitch, UNUSED], [x.pj.foot, FOOT]], text: (x) => s3(sumOf(x.pj)) },
    { name: "Clock", unit: "pJ, every cycle", max: 1.45 * Math.max(...others.map((x) => sumOf(x.idle))), get: (x) => [[x.idle.cell, REG], [x.idle.foot, FOOT]], text: (x) => s3(sumOf(x.idle)) },
    ...(c[0].ns ? [{ name: "Shortest period", unit: "ns, typical", max: 1.55 * period, get: (x: Cost) => [[x.ns ?? 0, LOG]] as Array<[number, string]>, text: (x: Cost) => `${s3(x.ns ?? 0)}${x.clocks > 1 ? ` × ${x.clocks}` : ""}` }] : [])];
  return <Plate n={3} height={H} title="What each format costs in energy, clock and delay" caption={`Energy is above the clock, which is paid whether or not the cell multiplies. A broken bar runs off the scale. Every format shares one array clock, so the slowest cell, BF16 at ${s3(period)} ns, sets it. Glitches keep the ${(100 * 0.4155).toFixed(0)}% of gate-level switching that SPICE keeps.${c[0].ns ? "" : " Delay was characterised at 45 nm only."}`}
    draw={(w) => { const L = w > 520 ? 142 : 118, gap = 14, pw = (w - L - gap * (panes.length - 1)) / panes.length; return <>
      {c.map((x, i) => <g key={x.id}>{x.fmt === f && <rect x={0} y={top + i * rh} width={w} height={rh} fill="var(--accent-soft)" opacity={0.6} />}<T x={4} y={top + i * rh + 15.5} c={x.fmt === f ? INK : INK2} s={10.5}>{w > 520 ? x.name : x.name.replace(/-bit sum| × INT8/g, "").replace("FP32 sum", "FP32").replace(/, (\d+)$/, ", $1 b")}</T></g>)}
      {panes.map((p, j) => { const X = L + j * (pw + gap), sx = lin(0, p.max, X, X + pw - 4, 3); return <g key={p.name}><T x={X} y={12} s={10.5} c={INK}>{p.name}</T><T x={X} y={25} s={10} c={INK3}>{p.unit}</T><Ln d={sx.ticks.map((t) => `M${sx(t)} ${top}V${top + c.length * rh}`).join("")} c={RULE} /><Ln d={`M${X} ${top}V${top + c.length * rh}H${X + pw - 4}`} c={INK3} />{sx.ticks.map((t) => <T key={t} x={sx(t)} y={top + c.length * rh + 14} a="middle" s={10} c={INK3}>{s3(t)}</T>)}
        {c.map((x, i) => { let v = 0; const y = top + i * rh + 6, tot = p.get(x).reduce((a, [q]) => a + q, 0), over = tot > p.max; return <g key={x.id}>{p.get(x).map(([q, col], k) => { const a = sx(Math.min(p.max, v)), b = sx(Math.min(p.max, v + q)); v += q; return b > a ? <rect key={k} x={a} y={y} width={b - a} height={11} fill={col} opacity={0.82} /> : null; })}
          {over && <path d={`M${sx(p.max * 0.86) - 3} ${y + 13}l5 -15h6l-5 15Z`} fill={BG} stroke={EDGE} strokeWidth={0.8} />}<T x={over ? sx(p.max * 0.8) : sx(tot) + 4} y={y + 9.5} s={10.5} c={INK} a={over ? "end" : "start"} halo={!over}>{over ? <tspan fill="#fff" fontWeight={600}>{p.text(x)}</tspan> : p.text(x)}</T></g>; })}</g>; })}</>; }}>
    <Key items={[[<rect width={16} height={10} fill={REG} opacity={0.82} />, "Cell"], [<rect width={16} height={10} fill={UNUSED} opacity={0.82} />, "Glitches"], [<rect width={16} height={10} fill={FOOT} opacity={0.82} />, "Scaling foot, its share per cell"]]} />
  </Plate>;
}

/** Multiply-adds of the last run by format, and their energy in this chip's arrays. */
export function share(ctx: Ctx) {
  const r = ctx.run, d = ctx.data; if (!r) return null; let i8 = 0, b16 = 0; for (const o of r.operations.by_name) { const macs = (o.terms_s?.["compute:mxu"] ? o.flops ?? 0 : 0) / 2; if (o.name.startsWith("attention") || /state|recurrent|qk|pv/.test(o.name)) b16 += macs; else i8 += macs; }
  const g = ctx.get<string>("accuracy.array_glitches", ""), k = g === "spice" ? d.glitch_share : g === "counted" ? 1 : 0, G = d.gemmini, fp8 = d.blocks.fp8, n = kitOf(ctx).energy, e8 = (G.int8.pj_per_mac + k * (d.blocks.g32.pj_per_mac_with_glitches - d.blocks.g32.pj_per_mac)) * n, e16 = G.bf16.pj_per_mac * (1 + k * (fp8.pj_per_mac_with_glitches / fp8.pj_per_mac - 1)) * n;
  return { i8, b16, e8, e16, j8: i8 * e8 * 1e-12, j16: b16 * e16 * 1e-12, tokens: r.tokens_per_step };
}

export function MacSheet({ ctx, o, q }: { ctx: Ctx; o: Opt; q: Setup }) {
  const d = ctx.data, F = kitOf(ctx), c = costs(d, q.key, F), x = share(ctx), H = d.published.horowitz, G = d.published.google7, num = (v: number) => (Number.isInteger(v) || Math.abs(v) >= 1e4 ? n0(v) : `${+v.toPrecision(6)}`).replace("-", "−"), mm = (r: any) => (r.mesh_mm2 ? s3(r.mesh_mm2) : "–");
  widest = c.filter((v) => v.id !== "int8x").reduce((a, v) => a + Math.sqrt(sumOf(v.area)), 0); const up = (1.1 / 0.9) ** 2, period = d.period_ns;
  return <Sheet>
    <p className="text-[13px] text-ink">{`${num(q.m.before)} + (${num(q.m.a)} × ${num(q.m.w)}) = ${num(q.m.after)}.`}{q.m.overflow ? <span className="text-warn"> The true sum does not fit the register, so it wraps.</span> : null}{x ? <span className="text-ink-2">{` In this run BF16 is ${(100 * x.b16 / (x.b16 + x.i8)).toFixed(0)}% of the multiply-adds and ${(100 * x.j16 / (x.j16 + x.j8)).toFixed(0)}% of their energy: ${s3(x.e16)} pJ each against ${s3(x.e8)} pJ for INT8.`}</span> : null}</p>
    <Dots q={q} d={d} booth={o.partial === "booth" && (q.base === "int8" || q.base === "int4")} />
    <Pair cols="grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]"><Footprints c={c} f={q.f} key45={q.key === "45"} /><Bars c={c} f={q.f} period={period} /></Pair>
    <Table title="What the format does to the whole baseline chip at 45 nm: Qwen3-8B, decode, 16 users, 4,096 tokens of context" head={["Weights and activations", "tok/s", "mJ per token", "One 64 × 64 mesh, mm²", "Arrays, mJ per token", "HBM, mJ per token", "HBM read, GB a step"]}
      rows={d.measured.map((r: any) => ({ on: r.choice === "baseline", cells: r.error ? [r.label, "refused", "–", "–", "–", "–", "–"] : [r.label, s3(r.tokens_per_s), s3(r.mj_per_token), mm(r), s3(r.arrays_mj), s3(r.hbm_mj), s3(r.hbm_gb)] }))}
      note="Recorded runs of nw45_vlsr_realistic at the slow corner, every correction on, all with the analytic mapper: the AccelForge mapper behind the speed in the panel does not take block-scaled formats, and gives 263.0 tok/s in the first row and 283.6 in the second. Attention stays in BF16 in every row. Model accuracy is not in this table. No 4-bit format has been run on this model by us." />
    <Table title="One multiply-add with its accumulation, against published circuits" head={["", "Node and supply", "INT8, pJ", "BF16, pJ"]} rows={[
      { on: true, cells: [q.key === "45" ? "This chip's cells, routed, glitches included" : asap5(ctx) ? "This chip's cells: ASAP5 has none, so ours at 45 nm times the engine's factors" : "This chip's cells: ours at 45 nm times the engine's factors", q.key === "45" ? "45 nm, 1.1 V" : `${nodeName(ctx)}, ${s3(F.vdd)} V, scaled`, x ? s3(x.e8) : "–", x ? s3(x.e16) : "–"] },
      { cells: ["Horowitz, ISSCC 2014: 8-bit multiply + 32-bit add; FP16 multiply + FP32 add", "45 nm, 0.9 V", s3(H.mul8 + H.add32), s3(H.fmul16 + H.fadd32)] },
      { cells: ["The same at 1.1 V, by V²", "45 nm", s3((H.mul8 + H.add32) * up), s3((H.fmul16 + H.fadd32) * up)] },
      { cells: ["Google, ISCA 2021, Table 2: the same operations; BF16 multiply + FP32 add", "about 7 nm", s3(G.mul8 + G.add32), s3(G.bf16_mul + G.fadd32)] },
      { cells: ["Our routed 7 nm cells, no glitches", "ASAP7, 0.7 V", s3(d.routed7.int8.pj_per_mac), s3(d.routed7.bf16.pj_per_mac)] },
      { cells: ["NVIDIA test chip, JSSC 2023: 4-bit operands, whole accelerator, 95.6 TOPS/W", "5 nm, 0.46 V", "0.0105 (INT4)", "–"] }]}
      note="The published figures are arithmetic alone. Ours include the cell's registers and the wires between cells. That explains part of the INT8 gap and little of the BF16 gap, which stays open." />
  </Sheet>;
}
