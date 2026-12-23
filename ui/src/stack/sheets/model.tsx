import type { ReactElement } from "react";
import type { Ctx, OpRow, Opt, PointResult } from "../types";
import { arrayPeaks, at, bound, joules, secs, si, tableName, words } from "../scenes/model";
import { LANES, laneOf } from "./token";
import { Axes, CARD, Dim, Fig, Key, Sized, Table, lin, log, step, ticks } from "./draft";

type Pass = "train_fwd" | "train_bwd";
const viewer = `model-${Math.random().toString(36).slice(2)}`, answers = new Map<string, PointResult>();
let working = false, wanted: { key: string; body: object } | null = null;

const passRequest = (ctx: Ctx, o: Opt, phase: Pass) => { const body = { spec: JSON.stringify(ctx.spec), model: ctx.workload.model, phase, batch: o.batch, context: o.tokens, viewer }; return { key: JSON.stringify(body), body }; };
/** The two training passes, asked for one after the other: a second engine run never starts while one is going. */
function passes(ctx: Ctx, o: Opt) {
  const f = passRequest(ctx, o, "train_fwd"), b = passRequest(ctx, o, "train_bwd"), fwd = answers.get(f.key), bwd = answers.get(b.key);
  wanted = !fwd ? f : fwd.ok && !bwd ? b : null;
  if (wanted && !working) {
    working = true;
    setTimeout(async () => {             // the chip file may still be changing: ask for what is wanted now
      const q = wanted; if (q) {
        const r: PointResult = await fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(q.body) }).then(async (x) => (x.ok ? x.json() : { ok: false, reason: (await x.json().catch(() => null))?.error ?? `${x.status} ${x.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." }));
        if (r.reason?.includes("can't be reached")) setTimeout(() => answers.delete(q.key), 10_000);      // ask again at the next change
        if (!r.superseded) { answers.set(q.key, r); if (answers.size > 24) answers.delete(answers.keys().next().value!); }
      }
      working = false; ctx.redraw();
    }, 800);
  }
  return { fwd, bwd, refused: fwd && !fwd.ok ? fwd.reason : bwd && !bwd.ok ? bwd.reason : null };
}

export const modelOf = (ctx: Ctx) => ctx.data?.models?.[ctx.workload.model];
export const mxu = (run: PointResult | null) => run?.compute.find((c) => c.unit === "mxu");
/** Matrix FLOPs of one token of the model, by the table read from its config. */
export function flopsPerToken(ctx: Ctx, phase: string, context: number): number | null {
  const m = modelOf(ctx); if (!m || !["decode", "prefill"].includes(phase)) return null;
  const sum = (t: Record<string, any[]>) => Object.values(t).reduce((s, r) => s + at(r[0], ctx.data.lengths, context), 0);
  return m.passes * m.layers.reduce((s: number, t: number) => s + sum(m.types[t][phase]), 0) + sum(m.head[phase]);
}
/** The run on screen, unless it is still the previous model's. */
export function current(ctx: Ctx) {
  const want = ctx.run && flopsPerToken(ctx, ctx.run.phase, ctx.workload.context), got = mxu(ctx.run)?.flops_per_step;
  return ctx.run && ctx.run.phase === ctx.workload.phase && want && got && Math.abs(want * ctx.run.tokens_per_step / got - 1) < .06 ? ctx.run : null;
}
/** Array FLOPs for each byte HBM can deliver, in each format the run used. */
export function balances(ctx: Ctx): Array<{ k: number; of: string }> {
  const run = ctx.run, BW = run?.boundaries.find((b) => b.name === "hbm")?.bandwidth_bytes_per_s, m = current(ctx) && modelOf(ctx); if (!run || !BW) return [];
  // The engine counts a fused attention's few element operations with its products, so attention is what the products with weights leave.
  const sum = (t: Record<string, any[]>) => Object.entries(t).reduce((q, [k, r]) => q + (["attention", "indexer_scores"].includes(k) ? 0 : at(r[0], ctx.data.lengths, ctx.workload.context)), 0);
  const heads = m ? (mxu(run)?.flops_per_step ?? 0) - run.tokens_per_step * (m.passes * m.layers.reduce((s: number, t: number) => s + sum(m.types[t][run.phase]), 0) + sum(m.head[run.phase])) : 0;
  return arrayPeaks(mxu(run), heads).map((x: any) => ({ k: x.p / BW, of: x.of }));
}
const n0 = (x: number) => Math.round(x).toLocaleString();
/** The operation's matrices in words. rows: [flops per token, m, n, k, count, holds weights], for one sequence. */
function shape(r: any[], ctx: Ctx, phase: string) {
  const B = ctx.workload.batch, g = (i: number) => at(r[i], ctx.data.lengths, ctx.workload.context), count = g(4);
  if (!r[5]) return `${n0(count * B)} × (${n0(g(1))} × ${n0(g(3))} · ${n0(g(3))} × ${n0(g(2))})`;
  return count > 1 && phase === "decode" ? `${n0(count)} of ${n0(g(3))} × ${n0(g(2))} per token` : `${n0(g(1) * B)} × ${n0(g(3))} · ${n0(g(3))} × ${n0(g(2))}`;
}

export interface LayerOp { name: string; time: number; energy: number; bound: string; rows: Array<[string, string]>; hbm: number }
function layerOps(ctx: Ctx, run: PointResult, layer: number): LayerOp[] {
  const m = modelOf(ctx), found = run.operations.layers.find((l) => l.layer === layer); if (!found) return [];
  const table = m?.types[m.layers[layer]]?.[run.phase] ?? {}, rows = new Map<string, OpRow>(run.operations.by_name.map((r) => [r.name, r])), out: LayerOp[] = [];
  for (const [name, us, b] of found.ops) {
    const r = rows.get(name.replace(/\d+/g, "#")), t = table[tableName(name)], split = /\.rest$/.test(name);
    if (split && out.length) { const p = out.find((x) => tableName(x.name) === tableName(name)); if (p) { p.time += us * 1e-6; if (r) { p.energy += r.energy_j / r.count; p.hbm += r.hbm_bytes / r.count; } continue; } }
    out.push({ name, time: us * 1e-6, bound: b, energy: r ? r.energy_j / r.count : 0, hbm: r ? r.hbm_bytes / r.count : 0, rows: [] });
    if (t) out[out.length - 1].rows = [["Shape", shape(t, ctx, run.phase)], ["Matrix FLOPs", si(at(t[0], ctx.data.lengths, ctx.workload.context) * run.tokens_per_step, "FLOP")]];
  }
  for (const x of out) { if (!x.rows.length) x.rows.push(["Work", rows.get(x.name.replace(/\d+/g, "#"))?.kind === "gather" ? "a read, no arithmetic" : "element by element"]); x.rows.push(["HBM traffic", si(x.hbm, "B")], ["Time", secs(x.time)], ["Energy", joules(x.energy)], ["Waits on", bound(x.bound)[1]]); }
  return out;
}

export const chosenLayer = (ctx: Ctx, o: Opt) => Math.min(o.layer, (modelOf(ctx)?.layers.length ?? 1) - 1);
export function layerState(ctx: Ctx, o: Opt) {
  const run = current(ctx), sel = chosenLayer(ctx, o), ops = run ? layerOps(ctx, run, sel) : [];
  return { run, sel, ops, op: ops.find((x) => x.name === o.op) ?? [...ops].sort((a, b) => b.time - a.time)[0] };
}

const linear = (v: number[], x: number[], s: number) => v[0] + ((v[1] - v[0]) * (s - x[0])) / (x[1] - x[0]);
export function trainingState(ctx: Ctx, o: Opt) {
  const m = modelOf(ctx), { fwd, bwd, refused } = passes(ctx, o), f = fwd?.ok ? fwd : null, b = bwd?.ok ? bwd : null; if (!m || !f) return { refused, f, b, scene: null };
  const n = m.layers.length, turn = f.summary.step_time_s, total = turn + (b?.summary.step_time_s ?? 0), rows: any[] = [], ends: Record<number, number> = {}, frees: Record<number, number> = {};
  const lay = (run: PointResult, pass: string, start: number, end: Record<number, number>) => { let t = start; for (const l of run.operations.layers) { const inside = l.layer >= 0 && l.layer < n, long = [...l.ops].sort((x, y) => y[1] - x[1])[0]; rows.push({ pass, t0: t, t1: t + l.time_s, row: inside ? l.layer : l.layer < 0 && pass === "forward" ? -1 : n, title: inside ? `Layer ${l.layer}` : l.layer < 0 && pass === "forward" ? "Embedding" : pass === "forward" ? "Final norm and output head" : l.layer < 0 ? "Loss" : "Output head and embedding", rows: [["Time", secs(l.time_s)], ["Energy", joules(l.energy_j)], ["HBM traffic", si(l.hbm_bytes, "B")], ["Longest operation", words(long[0])], ["It waits on", bound(long[2])[1]]] }); t += l.time_s; end[inside ? l.layer : l.layer < 0 ? -1 : n] = t; } };
  lay(f, "forward", 0, ends); if (b) lay(b, "backward", turn, frees);
  const kept: any[] = [], sv = m.saved; let peak = 0;
  if (sv) { const L = ctx.data.saved_lengths, per = (i: number) => o.batch * linear(sv.layers.map((r: number[]) => r[r.length > 1 ? i : 0]), L, o.tokens); for (let i = 0; i < n; i++) kept.push({ title: `layer ${i}`, bytes: per(i), t0: ends[i] ?? 0, t1: frees[i] ?? total }); kept.push({ title: "the output head", head: true, bytes: o.batch * linear(sv.rest, L, o.tokens), t0: ends[n] ?? turn, t1: frees[n] ?? total }); peak = kept.reduce((s, k) => s + k.bytes, 0); }
  return { refused, f, b, scene: { n, turn, total, rows, kept, peak, back: !!b } };
}

/** Muon on one m by n matrix (m is the shorter side), 5 Newton-Schulz iterations. */
export const muonFlops = (m: number, n: number) => 5 * (4 * m * m * n + 2 * m ** 3);
export const muonBreakEven = (m: number, n: number) => (10 / 3) * m * (1 + m / (2 * n));
export function matrix(ctx: Ctx) { const m = modelOf(ctx); if (!m) return null; for (const t of m.types) { const r = t.decode["mlp.down"] ?? t.decode["experts.down"] ?? t.decode["moe.shared.down"]; if (r) return { m: Math.min(r[2], r[3]), n: Math.max(r[2], r[3]), name: t.decode["mlp.down"] ? "feed-forward down matrix" : "expert down matrix" }; } return null; }


// ---- the drawing
const few = (v: number) => String(Number(v.toFixed(2)));
const tone = (b: string) => laneOf(b)?.[2] ?? "var(--ink-3)", place = (b: string) => laneOf(b)?.[1] ?? "order and latency", cap = (t: string) => t[0].toUpperCase() + t.slice(1);
/** One operation of one layer, with the parts the engine prices apart (experts used by one token and by several) added up. */
function whole(run: PointResult, op: string) {
  const rows = run.operations.by_name.filter((r) => tableName(r.name) === tableName(op) && r.count); if (!rows.length) return null; const sum = (f: (r: OpRow) => number) => rows.reduce((a, r) => a + f(r) / r.count, 0);
  return { flops: sum((r) => r.flops ?? 0), bytes: sum((r) => r.hbm_bytes), arrays: sum((r) => r.terms_s?.["compute:mxu"] ?? 0) };
}
export interface Folding { k: number; n: number; m: number; copies: number; cols: number; down: number; across: number; folds: number; each: number; load: number; cycles: number; arrays: number; hz: number; seconds: number; engine: number; label: string }
/** A product cut into tiles of one array: the operand that stays put is loaded tile by tile, and every tile works for as many cycles as there are rows to stream, or as its successor takes to load. */
export function folding(ctx: Ctx, run: PointResult, layer: number, op: string): Folding | null {
  const m = modelOf(ctx), r = m?.types[m.layers[layer]]?.[run.phase]?.[tableName(op)], u = mxu(run), row = whole(run, op); if (!r || !u?.peak_flops_per_s || !row || run.phase !== "decode") return null;
  const g = (i: number) => at(r[i], ctx.data.lengths, ctx.workload.context) as number, B = ctx.workload.batch, A = Number(ctx.get("compute.arrays.count", 8)), rows = Number(ctx.get("compute.arrays.weight_load.rows_per_cycle", 32)), held = !!r[5], cols = held ? 64 : 32, many = held && g(4) > 1, used = g(4) * B, copies = held ? (many ? Math.max(1, Math.min(used, Math.round(row.bytes / (g(3) * g(2))))) : 1) : used, M = held ? (many ? used / copies : g(1) * B) : g(1), tiles = (k: number, n: number) => Math.ceil(k / 64) * Math.ceil(n / cols);
  const folds = copies * (tiles(g(3), g(2)) + (held ? 0 : tiles(g(2), g(3)))), load = 64 / rows, each = Math.max(M, load), hz = u.peak_flops_per_s / (A * 64 * 64 * 2), cycles = (folds / A) * each;
  return { k: g(3), n: g(2), m: M, copies, cols, down: Math.ceil(g(3) / 64), across: Math.ceil(g(2) / cols), folds, each, load, cycles, arrays: A, hz, seconds: cycles / hz, engine: row.arrays, label: held ? "weights" : "keys" };
}

function LayerStrip({ run, sel, set, w, h }: { run: PointResult; sel: number; set: (p: Opt) => void; w: number; h: number }): ReactElement {
  const ls = run.operations.layers.filter((l) => l.layer >= 0 && l.layer < 10000), top = Math.max(...ls.map((l) => l.time_s)) * 1e3 * 1.02, b = { x: 40, y: 26, w: w - 46, h: h - 62 }, Y = lin(0, top, b.y + b.h, b.y), bw = b.w / ls.length, used = LANES.filter(([k]) => ls.some((l) => l.ops.some(([, us, q]) => q.startsWith(k) && us * 1e-6 > 0.01 * l.time_s)));
  return <g><Key x={b.x} y={12} gap={8} items={used.map(([, n, c]) => [c, n, "box"])} /><Axes b={b} X={(v) => b.x + (v + 0.5) * bw} Y={Y} xt={ls.filter((_, i) => i % Math.max(1, Math.round(ls.length / 9)) === 0).map((l) => [l.layer, String(l.layer)])} yt={ticks(top, 3)} xl="layer" yl="ms" />
    {ls.map((l, i) => { const by = new Map<string, number>(); for (const [, us, q] of l.ops) { const c = tone(q); by.set(c, (by.get(c) ?? 0) + us * 1e-3); } let y = 0; return <g key={l.layer} style={{ cursor: "pointer" }} onClick={() => set({ layer: i, op: "" })}><title>{`Layer ${l.layer}: ${secs(l.time_s)}, ${joules(l.energy_j)}`}</title>{[...by].map(([c, v]) => { const a = y; y += v; return <rect key={c} x={b.x + i * bw + 1} y={Y(y)} width={Math.max(1, bw - 2)} height={Math.max(0, Y(a) - Y(y))} fill={c} opacity={i === sel ? 1 : 0.5} />; })}{i === sel && <rect x={b.x + i * bw} y={Y(y) - 1.5} width={bw} height={b.y + b.h - Y(y) + 1.5} fill="none" stroke="var(--ink)" strokeWidth={1.4} />}</g>; })}</g>;
}

/** The stationary operand to scale, cut into tiles, shaded by the array that holds each. */
function Tiles({ f, w, h }: { f: Folding; w: number; h: number }): ReactElement {
  const thin = f.k * ((w - 60) / f.n) < 40, n = thin ? Math.min(f.n, 2 ** Math.floor(Math.log2((f.k * (w - 60)) / 40))) : f.n, k = Math.min((w - 60) / n, (h - 64) / f.k), W = Math.max(3, n * k), H = Math.max(3, f.k * k), x = 48, y = 34, tw = f.cols * k, th = 64 * k, fine = Math.min(tw, th) >= 2.4, bar = [64, 128, 256, 512, 1024, 2048, 4096, 8192].reduce((a, v) => (v * k <= 80 ? v : a), 64), Z = 74, big = w - x - W > Z + 40;
  const across = Math.ceil(n / f.cols), cells: ReactElement[] = []; if (fine) for (let i = 0; i < across; i++) if (i % f.arrays === 0) cells.push(<rect key={i} x={x + i * tw} y={y} width={tw} height={H} fill="var(--s1)" opacity={0.75} />);
  return <g><rect x={x} y={y} width={W} height={H} fill="var(--shell)" stroke="var(--ink-2)" />{cells}{fine && Array.from({ length: across - 1 }, (_, i) => <path key={i} d={`M${x + (i + 1) * tw} ${y}v${H}`} stroke="var(--ink-3)" strokeWidth={0.4} />)}{fine && Array.from({ length: f.down - 1 }, (_, i) => <path key={i} d={`M${x} ${y + (i + 1) * th}h${W}`} stroke="var(--ink-3)" strokeWidth={0.4} />)}
    <Dim x1={x} y1={y - 9} x2={x + W} y2={y - 9} text={n < f.n ? `${n.toLocaleString("en-US")} of N = ${f.n.toLocaleString("en-US")}` : `N = ${f.n.toLocaleString("en-US")}`} />{H > 30 ? <><Dim x1={x - 9} y1={y} x2={x - 9} y2={y + H} text="" /><g transform={`translate(${x - 17} ${y + H / 2}) rotate(-90)`}><text textAnchor="middle">{`K = ${f.k.toLocaleString("en-US")}`}</text></g></> : <text x={x - 8} y={y + H / 2 + 4} textAnchor="end">{`K ${f.k}`}</text>}
    <path d={`M${x} ${y + H + 14}h${bar * k}m0 -4v8m${-bar * k} 0v-8`} stroke="var(--ink)" fill="none" /><text x={x + bar * k + 7} y={y + H + 18}>{`${bar.toLocaleString("en-US")} values`}</text>
    {big && <g transform={`translate(${w - Z - 4} ${y})`}><rect width={Z * (f.cols / 64)} height={Z} fill="var(--s1)" opacity={0.75} />{Array.from({ length: 8 }, (_, i) => <path key={i} d={`M0 ${(i * Z) / 8}H${Z * (f.cols / 64)}`} stroke="var(--bg)" strokeWidth={0.6} />)}<text y={Z + 14}>{`one tile, 64 × ${f.cols}`}</text></g>}</g>;
}
/** Two tiles in a row on one array: loading the next while the present one works. */
function Fold({ f, w, h }: { f: Folding; w: number; h: number }): ReactElement {
  const x0 = 58, T = f.load + 2 * f.each, X = lin(0, T, x0, w - 10), lane = (y: number, name: string, bars: Array<[number, number, string, string]>) => <g><text x={x0 - 8} y={y + 15} textAnchor="end">{name}</text><path d={`M${x0} ${y + 24}H${w - 10}`} stroke="var(--rule)" />{bars.map(([a, b, c, t], i) => <g key={i}><rect x={X(a)} y={y + 3} width={Math.max(1, X(b) - X(a) - 1)} height={18} fill={c} opacity={0.8} />{X(b) - X(a) > t.length * 6 && <text x={(X(a) + X(b)) / 2} y={y + 16} textAnchor="middle" fill="var(--ink)">{t}</text>}</g>)}</g>, idle = f.each - f.m, st = step(T, 5);
  return <g>{lane(16, "load", [[0, f.load, "var(--s4)", `${f.load}`], [f.each, f.each + f.load, "var(--s4)", `${f.load}`]])}{lane(44, "work", [[f.load, f.load + f.m, "var(--s1)", `${few(f.m)} rows`], [f.load + f.each, f.load + f.each + f.m, "var(--s1)", `${few(f.m)} rows`]])}
    {idle > 0 && [0, 1].map((i) => <rect key={i} x={X(f.load + i * f.each + f.m)} y={47} width={X(idle) - X(0)} height={18} fill="none" stroke="var(--danger)" strokeDasharray="3 2" />)}
    <path d={`M${x0} 12V72H${w - 10}`} stroke="var(--ink-3)" fill="none" />{Array.from({ length: Math.floor(T / st) + 1 }, (_, i) => i * st).map((v) => <g key={v}><path d={`M${X(v)} 72v4`} stroke="var(--ink-3)" /><text x={X(v)} y={88} textAnchor="middle" fill="var(--ink-3)">{v}</text></g>)}<text x={w - 10} y={102} textAnchor="end">cycles</text>
    {([["Tiles", f.folds.toLocaleString("en-US")], ["Cycles a tile", `max(${few(f.m)}, ${f.load}) = ${few(f.each)}`], [`On ${f.arrays} arrays at ${(f.hz / 1e6).toFixed(0)} MHz`, secs(f.seconds)], ["Engine's array time", secs(f.engine)]] as Array<[string, string]>).map(([a, v], i) => <g key={a} transform={`translate(0 ${126 + i * 18})`}><text>{a}</text><text x={w - 10} textAnchor="end" fill="var(--ink)">{v}</text></g>)}<text y={h - 4} /></g>;
}

function Layers({ ctx, o, set }: { ctx: Ctx; o: Opt; set: (p: Opt) => void }) {
  const m = modelOf(ctx), { run, sel, ops, op } = layerState(ctx, o); if (!run || !op) return <p className="text-[12px] text-ink-3">Waiting for a run of this model. Its structure is in the step Model, layer by layer.</p>;
  const all = ops.reduce((a, x) => a + x.time, 0), prod = ops.filter((x) => x.rows.some(([k]) => k === "Matrix FLOPs")), rest = ops.filter((x) => !prod.includes(x)), f = folding(ctx, run, sel, op.name), F = flopsPerToken(ctx, run.phase, ctx.workload.context), hbm = run.boundaries.find((b) => b.name === "hbm"), B = (hbm?.bytes_per_step ?? 0) / run.tokens_per_step, own = balances(ctx);
  const nb = (t: string) => t.replace(/ /g, "\u00a0"), line = (x: LayerOp) => { const fl = whole(run, x.name)?.flops ?? 0; return [<button key="b" type="button" onClick={() => set({ op: x.name })} aria-pressed={x === op} className="text-left whitespace-nowrap underline-offset-2 hover:underline">{cap(words(x.name))}</button>, <span key="s" className="font-sans whitespace-nowrap">{(x.rows.find(([k]) => k === "Shape")?.[1] ?? "").replace(/ × ([\d,]+) · \1 × /, " × $1 × ")}</span>, nb(si(fl, "")), nb(si(x.hbm, "B")), x.hbm ? (fl / x.hbm).toFixed(fl / x.hbm < 10 ? 1 : 0) : "none", nb(secs(x.time)), <span key="w" className="inline-flex items-center gap-1.5 whitespace-nowrap"><i className="h-2 w-2 rounded-[2px]" style={{ background: tone(x.bound) }} />{place(x.bound).replace("SRAM at the arrays", "Local SRAM")}</span>]; };
  return <>
    <Fig title="Time of every layer, by the resource its operations wait on" right={`${m.layers.length} layers`} caption="Choose a layer here or with the slider."><Sized label="Time of every layer" height={170} draw={(w, h) => <LayerStrip run={run} sel={sel} set={set} w={w} h={h} />} /></Fig>
    <Fig title={`Layer ${sel}: its matrix products and what they ask of the chip`} right={secs(all)} caption={`Shapes are M × K × N for the whole batch: M rows streamed through a K × N operand that stays in the arrays. ${rest.length} element-wise operations take the other ${secs(rest.reduce((a, x) => a + x.time, 0))}. FLOP count two for each multiply-add.`}><Table head={["Operation", "M × K × N", "FLOP", "HBM", "FLOP/B", "Time", "Waits on"]} on={prod.indexOf(op)} rows={prod.map(line)} /></Fig>
    {f && <div className="grid grid-cols-2 gap-3 @max-[600px]:grid-cols-1"><Fig title={`${cap(words(op.name))}: the ${f.label} in tiles, to scale`} caption={`${f.copies > 1 ? `One of ${f.copies.toLocaleString("en-US")} ${f.label === "keys" ? "such operands" : "experts the batch uses"}. ` : ""}Each tile fills one array. Blue tiles are array 0's when tiles are dealt out by column.`}><Sized label="The stationary operand cut into tiles" height={(w) => Math.max(120, Math.min(250, 64 + Math.max(f.k * Math.min((w - 60) / f.n, 186 / f.k), f.k * ((w - 60) / f.n) < 40 ? 80 : 0)))} draw={(w, h) => <Tiles f={f} w={w} h={h} />} /></Fig>
      <Fig title="Two tiles on one array" caption={`${f.each > f.m ? `The array works through ${few(f.m)} rows before the next tile has loaded, so it waits ${few(f.each - f.m)} of every ${few(f.each)} cycles. ` : "Loading hides behind the work. "}${f.engine > 1.5 * f.seconds ? `The engine's plan takes ${(f.engine / f.seconds).toFixed(1)} times the tiling's own cycles.` : "Fill and drain make up the difference to the engine."}`}><Sized label="Loading and working on one array" height={190} draw={(w, h) => <Fold f={f} w={w} h={h} />} /></Fig></div>}
    <div className={CARD}><h3 className="mb-1 text-[12px] font-medium text-ink">What the model asks and what chips offer</h3><Table head={["", "Arithmetic", "HBM", "FLOP per byte"]} on={0} rows={[[`${m.label}, one token`, F ? si(F, "FLOP") : "", si(B, "B"), F && B ? (F / B).toFixed(1) : ""], ["This chip", si(mxu(run)?.peak_flops_per_s, "FLOP/s"), si(hbm?.bandwidth_bytes_per_s, "B/s"), own.map((x) => x.k.toFixed(1)).join(" and ")], ["NVIDIA A100, bf16", "312 TFLOP/s", "2.04 TB/s", "153"], ["Google Ironwood, FP8", "4,614 TFLOP/s", "7.4 TB/s", "624"]]} />
      <p className="mt-1.5 text-[11px] leading-[1.45] text-ink-3">{`A chip with more FLOP per byte than the model waits on memory, and one with less waits on its arrays. ${ctx.workload.batch} sequences share each read of the weights. The attention cache is not shared.`}</p></div>
  </>;
}

const SHORT: Record<string, string> = { gqa: "GQA", mla: "MLA", dsa: "DSA", gdn: "Gated DeltaNet", kda: "KDA", mamba2: "Mamba-2" };
function Mixers({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const S = ctx.data.mixer_lengths as number[], i = Number(o.length), all = Object.entries<any>(ctx.data.mixers), g = (v: any, j: number) => (Array.isArray(v) ? v[j] : v) as number, own = balances(ctx), lines: Array<[number, string]> = [...own.map((x: any): [number, string] => [x.k, `this chip ${x.k.toFixed(1)}`]), [153, "A100 153"]], cols = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s7)"];
  return <><Fig title="Arithmetic against memory traffic, one token in one layer" caption={`Each line runs from 1k to 128k tokens of context and the dot is ${S[i].toLocaleString("en-US")}. A mixer above a chip's dashed line waits on arithmetic there, and one below it waits on memory.`}><Sized label="FLOPs against bytes for each token mixer" height={300} draw={(w, h) => { const b = { x: 46, y: 28, w: w - 100, h: h - 66 }, X = log(6e5, 4e8, b.x, b.x + b.w), Y = log(1e7, 1.2e10, b.y + b.h, b.y); return <g><Axes b={b} X={X} Y={Y} xt={[[1e6, "1 MB"], [1e7, "10 MB"], [1e8, "100 MB"]]} yt={[[1e7, "10M"], [1e8, "100M"], [1e9, "1G"], [1e10, "10G"]]} xl="cache or state read and written" yl="FLOP" /><clipPath id="mix"><rect x={b.x} y={b.y} width={b.w} height={b.h} /></clipPath><g clipPath="url(#mix)">{lines.map(([k]) => <path key={k} d={`M${X(1e5)} ${Y(1e5 * k)}L${X(1e9)} ${Y(1e9 * k)}`} stroke="var(--ink-3)" strokeDasharray="4 3" />)}{all.map(([k, v], c) => <path key={k} d={S.map((_, j) => `${j ? "L" : "M"}${X(g(v.context_bytes, j)).toFixed(1)} ${Y(g(v.flops, j)).toFixed(1)}`).join("")} stroke={cols[c]} strokeWidth={1.8} fill="none" />)}</g>{lines.map(([k, t]) => { const y = Y(4e8 * k), out = y < b.y; return <text key={k} x={out ? X((1.2e10 / k)) - 4 : b.x + b.w + 4} y={out ? b.y - 5 : y + 4} textAnchor={out ? "end" : "start"} fill="var(--ink-3)">{t.replace("this chip ", "chip ")}</text>; })}{all.map(([k, v], c) => <circle key={k} cx={X(g(v.context_bytes, i))} cy={Y(g(v.flops, i))} r={4.5} fill={cols[c]} stroke="var(--bg)" />)}</g>; }} /></Fig>
    <Fig title={`The same mixers at ${S[i].toLocaleString("en-US")} tokens`} caption="Each mixer replaces the attention of Qwen3.5-2B at equal parameters. This counts cost and says nothing about how well a model would learn. The last two columns are modelled decodes of the whole model at 16 sequences, at the stored context nearest the slider: 4,096 or 32,768 tokens. This chip is the file the page opens on."><Table head={["Mixer", "Cache or state", "Matrix FLOP", "Element FLOP", "FLOP/B", "This chip", "A100"]} rows={all.map(([k, v], c) => [<span key={k} className="inline-flex items-center gap-1.5"><i className="h-2 w-2 rounded-[2px]" style={{ background: cols[c] }} />{SHORT[k]}</span>, si(g(v.context_bytes, i), "B"), si(g(v.flops, i), ""), si(g(v.elements, i), ""), (g(v.flops, i) / g(v.context_bytes, i)).toFixed(1), ...["realistic", "a100"].map((c) => `${ctx.data.mixer_runs[k][c][S[i] <= 8192 ? 0 : 1].toLocaleString("en-US")} tok/s`)])} /></Fig></>;
}

function Training({ ctx, o }: { ctx: Ctx; o: Opt }) {
  if (o.whose === "a100") { const rows = ctx.data.a100_steps as any[], opt = o.optimizer as string, top = Math.max(...rows.map((r) => r.forward[0] + r.backward[0] + r[opt][0])) * 1.06; return <Fig title="One training step on an A100: measured, and predicted before the run" caption="Upper bar measured, lower bar predicted. GPU kernel time on one A100-SXM4-80GB, eager PyTorch 2.14, bf16, gaps between kernels left out."><Sized label="Measured and predicted training steps" height={rows.length * 42 + 30} draw={(w) => { const x0 = 150, X = lin(0, top, x0, w - 60), parts: Array<[string, string]> = [["forward", "var(--s1)"], ["backward", "var(--s7)"], [opt, "var(--s2)"]]; return <g><Key x={x0} y={12} items={[["var(--s1)", "forward", "box"], ["var(--s7)", "backward", "box"], ["var(--s2)", opt === "muon" ? "Muon, 5 iterations" : "AdamW", "box"]]} />{rows.map((r, i) => <g key={i} transform={`translate(0 ${26 + i * 42})`}><text x={x0 - 8} y={12} textAnchor="end" fill="var(--ink)">{r.name}</text><text x={x0 - 8} y={26} textAnchor="end" fill="var(--ink-3)">{`${r.batch} × ${r.tokens.toLocaleString("en-US")} tokens`}</text>{[0, 1].map((q) => { let t = 0; return <g key={q}>{parts.map(([k, c]) => { const a = t; t += r[k][q]; return <rect key={k} x={X(a)} y={2 + q * 14} width={X(a + r[k][q]) - X(a)} height={11} fill={c} opacity={q ? 0.4 : 0.9} />; })}<text x={X(t) + 5} y={12 + q * 14}>{`${t.toFixed(0)} ms`}</text></g>; })}</g>)}</g>; }} /></Fig>; }
  const t = trainingState(ctx, o), s = t.scene; if (!s) return <p className="text-[12px] text-ink-3">{t.refused ? `The engine refused this step: ${t.refused}` : "The engine is working out the forward pass."}</p>;
  return <Fig title="One training step: the layers in time, and the activations kept for the backward pass" right={`${o.batch} × ${Number(o.tokens).toLocaleString("en-US")} tokens`} caption={`Forward takes ${secs(s.turn)}${s.back ? ` and backward ${secs(s.total - s.turn)}` : "; the backward pass is still running"}. Every layer's inputs stay in memory until its own backward pass, so the filled area rises through the forward pass and falls through the backward one.${s.peak ? ` It peaks at ${si(s.peak, "B")}.` : ""} The optimizer is not in this run.`}><Sized label="Layers and kept activations against time" height={330} draw={(w) => {
    const x0 = 52, X = lin(0, s.total, x0, w - 10), H = 170, n = s.n + 2, Y = (r: number) => 24 + ((r + 1) * H) / n, my = 224, mh = 66, top = Math.max(s.peak, 1), M = lin(0, top, my + mh, my), ev = s.kept.flatMap((k: any) => [[k.t0, k.bytes], [k.t1, -k.bytes]] as Array<[number, number]>).sort((a: any, b: any) => a[0] - b[0]); let have = 0; const pts: string[] = [`M${X(0)} ${M(0)}`]; for (const [at0, d] of ev) { pts.push(`L${X(at0).toFixed(1)} ${M(have).toFixed(1)}`); have += d; pts.push(`L${X(at0).toFixed(1)} ${M(have).toFixed(1)}`); } pts.push(`L${X(s.total)} ${M(0)}Z`); const unit = s.total > 1 ? 1 : 1e3, st = step(s.total * unit, 5);
    return <g><Key x={x0} y={12} items={[["var(--s1)", "forward", "box"], ["var(--s7)", "backward", "box"], ["var(--s3)", "activations kept", "box"]]} />{s.rows.map((r: any, i: number) => <rect key={i} x={X(r.t0)} y={Y(r.row)} width={Math.max(0.8, X(r.t1) - X(r.t0))} height={Math.max(1.5, H / n - 0.8)} fill={r.pass === "forward" ? "var(--s1)" : "var(--s7)"}><title>{`${r.title}, ${r.pass}: ${secs(r.t1 - r.t0)}`}</title></rect>)}<text x={x0 - 7} y={Y(0) + 8} textAnchor="end">layer 0</text><text x={x0 - 7} y={Y(s.n - 1) + 4} textAnchor="end">{`layer ${s.n - 1}`}</text><path d={`M${x0} 22V${my + mh}H${w - 10}`} stroke="var(--ink-3)" fill="none" />{s.peak > 0 && <><path d={pts.join("")} fill="var(--s3)" opacity={0.6} /><text x={x0 - 7} y={my + 6} textAnchor="end">{si(s.peak, "B")}</text><text x={x0 - 7} y={my + mh + 3} textAnchor="end">0</text></>}<path d={`M${X(s.turn)} 22V${my + mh}`} stroke="var(--ink)" strokeDasharray="4 3" />{Array.from({ length: Math.floor((s.total * unit) / st) + 1 }, (_, i) => i * st).map((v) => <text key={v} x={X(v / unit)} y={my + mh + 16} textAnchor="middle" fill="var(--ink-3)">{Number(v.toPrecision(3)).toLocaleString("en-US")}</text>)}<text x={w - 10} y={my + mh + 31} textAnchor="end">{unit === 1 ? "s" : "ms"}</text></g>; }} /></Fig>;
}

export function ModelSheet({ ctx, o, set }: { ctx: Ctx; o: Opt; set: (p: Opt) => void }) {
  const m = modelOf(ctx), { run, op, sel } = layerState(ctx, o), f = run && op ? folding(ctx, run, sel, op.name) : null, x = matrix(ctx);
  const say = o.show === "mixers" ? "A chip's FLOP per byte decides which token mixer keeps its arrays busy." : o.show === "train" && o.whose === "chip" ? "A training step runs every layer forward, then backward, and keeps each layer's inputs in between." : o.show === "train" ? (x ? `Muon on one ${x.name} costs as much as the forward and backward passes of ${Math.round(muonBreakEven(x.m, x.n)).toLocaleString("en-US")} tokens.` : "A training step runs every layer twice and keeps each layer's inputs in between.") : run && op ? `${op.time >= Math.max(...layerState(ctx, o).ops.map((q) => q.time)) ? `Layer ${sel} spends longest on ${words(op.name)}` : `${cap(words(op.name))} in layer ${sel}`}: ${secs(op.time)}, set by ${place(op.bound).replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase())}.${f && f.each > f.m ? ` Its tiles load for ${f.load} cycles and work for ${few(f.m)}.` : ""}` : m ? `${m.label}: ${m.layers.length} layers.` : "This model is not bundled, so its operations are not drawn.";
  return <div className="flex flex-col gap-3 p-3"><p className="text-[14px] font-medium text-ink">{say}</p>{o.show === "mixers" || !m ? <Mixers ctx={ctx} o={o} /> : o.show === "train" ? <Training ctx={ctx} o={o} /> : <Layers ctx={ctx} o={o} set={set} />}</div>;
}
