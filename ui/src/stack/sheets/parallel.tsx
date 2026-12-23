import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { type RackAnswer, type Shape, type Strategy, WIDTH, askRack, bytesText, chipOf, networkOf, pct, rackStep, refusal, si } from "../scenes/scale";
import { Axes, CARD, Dim, Fig, Key, Sized, Table, lin, log, step } from "./draft";

export type Mode = Strategy | "dp_tp" | "pp_tp";
export const MODES: Array<[Mode, string]> = [["tp", "Tensor: cut every matrix"], ["ep", "Expert: deal the experts out"], ["pp", "Pipeline: deal the layers out"], ["dp", "Data: copy the model"], ["dp_tp", "Data × tensor"], ["pp_tp", "Pipeline × tensor"]];
export const NETS: Array<[string, string]> = [["nvl72", "NVLink 5 class switches, 72"], ["dgx_h100_nvswitch", "NVLink 4 class switches, 8"], ["nv4_a100", "Four chips joined directly"]];
export const ALGOS: Array<[string, string]> = [["ring", "Ring"], ["tree", "Two trees"], ["switch", "In the switch"]];
export const SAYS: Record<Mode, string> = {
  tp: "Tensor parallel cuts the inner side of every matrix, so each chip needs the whole hidden vector in and makes only its part of the sum. Matrices that widen are cut by column and matrices that narrow by row, and one all-reduce after attention and one after the MLP adds the parts up.",
  ep: "Expert parallel gives each chip its own requests and its own experts. Each token's vector goes to the chips that hold its experts and comes back: two all-to-alls a layer.",
  pp: "A pipeline gives each chip a run of layers. A batch passes its hidden vectors to the next chip once a stage. It raises total speed, but one token is no faster.",
  dp: "Data parallel copies the whole model to every chip. Serving needs no collective. Training sums the gradients of every weight once a step.",
  dp_tp: "Each group of chips cuts the model by tensor, and the groups are copies that serve different requests.",
  pp_tp: "Each stage of the pipeline is a group of chips that cuts its layers by tensor.",
};
export const shapeOf = (ctx: Ctx): Shape | undefined => ctx.all.parallel?.models?.[ctx.workload.model]?.shape;
export const s3 = (x: number) => si(x, "s");

export interface Setup { model: any; shape: Shape | null; mode: Mode; n: number; groups: number; cut: number; topology: string; algo: string; latency: "a100" | "gb200"; refused: string | null }
export function setup(ctx: Ctx, o: Opt): Setup {
  const model = ctx.data?.models?.[ctx.workload.model], shape: Shape | null = model?.shape ?? null, mode = o.mode as Mode, n = Number(o.n), cut = mode === "tp" ? n : mode.endsWith("_tp") ? Math.max(1, Math.min(Number(o.cut), n / 2)) : 1, topology = o.topology, algo = topology === "nv4_a100" && o.algo === "switch" ? "ring" : o.algo;
  let refused: string | null = null; const cap = ctx.all.collectives?.domains?.[topology]?.gpus ?? 72;
  if (n > cap && topology === "nv4_a100") refused = "This board holds four chips.";
  else if (n > cap && n % cap) refused = `${n} chips do not fill whole groups of ${cap}.`;
  else if (shape) refused = mode.endsWith("_tp") ? refusal(shape, "tp", cut) ?? (mode === "pp_tp" ? refusal(shape, "pp", n / cut) : null) : refusal(shape, mode as Strategy, n);
  return { model, shape, mode, n, cut, groups: n / cut, topology, algo, latency: o.latency, refused };
}
export interface Priced { compute: number; comm: number; bubble: number; step: number; tokens_per_s: number; efficiency: number; bytes: number; ops: RackAnswer["ops"]; one: RackAnswer | null; grad: number }
/** Gradient bytes the chips sum, recovered from the engine's own backward-pass answer. */
const gradient = (net: any, n: number, algo: string, other: number) => (net && n > 1 ? Math.max(0, (net.bytes_per_step - other) / (algo === "switch" ? 1 : (2 * (n - 1)) / n)) : 0);
export function price(ctx: Ctx, q: Setup, n = q.n, cut = q.cut, grad = 0): Priced | null {
  const K = networkOf(ctx), one = chipOf(ctx, shapeOf(ctx)); if (!K?.terms || !q.shape || !one) return null; const net = { topology: q.topology, latency: q.latency };
  try {
    if (!q.mode.endsWith("_tp")) { const r = rackStep(K, q.shape, one, n, q.mode as Strategy, q.algo, net, WIDTH, grad); return { compute: r.compute, comm: r.comm, bubble: r.bubble, step: r.step, tokens_per_s: r.tokens_per_s, efficiency: r.efficiency, bytes: r.parts.reduce((s, p) => s + p.bytes, 0), ops: r.ops, one: r, grad }; }
    const groups = n / cut, t = rackStep(K, q.shape, one, cut, "tp", q.algo, net, WIDTH), p = q.mode === "pp_tp" ? rackStep(K, q.shape, one, groups, "pp", q.algo, net, WIDTH) : null, comm = t.comm + (p?.comm ?? 0), bubble = p && one.phase.startsWith("train") ? ((groups - 1) / groups) * t.compute : 0, step = t.compute + comm + bubble, tok = (one.tokens * groups) / step;
    return { compute: t.compute, comm, bubble, step, tokens_per_s: tok, efficiency: (tok * one.step) / (n * one.tokens), bytes: [t, p].reduce((s, r) => s + (r?.parts.reduce((a, b) => a + b.bytes, 0) ?? 0), 0), ops: [...t.ops, ...(p?.ops ?? [])], one: null, grad };
  } catch { return null; }
}
export const NAMES: Record<string, string> = { all_reduce: "all-reduce", all_to_all: "all-to-all", p2p: "send", reduce_scatter: "reduce-scatter", all_gather: "all-gather" };
/** The engine's own rack run for this chip, for the splits it prices. */
export const engine = (ctx: Ctx, q: Setup) => (chipOf(ctx, shapeOf(ctx)) && !q.refused && !q.mode.endsWith("_tp") && q.n > 1 ? askRack(ctx, { chips: q.n, strategy: q.mode, topology: q.topology, algorithm: q.algo }) : null);
export function full(ctx: Ctx, o: Opt) { const q = setup(ctx, o), ask = engine(ctx, q), training = ctx.run?.phase === "train_bwd" && (q.mode === "dp" || q.mode === "ep"), net = ask?.result?.ok ? ask.result.rack?.network[0] : null; const base = training ? price(ctx, q) : null, grad = training && net ? gradient(net, q.n, q.algo, base?.bytes ?? 0) : 0; return { q, ask, r: q.refused ? null : price(ctx, q, q.n, q.cut, grad), waiting: training && !net }; }
/** Stored simulations of each chip's real share. They ran on the 72-chip network with the switch adding. */
export const simulated = (ctx: Ctx, q: Setup) => (q.topology !== "nvl72" || (q.mode === "tp" && q.algo !== "switch") ? [] : ctx.data?.simulated ?? []).filter((r: any) => r.model === ctx.workload.model && r.strategy === q.mode && r.compute === "rank graph");
/** The share of a layer's time in its MLP or experts, from this chip's own run. */
const mlpShare = (ctx: Ctx) => { let a = 0, b = 0; for (const r of ctx.run?.operations.by_name ?? []) { if (/^(lm_head|sample|final_norm|embed)/.test(r.name)) continue; if (/^(expert|mlp|moe|router|post_attn|gate|up_proj|down_proj|act)/.test(r.name)) b += r.time_s; else a += r.time_s; } return a + b ? b / (a + b) : 0.5; };

/** Seconds of all-reduce in the tensor half of a pipeline of groups. */
function rackTp(ctx: Ctx, q: Setup): number | null { const one = chipOf(ctx, shapeOf(ctx)); if (!one || !q.shape) return null; try { return rackStep(networkOf(ctx), q.shape, one, q.cut, "tp", q.algo, { topology: q.topology, latency: q.latency }, WIDTH).comm; } catch { return null; } }

const TONE = { attention: "var(--s4)", mlp: "var(--s1)", net: "var(--s2)", idle: "var(--ink-3)" };
type Bar = [from: number, to: number, tone: string, text: string];
/** What each drawn chip does, in seconds: one layer, or for a pipeline three batches passing its first stages. */
function schedule(ctx: Ctx, q: Setup, r: Priced): { rows: Bar[][]; span: number; label: string; names: string[] } {
  const runs = q.shape!.runs, share = mlpShare(ctx), work = r.compute / runs, names = (n: number, f: (i: number) => string) => Array.from({ length: n }, (_, i) => f(i));
  if (q.mode === "pp") {
    const S = Math.min(q.n, 8), C = r.compute / q.n, hop = r.comm / q.n, T = C + hop, rows: Bar[][] = Array.from({ length: S }, () => []), shown = 6; for (let b = 0; b < shown; b++) for (let i = 0; i < S; i++) { const t = (b + i) * T; if (t + C > shown * T * 1.001) continue; rows[i].push([t, t + C, b === 0 ? TONE.mlp : TONE.idle, `batch ${b + 1}`], [t + C, t + T, TONE.net, ""]); }
    return { rows, span: shown * T, label: `. Each stage holds ${Number((runs / q.n).toFixed(1))} layers`, names: names(S, (i) => `stage ${i}`) };
  }
  const n = Math.min(q.mode.endsWith("_tp") ? q.n : q.n, 8), tp = q.cut > 1 ? rackTp(ctx, q) ?? 0 : 0, a = work * (1 - share), m = work * share, out: Bar[] = []; let t = 0; const add = (v: number, tone: string, text: string) => { if (v > 0) { out.push([t, t + v, tone, text]); t += v; } };
  if (q.mode === "ep") { const e = r.comm / (2 * runs); add(a, TONE.attention, "attention"); add(e, TONE.net, "all-to-all"); add(m, TONE.mlp, "experts"); add(e, TONE.net, "all-to-all"); }
  else { const e = tp / (2 * runs); add(a, TONE.attention, "attention"); add(e, TONE.net, "all-reduce"); add(m, TONE.mlp, "MLP"); add(e, TONE.net, "all-reduce"); }
  return { rows: Array.from({ length: n }, () => out), span: t, label: " into one layer", names: names(n, (i) => (q.mode.endsWith("_tp") && q.cut < q.n ? `group ${Math.floor(i / q.cut)}, chip ${i % q.cut}` : `chip ${i}`)) };
}

function SpaceTime({ ctx, q, r, w }: { ctx: Ctx; q: Setup; r: Priced; w: number }): ReactElement {
  const s = schedule(ctx, q, r), x0 = 92, x1 = w - 8, top = 24, rh = 20, X = lin(0, s.span, x0, x1), end = top + s.rows.length * rh, big = s.span > 5e-3, u = big ? 1e3 : 1e6, st = step(s.span * u, 5);
  const items: Array<[string, string, "box"]> = q.mode === "pp" ? [[TONE.mlp, "batch 1", "box"], [TONE.idle, "later batches", "box"], [TONE.net, "send to the next stage", "box"]] : [[TONE.attention, "attention", "box"], [TONE.mlp, q.shape!.experts ? "experts" : "MLP", "box"], ...(r.comm ? [[TONE.net, q.mode === "ep" ? "all-to-all" : "all-reduce", "box"] as [string, string, "box"]] : [])];
  return <g><Key x={x0} y={12} items={items} />
    {s.rows.map((row, i) => <g key={i}><text x={x0 - 8} y={top + i * rh + 14} textAnchor="end">{s.names[i]}</text>{row.map(([a, b, tone, text], k) => <g key={k}><rect x={X(a)} y={top + i * rh + 2} width={Math.max(0.8, X(b) - X(a) - 0.6)} height={rh - 4} fill={tone} opacity={tone === TONE.idle ? 0.35 : 0.85} />{q.mode === "pp" && text && X(b) - X(a) > 46 && <text x={(X(a) + X(b)) / 2} y={top + i * rh + 14} textAnchor="middle" fill={tone === TONE.idle ? "var(--ink)" : "#fff"}>{text}</text>}</g>)}</g>)}
    <path d={`M${x0} ${top}V${end}H${x1}`} stroke="var(--ink-3)" fill="none" />{Array.from({ length: Math.floor((s.span * u) / st) + 1 }, (_, i) => i * st).map((v) => <g key={v}><path d={`M${X(v / u)} ${end}v4`} stroke="var(--ink-3)" /><text x={Math.min(X(v / u), x1 - 10)} y={end + 16} textAnchor="middle" fill="var(--ink-3)">{Number(v.toPrecision(4)).toLocaleString("en-US")}</text></g>)}<text x={x1} y={end + 30} textAnchor="end">{`${big ? "ms" : "µs"}${s.label}`}</text></g>;
}

/** One layer's weight matrices, both sides to one scale, with the cuts and what chip 0 holds. */
function Matrices({ q, w, h }: { q: Setup; w: number; h: number }): ReactElement {
  const M = q.model.matrices as Array<[string, number, number, string, number]>, slim = 20, k = Math.min((w - 40 - slim * (M.length - 1)) / M.reduce((a, m) => a + m[2], 0), (h - 74) / Math.max(...M.map((m) => m[1]))), y = 40, kv = q.shape!.kv_heads, gap = Math.max(slim, Math.min(96, (w - 62 - M.reduce((a, m) => a + m[2] * k, 0)) / Math.max(1, M.length - 1))), sbar = [256, 512, 1024, 2048, 4096].reduce((a, v) => (v * k <= 90 ? v : a), 256); let x = 34;
  return <g>{M.map(([name, ins, outs, kind, copies], i) => {
    const X = x, W = outs * k, H = ins * k, cut = q.cut, expert = copies > 1, whole = cut === 1 && !(q.mode === "ep" && expert), parts = kind === "kv" ? Math.min(cut, kv) : cut, show = parts * 3 < (kind === "in" ? H : W) ? parts : 0; x += W + gap;
    const mine = q.mode === "ep" && expert ? { x: X, y, w: W, h: H } : kind === "in" ? { x: X, y, w: W, h: H / parts } : { x: X, y, w: W / parts, h: H };
    return <g key={i}><rect x={X} y={y} width={W} height={H} fill="var(--shell)" stroke="var(--ink-2)" /><rect {...{ x: mine.x, y: mine.y, width: Math.max(1.5, mine.w), height: Math.max(1.5, mine.h) }} fill="var(--s1)" opacity={whole ? 0.35 : 0.8} />
      {show > 1 && Array.from({ length: show - 1 }, (_, c) => (kind === "in" ? <path key={c} d={`M${X} ${y + ((c + 1) * H) / parts}h${W}`} stroke="var(--ink-2)" strokeWidth={0.6} /> : <path key={c} d={`M${X + ((c + 1) * W) / parts} ${y}v${H}`} stroke="var(--ink-2)" strokeWidth={0.6} />))}
      {W >= 34 || M.length < 4 ? <text x={X} y={y - 20} fill="var(--ink)">{name}</text> : <text x={X} y={y + H + 14} fill="var(--ink)">{name}</text>}<text x={X} y={y - 7} fill="var(--ink-3)">{W > 40 ? outs.toLocaleString("en-US") : ""}</text>{expert && <text x={X} y={y + H + 13} fill="var(--ink-3)">{q.mode === "ep" ? `1 of ${copies}; chip 0 holds ${Math.round(copies / q.groups)}` : `1 of ${copies}`}</text>}{kind === "kv" && kv < cut && <text x={X} y={y + H + 27} fill="var(--ink-3)">{`${cut / kv} chips hold each part`}</text>}</g>; })}
    <Dim x1={26} y1={y} x2={26} y2={y + M[0][1] * k} text="" /><g transform={`translate(12 ${y + (M[0][1] * k) / 2}) rotate(-90)`}><text textAnchor="middle">{M[0][1].toLocaleString("en-US")}</text></g><path d={`M34 ${h - 10}h${sbar * k}m0 -4v8m${-sbar * k} 0v-8`} stroke="var(--ink)" fill="none" /><text x={34 + sbar * k + 8} y={h - 6}>{`${sbar.toLocaleString("en-US")} weights`}</text></g>;
}

/** Counts of chips the split allows, with their prices. */
export function sweep(ctx: Ctx, q: Setup): Array<{ n: number; r: Priced }> {
  const out: Array<{ n: number; r: Priced }> = [], cap = ctx.all.collectives.domains[q.topology].gpus; if (!q.shape) return out;
  for (let n = 1; n <= 128; n *= 2) { const cut = q.mode.endsWith("_tp") ? q.cut : q.mode === "tp" ? n : 1; if (n < cut || n > cap || (q.mode === "tp" ? refusal(q.shape, "tp", n) : q.mode === "pp_tp" ? refusal(q.shape, "pp", n / cut) : q.mode.endsWith("_tp") ? null : refusal(q.shape, q.mode as Strategy, n))) continue; const r = price(ctx, q, n, cut); if (r) out.push({ n, r }); } return out;
}
/** The step when each chip runs its own share as the engine simulates it (vlsr.arch_scale), scaled to this chip's step, or null where no share is stored for this workload. */
export function shared(ctx: Ctx, q: Setup, n: number, r: Priced): number | null {
  const at = ctx.data?.simulated_at, own = ctx.data?.ranks?.[ctx.workload.model], w = ctx.workload, C = chipOf(ctx, q.shape)?.step; if (!at || !own?.one || !C || w.phase !== at.phase || w.batch !== at.batch || w.context !== at.context || !["tp", "ep"].includes(q.mode)) return null;
  const s = n === 1 ? own.one : own[q.mode]?.[n]; return s ? (s / own.one) * C + r.comm : null;
}
function Scaling({ ctx, q, w, h }: { ctx: Ctx; q: Setup; w: number; h: number }): ReactElement {
  const pts = sweep(ctx, q), lat = q.mode === "tp", b = { x: 48, y: 30, w: w - 60, h: h - 68 }, most = Math.max(...pts.map((p) => p.n), q.n), X = lin(0, Math.log2(Math.max(2, most)), b.x + 6, b.x + b.w - 6), vals = pts.flatMap(({ n, r }) => (lat ? [r.step * 1e3, r.compute * 1e3, ...(n > 1 && r.comm ? [r.comm * 1e3] : [])] : [r.tokens_per_s])), lo = 10 ** Math.floor(Math.log10(Math.min(...vals, 1e9)) + 1e-9), top = 10 ** Math.ceil(Math.log10(Math.max(...vals, 1e-9))), Y = log(lo, top, b.y + b.h, b.y), line = (f: (r: Priced) => number) => pts.map(({ n, r }, i) => `${i ? "L" : "M"}${X(Math.log2(n)).toFixed(1)} ${Y(f(r)).toFixed(1)}`).join(""), base = pts[0]?.r.tokens_per_s ?? 0, here = pts.find((p) => p.n === q.n), sim = pts.flatMap(({ n, r }) => { const s = shared(ctx, q, n, r); return s ? [{ n, v: lat ? s * 1e3 : (r.tokens_per_s * r.step) / s }] : []; }), dots = (v: number) => Math.max(b.y, Math.min(b.y + b.h, Y(v)));
  return <g><Key x={b.x + 30} y={12} gap={8} items={lat ? [["var(--s1)", "step"], ["var(--ink-3)", "work"], ["var(--s2)", "network"], ...(sim.length > 1 ? [["var(--s7)", "share simulated", "dot"] as [string, string, "dot"]] : [])] : [["var(--s1)", "speed"], ["var(--ink-3)", "N times one chip", "dash"], ...(sim.length > 1 ? [["var(--s7)", "share simulated", "dot"] as [string, string, "dot"]] : [])]} />
    <Axes b={b} X={(v) => X(v)} Y={Y} xt={pts.map(({ n }) => [Math.log2(n), String(n)])} yt={Array.from({ length: Math.round(Math.log10(top / lo)) + 1 }, (_, i): [number, string] => [lo * 10 ** i, Number((lo * 10 ** i).toPrecision(2)).toLocaleString("en-US")])} xl="chips" yl={lat ? "ms a step" : "tok/s"} />
    {lat ? <><path d={line((r) => r.compute * 1e3)} stroke="var(--ink-3)" fill="none" strokeWidth={1.3} /><path d={pts.filter(({ n }) => n > 1).map(({ n, r }, i) => `${i ? "L" : "M"}${X(Math.log2(n)).toFixed(1)} ${Y(r.comm * 1e3).toFixed(1)}`).join("")} stroke="var(--s2)" fill="none" strokeWidth={1.3} /></> : <path d={pts.map(({ n }, i) => `${i ? "L" : "M"}${X(Math.log2(n)).toFixed(1)} ${Math.max(b.y, Y(base * n)).toFixed(1)}`).join("")} stroke="var(--ink-3)" fill="none" strokeDasharray="4 3" />}
    <path d={line((r) => (lat ? r.step * 1e3 : r.tokens_per_s))} stroke="var(--s1)" fill="none" strokeWidth={2} />{sim.length > 1 && <><path d={sim.map(({ n, v }, i) => `${i ? "L" : "M"}${X(Math.log2(n)).toFixed(1)} ${dots(v).toFixed(1)}`).join("")} stroke="var(--s7)" fill="none" strokeWidth={1.4} />{sim.map(({ n, v }) => <circle key={n} cx={X(Math.log2(n))} cy={dots(v)} r={3.2} fill="var(--s7)" />)}</>}{here && <circle cx={X(Math.log2(q.n))} cy={Y(lat ? here.r.step * 1e3 : here.r.tokens_per_s)} r={4.5} fill="var(--s1)" />}</g>;
}

/** Bytes of weights one chip holds, int8, from the layer matrices. Embedding and head are left out. */
const held = (q: Setup) => { const M = q.model.matrices as Array<[string, number, number, string, number]>, L = q.shape!.layers; return M.reduce((a, [, i, o, kind, c]) => a + (i * o * c) / (q.mode === "ep" && c > 1 ? q.n : kind === "kv" ? Math.min(q.cut, q.shape!.kv_heads) : q.cut), 0) * (q.mode === "pp" || q.mode === "pp_tp" ? L / q.groups : L); };

export function ParallelSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const { q, r } = full(ctx, o), one = chipOf(ctx, q.shape), ready = r && one && q.shape && q.model.matrices.length; if (!q.shape) return <p className="p-3 text-[12px] text-ink-3">This model's shape is not in the page's data.</p>;
  const real = r && !q.refused ? shared(ctx, q, q.n, r) : null, per = r?.ops[0], head = q.refused ? `This split is refused. ${q.refused}` : !ready ? "Waiting for this chip's own run." : q.mode === "tp" ? (real ? `${q.n} chips cut every matrix. A token takes ${s3(real)} in place of ${s3(one!.step)}. An even split of the work would take ${s3(r!.step)}, ${pct(r!.comm / r!.step)} of it network.` : `${q.n} chips cut every matrix. A token takes ${s3(r!.step)} in place of ${s3(one!.step)}, and ${pct(r!.comm / r!.step)} of that is the network.`) : `${q.n} chips give ${Math.round(r!.tokens_per_s).toLocaleString("en-US")} tok/s, ${pct(r!.efficiency)} of ${q.n} times one chip. A token still takes ${s3(r!.step)}.`;
  const rows = ready ? MODES.flatMap(([mode, name]) => {
    const p = setup(ctx, { ...o, mode }), a = p.refused ? null : price(ctx, p), v = a && shared(ctx, p, p.n, a), short = name.replace(/:.*/, ""), sent = a && bytesText((a.bytes * p.n) / (a.tokens_per_s * a.step)), hold = a && `${(held(p) / 1e9).toPrecision(3)} GB`, line = (t: string, step: number) => [t, `${Math.round((a!.tokens_per_s * a!.step) / step).toLocaleString("en-US")} tok/s`, s3(step), pct(a!.comm / step), sent, hold];
    return [{ mode, row: a ? line(short, a.step) : [short, p.shape?.experts || mode !== "ep" ? "refused" : "no experts", "", "", "", ""] }, ...(v ? [{ mode: `${mode}, simulated`, row: line(`${short}, share simulated`, v) }] : [])];
  }) : [];
  return <div className="flex flex-col gap-3 p-3">
    <p className="text-[14px] font-medium text-ink">{head}</p>
    {ready && <Fig title={q.mode === "pp" ? "Batches passing through the stages" : "One layer on every chip, against time"} right={per && q.n > 1 && r!.comm ? `${per[2]} × ${NAMES[per[0]]} of ${bytesText(per[1])}` : undefined} caption={`${SAYS[q.mode]}${q.n > 8 ? ` 8 of ${q.n} chips are drawn.` : ""}`}><Sized label="Chips against time" height={24 + schedule(ctx, q, r!).rows.length * 20 + 36} draw={(w) => <SpaceTime ctx={ctx} q={q} r={r!} w={w} />} /></Fig>}
    {q.model.matrices.length > 0 && !q.refused && <Fig title="One layer's weight matrices and their cuts, to one scale" caption={`Rows are inputs and columns are outputs. Blue is what ${q.mode === "pp" ? "each chip of a stage" : "chip 0"} holds.${q.cut > 1 ? " Matrices that widen are cut by column and matrices that narrow by row, so only the narrow vector crosses the network." : ""}`}><Sized label="Weight matrices and cuts" height={(w) => Math.min(230, 74 + (w - 40) * 0.12 + 40)} draw={(w, h) => <Matrices q={q} w={w} h={h} />} /></Fig>}
    {ready && <div className="grid grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)] gap-3 @max-[860px]:grid-cols-1">
      <Fig title={q.mode === "tp" ? "Step time against chips" : "Speed against chips"} caption={q.mode === "tp" ? `Work falls as 1/N and the network does not fall.${real ? " The points are one chip's own share, simulated: what every chip repeats, and tiles that no longer fill the arrays, keep the work from falling as fast." : ""}` : "Every chip or stage works on its own requests, so speed grows with their number and the time of one token does not fall."}><Sized label="Scaling with chips" height={236} draw={(w, h) => <Scaling ctx={ctx} q={q} w={w} h={h} />} /></Fig>
      <div className={CARD}><h3 className="mb-1 text-[12px] font-medium text-ink">{`The same ${q.n} chips, split each way`}</h3><Table head={["Split", "Speed", "One token", "Network", "Sent per token", "Weights a chip"]} on={rows.findIndex((x) => x.mode === q.mode)} rows={rows.map((x) => x.row)} />
        <p className="mt-1.5 text-[11px] leading-[1.45] text-ink-3">{`Serving, ${ctx.workload.batch} sequences for each group of chips. The mixed splits use groups of ${setup(ctx, { ...o, mode: "dp_tp" }).cut}. Weights are int8, layers only. DeepSeek serves V3 with experts split over 144 H800s at 14,800 tok/s for each 8 chips.`}</p></div></div>}
  </div>;
}
