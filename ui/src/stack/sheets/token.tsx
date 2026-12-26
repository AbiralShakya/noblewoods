import type { ReactElement } from "react";
import type { Ctx, OpRow, Opt, PointResult } from "../types";
import { arrayPeaks, words } from "../scenes/model";
import { Axes, Fig, Key, Sized, Table, lin, log, step } from "./draft";

/** What an operation can wait for, in the order a byte meets it. The last entry catches order and latency. */
export const LANES: Array<[key: string, name: string, color: string]> = [
  ["memory:hbm", "HBM devices", "var(--s3)"], ["link:hbm_attachment", "Wires to HBM", "var(--s5)"], ["link:logic_controller_to_bank", "On-die bus", "var(--s7)"], ["logic_ingress", "Array ingress", "var(--s6)"],
  ["memory:sram", "Shared SRAM", "var(--s2)"], ["memory:local", "SRAM at the arrays", "var(--s4)"], ["compute:mxu", "Matrix arrays", "var(--s1)"], ["compute:vpu", "Vector units", "var(--ink-3)"],
];
export const laneOf = (b: string) => LANES.find(([k]) => b.startsWith(k));
export interface Op { name: string; time: number; rest: number; terms: Record<string, number>; bound: string; flops: number; bytes: number; energy: number }
const unit = (r: PointResult, n: string) => r.compute.find((c) => c.unit === n), row = (r: PointResult, n: string) => r.boundaries.find((b) => b.name === n);
const ratio = (a?: number | null, b?: number | null) => (a && b ? Math.min(1, a / b) : null);

/** One operation with the time it asks of each resource. Its own time is the longest of them plus what no rate explains. */
function op(r: OpRow, scale: Record<string, number>, share = 1): Op {
  const terms: Record<string, number> = {}; let longest = 0;
  for (const [k, v] of Object.entries(r.terms_s ?? {})) { longest = Math.max(longest, v); const l = laneOf(k)?.[0] ?? "order"; terms[l] = Math.max(terms[l] ?? 0, v); }
  if (!longest) { longest = r.time_s; terms[laneOf(r.bound_by)?.[0] ?? "order"] = r.time_s; }
  const rest = Math.max(0, r.time_s - longest); for (const k of Object.keys(terms)) terms[k] *= (scale[k] ?? 1) * share;
  const [b, t] = Object.entries(terms).sort((p, q) => q[1] - p[1])[0]; return { name: r.name, terms, rest: rest * share, time: t + rest * share, bound: b, flops: (r.flops ?? 0) * share, bytes: r.hbm_bytes * share, energy: r.energy_j * share };
}
/** The step as the engine ran it, or with other efficiencies of the HBM and the arrays. */
export function state(ctx: Ctx, o: Opt) {
  const run = ctx.run; if (!run) return null; const hbm = row(run, "hbm"), mxu = unit(run, "mxu"), h0 = ratio(hbm?.time_floor_s, hbm?.actual_time_s), a0 = ratio(mxu?.time_floor_s, mxu?.actual_time_s), h = o.hbm ?? h0, a = o.array ?? a0, scale = { "memory:hbm": h0 && h ? h0 / h : 1, "compute:mxu": a0 && a ? a0 / a : 1 };
  const rows = new Map(run.operations.by_name.map((r) => [r.name, r])), ops = run.operations.by_name.map((r) => op(r, scale)), step_s = ops.reduce((s, x) => s + x.time, 0), base = run.summary.step_time_s;
  const busy = LANES.map(([k, name, color]) => ({ k, name, color, t: ops.reduce((s, x) => s + (x.terms[k] ?? 0), 0) })), roof = [...busy].sort((p, q) => q.t - p.t)[0];
  const layers = run.operations.layers.filter((l) => l.layer >= 0 && l.layer < 10000), sel = layers[Math.min(Number(o.layer), layers.length - 1)];
  const layer = (sel?.ops ?? []).flatMap(([name, us]): Op[] => { const r = rows.get(name.replace(/\d+/g, "#")); return r ? [op(r, scale, (us * 1e-6) / r.time_s)] : []; });
  const still = run.background.energy_j ?? 0, energy = run.summary.step_energy_j - still + still * (step_s / base);
  return { run, ops, step: step_s, base, busy, roof, layers: layers.length, sel: sel?.layer ?? 0, layer, h0, a0, h, a, changed: o.hbm != null || o.array != null, tokens: run.tokens_per_step, energy, still: still * (step_s / base), mxu, hbm, rest: ops.reduce((s, x) => s + x.rest + (x.bound === "order" ? x.time - x.rest : 0), 0) };
}
export type State = NonNullable<ReturnType<typeof state>>;
/** Where one token's energy goes, in joules, largest first. */
export function partsOf(r: PointResult, step = r.summary.step_time_s): Array<[name: string, joules: number, still: boolean]> {
  const n = r.tokens_per_step, b = (k: string) => (row(r, k)?.actual_energy_j ?? 0) / n, u = (k: string) => (unit(r, k)?.actual_energy_j ?? 0) / n, w = Object.entries((r.background.by_component_w ?? {}) as Record<string, number>), of = (f: (k: string) => boolean) => (w.filter(([k]) => f(k)).reduce((a, [, v]) => a + v, 0) * step) / n;
  const list: Array<[string, number, boolean]> = [["Leakage and HBM standby", of((k) => k === "static"), true], ["Clocks", of((k) => k.startsWith("clock:")), true], ["Matrix arrays", u("mxu"), false], ["HBM devices", b("hbm"), false], ["On-die bus", b("logic_controller_to_bank"), false], ["Wires to HBM", b("hbm_attachment"), false], ["SRAM", b("local") + b("sram"), false], ["Vector units", u("vpu"), false], ["HBM controllers", b("memory_controller:hbm"), false], ["Power grid", of((k) => k.includes("grid_loss")), true]];
  return list.filter(([, v]) => v > 0).sort((p, q) => q[1] - p[1]);
}
export const energyParts = (s: State) => partsOf(s.run, s.step);
/** A resource's name inside a sentence: acronyms keep their capitals. */
export const lower = (n: string) => (/^[A-Z]{2}/.test(n) ? n : n[0].toLowerCase() + n.slice(1));
const attention = (o: Op) => o.name === "attention" || o.name.startsWith("indexer_scores");
/** The arrays' peak for each number format the step used. */
export const peaks = (s: State): Array<{ p: number; of: string }> => arrayPeaks(s.mxu, s.ops.some((o) => attention(o) && o.flops) ? (s.mxu?.flops_per_step ?? 0) - s.ops.filter((o) => !attention(o)).reduce((a, o) => a + o.flops, 0) : 0);

const us = (v: number) => (v >= 1e-3 ? `${(v * 1e3).toPrecision(3)} ms` : `${(v * 1e6).toPrecision(3)} µs`), pct = (v: number) => `${(100 * v).toFixed(v < 0.095 ? 1 : 0)}%`;
const cap = (t: string) => t[0].toUpperCase() + t.slice(1);

function Chart({ s, w }: { s: State; w: number }): ReactElement {
  const x0 = 116, x1 = w - 92, top = 58, rh = 25, T = s.layer.reduce((a, o) => a + o.time, 0), X = lin(0, T, x0, x1), end = top + LANES.length * rh, out: ReactElement[] = []; let t = 0, last = -99;
  for (const [i, o] of s.layer.entries()) {
    const from = X(t), wide = X(t + o.time) - from, name = cap(words(o.name));
    if (wide > 1.5) out.push(<path key={`g${i}`} d={`M${from} ${top - 4}V${end}`} stroke="var(--rule-strong)" strokeDasharray="2 3" />);
    LANES.forEach(([k, , color], l) => { const v = o.terms[k] ?? 0, a = X(t + v) - from; if (a < 0.4) return; const on = o.bound === k; out.push(<g key={`${i}-${k}`}><title>{`${name}: ${us(v)} of ${LANES[l][1]}, ${us(o.time)} in all`}</title><rect x={from} y={top + l * rh + (on ? 3 : 8)} width={Math.max(0.6, a - 0.6)} height={on ? rh - 6 : rh - 16} fill={color} opacity={on ? 1 : 0.5} /></g>); });
    if (wide > 26 && from > last) { const fits = Math.floor((wide - 6) / 5.6), label = name.length <= fits ? name : `${name.slice(0, Math.max(3, fits - 1))}…`; if (fits >= 6) { out.push(<text key={`n${i}`} x={from + 3} y={top - 18} fill="var(--ink)">{label}</text>, <text key={`t${i}`} x={from + 3} y={top - 7} fill="var(--ink-3)">{us(o.time)}</text>); last = from + label.length * 5.6; } }
    t += o.time;
  }
  const st = step(T * 1e6, 5), marks = Array.from({ length: Math.floor((T * 1e6) / st) + 1 }, (_, i) => i * st);
  return <g>
    <text x={x1 + 10} y={top - 18}>Whole step</text><text x={x1 + 10} y={top - 7} fill="var(--ink-3)">busy</text>
    {LANES.map(([k, name], l) => { const b = s.busy[l]; return <g key={k}><path d={`M${x0} ${top + (l + 1) * rh}H${w}`} stroke="var(--rule)" /><text x={x0 - 8} y={top + l * rh + 16} textAnchor="end" fill={k === s.roof.k ? "var(--ink)" : "var(--ink-2)"} fontWeight={k === s.roof.k ? 600 : 400}>{name}</text><text x={x1 + 10} y={top + l * rh + 16} fontWeight={k === s.roof.k ? 600 : 400} fill={k === s.roof.k ? "var(--ink)" : "var(--ink-2)"}>{`${(b.t * 1e3).toFixed(1)} ms, ${pct(b.t / s.step)}`}</text></g>; })}
    {out}<path d={`M${x0} ${top - 4}V${end}H${x1}V${top - 4}`} stroke="var(--ink-3)" fill="none" />
    {marks.map((m) => <g key={m}><path d={`M${X(m * 1e-6)} ${end}v4`} stroke="var(--ink-3)" /><text x={X(m * 1e-6)} y={end + 16} textAnchor="middle" fill="var(--ink-3)">{m}</text></g>)}<text x={x1} y={end + 30} textAnchor="end">{`µs into layer ${s.sel}`}</text>
  </g>;
}

/** The step's length against its roofline, both to one scale. */
function Ledger({ s, w }: { s: State; w: number }) {
  const x0 = 116, X = lin(0, Math.max(s.step, s.base) * 1.02, x0, w - 92), other = s.step - s.roof.t - s.rest;
  return <g><text x={x0 - 8} y={16} textAnchor="end">Roofline</text><rect x={x0} y={5} width={X(s.roof.t) - x0} height={15} fill={s.roof.color} /><text x={X(s.roof.t) + 6} y={16}>{`${us(s.roof.t)}, ${lower(s.roof.name)} alone`}</text>
    <text x={x0 - 8} y={40} textAnchor="end">Step</text><rect x={x0} y={29} width={X(s.roof.t) - x0} height={15} fill={s.roof.color} /><rect x={X(s.roof.t)} y={29} width={Math.max(0, X(s.roof.t + other) - X(s.roof.t))} height={15} fill="var(--ink-3)" opacity={0.55} /><rect x={X(s.roof.t + other)} y={29} width={Math.max(0, X(s.step) - X(s.roof.t + other))} height={15} fill="var(--ink-3)" opacity={0.25} /><text x={X(s.step) + 6} y={40} fill="var(--ink)">{us(s.step)}</text>
    <text x={x0} y={60} fill="var(--ink-3)">{`+ ${us(Math.max(0, other))} while other resources set the pace, + ${us(s.rest)} of fill, drain and latency`}</text></g>;
}

function Roofline({ s, w, h }: { s: State; w: number; h: number }) {
  const b = { x: 44, y: 28, w: w - 54, h: h - 66 }, X = log(0.8, 3000, b.x, b.x + b.w), P = peaks(s), hi = Math.max(...P.map((p) => p.p), 1e12), Y = log(1e11, hi * 2.2, b.y + b.h, b.y), H = s.hbm?.bandwidth_bytes_per_s ?? 0, bus = row(s.run, "logic_controller_to_bank")?.bandwidth_bytes_per_s ?? 0, id = "roof-clip";
  const pts = s.ops.filter((o) => o.flops > 0 && o.bytes > 0).sort((a, c) => c.time - a.time), F = pts.reduce((a, o) => a + o.flops, 0), B = pts.reduce((a, o) => a + o.bytes, 0), slope = (bw: number, color: string) => bw ? <path d={`M${X(0.8)} ${Y(0.8 * bw)}L${X(hi / bw)} ${Y(hi)}`} stroke={color} strokeWidth={1.4} /> : null, tb = (v: number) => `${(v / 1e12).toPrecision(3)} TB/s`;
  return <g><Key x={b.x + 26} y={12} gap={8} items={[["var(--s3)", `HBM ${tb(H)}`], ["var(--s7)", `bus ${tb(bus)}`]]} /><Axes b={b} X={X} Y={Y} xt={[[1, "1"], [10, "10"], [100, "100"], [1000, "1,000"]]} yt={[[1e11, "0.1"], [1e12, "1"], [1e13, "10"]]} xl="FLOP per byte of HBM" yl="TFLOP/s" /><clipPath id={id}><rect x={b.x} y={b.y} width={b.w} height={b.h} /></clipPath>
    <g clipPath={`url(#${id})`}>{slope(H, "var(--s3)")}{slope(bus, "var(--s7)")}{P.map(({ p, of }) => <g key={p}><path d={`M${X(p / (H || 1))} ${Y(p)}H${b.x + b.w}`} stroke="var(--s1)" strokeWidth={1.4} /><text x={b.x + b.w - 3} y={Y(p) - 5} textAnchor="end">{`${(p / 1e12).toFixed(1)}${of}`}</text></g>)}
      {pts.map((o) => <circle key={o.name} cx={X(o.flops / o.bytes)} cy={Y(o.flops / o.time)} r={3 + 13 * Math.sqrt(o.time / s.step)} fill={laneOf(o.bound)?.[2] ?? "var(--ink-3)"} opacity={0.75} stroke="var(--bg)"><title>{`${words(o.name)}: ${(o.flops / o.time / 1e12).toFixed(2)} TFLOP/s, waits on ${laneOf(o.bound)?.[1] ?? "order"}`}</title></circle>)}</g>
    {pts[0] && <text x={X(pts[0].flops / pts[0].bytes) + 14} y={Y(pts[0].flops / pts[0].time) + 16} fill="var(--ink)">{words(pts[0].name)}</text>}{B > 0 && <g><path d={`M${X(F / B) - 5} ${Y(F / s.step)}h10m-5 -5v10`} stroke="var(--ink)" strokeWidth={1.8} /><text x={X(F / B) + 8} y={Y(F / s.step) + 14} fill="var(--ink)" stroke="var(--bg)" strokeWidth={3} paintOrder="stroke">whole step</text></g>}</g>;
}

function Energy({ s, w, h }: { s: State; w: number; h: number }) {
  const list = energyParts(s).slice(0, 8), x0 = 138, X = lin(0, list[0][1], x0, w - 78), rh = (h - 24) / list.length, all = s.energy / s.tokens;
  return <g><text x={x0} y={11} fill="var(--ink-3)">mJ per token</text>{list.map(([k, v, still], i) => <g key={k} transform={`translate(0 ${20 + i * rh})`}><text y={11} fill="var(--ink)">{k}</text><rect x={x0} y={2} width={Math.max(1, X(v) - x0)} height={rh * 0.54} fill={still ? "var(--ink-3)" : "var(--s1)"} opacity={still ? 0.6 : 0.85} /><text x={X(v) + 6} y={12}>{(v * 1e3).toFixed(1)}<tspan fill="var(--ink-3)">{`  ${pct(v / all)}`}</tspan></text></g>)}</g>;
}

export function TokenSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const s = state(ctx, o); if (!s) return <p className="p-3 text-[12px] text-ink-3">Waiting for the first run.</p>;
  const F = s.mxu?.time_floor_s ? s.mxu.time_floor_s / s.step : null, M = s.hbm?.bytes_per_step && s.hbm.bandwidth_bytes_per_s ? s.hbm.bytes_per_step / (s.hbm.bandwidth_bytes_per_s * s.step) : null, tok = s.tokens / s.step, mj = (1e3 * s.energy) / s.tokens, W = s.energy / s.step, q = ctx.run?.request, qwen = ctx.workload.model === "qwen3_8b";
  const pub = (ctx.data.published as any[]).filter((p) => p.j_per_token && (!qwen || p.what.includes("Qwen3-8B")));
  return <div className="flex flex-col gap-3 p-3">
    <p className="text-[14px] font-medium text-ink">{`The step takes ${us(s.step)}. Its busiest resource, ${lower(s.roof.name)}, works for ${us(s.roof.t)} of it. ${pct(s.still / s.energy)} of the energy is drawn whether or not anything moves.`}</p>
    <Fig title={`Layer ${s.sel} on the clock: what each operation asks of each resource`} right={`${s.layers} layers, ${s.tokens} tokens a step`} caption="Operations run one after another. Inside one, every resource works at the same time, so the operation lasts as long as its longest bar. That bar is drawn full height. The empty space in a row is time that resource waits.">
      <Sized label="Time each operation needs of each resource" height={58 + LANES.length * 25 + 36} draw={(w) => <Chart s={s} w={w} />} /><Sized label="Step time against the roofline" height={66} draw={(w) => <Ledger s={s} w={w} />} /></Fig>
    <div className="grid grid-cols-2 gap-3 @max-[620px]:grid-cols-1">
      <Fig title="Roofline of the matrix operations" caption={`Circle area is time, colour is the resource waited on. Every HBM byte also crosses the on-die bus, whose lower line is the one that matters.${F != null ? ` The arrays run at ${pct(F)} of peak over the step` : ""}${M != null ? ` and the HBM pins at ${pct(M)}.` : "."}`}><Sized label="Roofline" height={250} draw={(w, h) => <Roofline s={s} w={w} h={h} />} /></Fig>
      <Fig title={`Energy of one token, ${mj.toFixed(0)} mJ`} caption="Grey is standing power times the step's length, so a faster step lowers it. Blue is paid per operation or per byte."><Sized label="Energy of one token by part" height={234} draw={(w, h) => <Energy s={s} w={w} h={h} />} /></Fig>
    </div>
    <Fig title={qwen ? "The same model on published accelerators" : "Published accelerators, on the models named"} caption={`The GPU rows are measured GPU energy with real request lengths and many more sequences at once. This chip is modelled at 25 °C with ${q?.batch ?? ctx.workload.batch} sequences, without regulators, host or cooling. Power is speed times energy per token. The comparison shows scale, not a ranking.`}>
      <Table head={["Chip", "Node", "Sequences", "Speed", "Energy per token", "Power"]} on={0} rows={[["This chip, modelled", String(ctx.get("process.node", "nangate45")).replace("nangate45", "45 nm"), String(q?.batch ?? ctx.workload.batch), `${tok.toFixed(0)} tok/s`, `${mj.toFixed(0)} mJ`, `${W.toFixed(0)} W`], ...pub.map((p) => [/on one (.+?),/.exec(p.what)?.[1] ?? p.what, "4 nm class", /up to (\d+)/.exec(p.what)?.[1] ?? "", `${Math.round(p.tokens_per_s).toLocaleString()} tok/s`, `${(1e3 * p.j_per_token).toFixed(0)} mJ`, `${(p.tokens_per_s * p.j_per_token).toFixed(0)} W`])]} /></Fig>
  </div>;
}
