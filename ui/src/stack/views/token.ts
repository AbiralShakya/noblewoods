import type { Ctx, Opt, OpRow, PointResult, Scene, StackView } from "../types";
import { arrayPeaks, at, bound, BOUNDS, joules, lower, si, tableName } from "../scenes/model";
import { buildToken } from "../scenes/token";
import { C } from "../stage";

/** point.py may also return these per operation; without them a first-order split is used. */
type Row = OpRow & { flops?: number; terms_s?: Record<string, number> };
interface Op { name: string; bound: string; time: number; energy: number; flops: number; bytes: number; rest: number; terms: Record<string, number> }

const unit = (run: PointResult, name: string) => run.compute.find((c) => c.unit === name);
const row = (run: PointResult, name: string) => run.boundaries.find((b) => b.name === name);
/** Matrix FLOPs of every operation of a name in the step, from the model table, when the run is of this model. */
function tableFlops(ctx: Ctx, run: PointResult) {
  const m = ctx.all.model?.models?.[ctx.workload.model], out = new Map<string, number>(); if (!m || !["decode", "prefill"].includes(run.phase)) return out;
  const add = (t: Record<string, any[]>, n: number) => { for (const [k, r] of Object.entries(t)) out.set(k, (out.get(k) ?? 0) + n * run.tokens_per_step * at(r[0], ctx.all.model.lengths, ctx.workload.context)); };
  for (const t of m.layers) add(m.types[t][run.phase], m.passes); add(m.head[run.phase], 1);
  const total = [...out.values()].reduce((a, b) => a + b, 0), got = unit(run, "mxu")?.flops_per_step; return got && Math.abs(total / got - 1) < .06 ? out : new Map<string, number>();
}
/** The step's operations with what each asks of every boundary: t = max over boundaries + rest. */
function operations(ctx: Ctx, run: PointResult): { ops: Op[]; exact: boolean } {
  const rows = run.operations.by_name as Row[], exact = rows.some((r) => r.terms_s), table = tableFlops(ctx, run), hbm = row(run, "hbm"), sumB = rows.reduce((s, r) => s + r.hbm_bytes, 0) || 1, seen = new Set<string>();
  const ops = rows.map((r): Op => {
    const b = bound(r.bound_by)[0] as string, key = tableName(r.name), first = !seen.has(key), terms: Record<string, number> = {}; seen.add(key);
    const flops = r.kind === "vector" ? 0 : r.flops ?? (first ? table.get(key) ?? 0 : 0);
    if (r.terms_s) for (const [k, v] of Object.entries(r.terms_s)) { const q = BOUNDS.find((x) => k.startsWith(x[0])); if (q) terms[q[0]] = Math.max(terms[q[0]] ?? 0, v); }
    return { name: r.name, bound: b, time: r.time_s, energy: r.energy_j, flops, bytes: r.hbm_bytes, rest: 0, terms };
  });
  if (!exact) {
    const u = unit(run, "mxu"), waits = ops.filter((o) => o.bound === "compute:mxu").reduce((s, o) => s + o.time, 0), left = Math.max(0, (u?.actual_time_s ?? 0) - waits), F = ops.filter((o) => o.bound !== "compute:mxu").reduce((s, o) => s + o.flops, 0) || 1;
    for (const o of ops) { const cap = (v: number) => Math.min(o.time, v); for (const [k, b] of [["memory:hbm", hbm], ["link:hbm_attachment", row(run, "hbm_attachment")], ["link:logic_controller_to_bank", row(run, "logic_controller_to_bank")]] as const) o.terms[k] = cap(((b?.actual_time_s ?? 0) * o.bytes) / sumB); if (o.flops && o.bound !== "compute:mxu") o.terms["compute:mxu"] = cap((left * o.flops) / F); o.terms[o.bound] = o.time; }
  }
  for (const o of ops) { if (exact && !(o.terms[o.bound] > 0)) o.terms[o.bound] = o.time; o.rest = Math.max(0, o.time - Math.max(...Object.values(o.terms))); }
  return { ops, exact };
}

const ratio = (a?: number | null, b?: number | null) => (a && b ? Math.min(1, a / b) : null);
/** The run, and the same operations with other efficiencies. */
function state(ctx: Ctx, o: Opt) {
  const run = ctx.run; if (!run) return null; const { ops, exact } = operations(ctx, run), hbm = row(run, "hbm"), u = unit(run, "mxu"), h0 = ratio(hbm?.time_floor_s, hbm?.actual_time_s), a0 = ratio(u?.time_floor_s, u?.actual_time_s), h = o.hbm ?? h0, a = o.array ?? a0;
  const scale: Record<string, number> = { "memory:hbm": h0 && h ? h0 / h : 1, "compute:mxu": a0 && a ? a0 / a : 1 };
  const now = ops.map((x) => { const terms = Object.fromEntries(Object.entries(x.terms).map(([k, v]) => [k, v * (scale[k] ?? 1)])), [top, v] = Object.entries(terms).sort((p, q) => q[1] - p[1])[0], b = terms[x.bound] >= v * (1 - 1e-9) ? x.bound : top; return { ...x, terms, bound: b, time: v + x.rest }; });
  const base = run.summary.step_time_s, step = now.reduce((s, x) => s + x.time, 0), changed = o.hbm != null || o.array != null, sums = new Map<string, number>(); for (const x of now) for (const [k, v] of Object.entries(x.terms)) sums.set(k, (sums.get(k) ?? 0) + v);
  // Every boundary's busy time as the engine gives it; a changed efficiency rescales only its own.
  const ENG: Record<string, number | null | undefined> = { "compute:mxu": u?.actual_time_s, "compute:vpu": unit(run, "vpu")?.actual_time_s, "memory:local": row(run, "local")?.actual_time_s, "memory:sram": row(run, "sram")?.actual_time_s, "memory:hbm": hbm?.actual_time_s, "link:hbm_attachment": row(run, "hbm_attachment")?.actual_time_s, "link:logic_controller_to_bank": row(run, "logic_controller_to_bank")?.actual_time_s };
  const busy = Object.entries(ENG).map(([k, v]) => [k, (v ?? 0) * (scale[k] ?? 1)] as [string, number]).sort((p, q) => q[1] - p[1]);
  const moving = run.summary.step_energy_j - (run.background.energy_j ?? 0), energyJ = moving + (run.background.energy_j ?? 0) * (step / base);
  return { run, ops: now, exact, h0, a0, h, a, base, step, changed, roof: busy[0][1], busiest: busy[0][0], tokens: run.tokens_per_step, energyJ, hbm, u,
    mfu: u?.time_floor_s ? u.time_floor_s / step : null, mbu: hbm?.bytes_per_step && hbm.bandwidth_bytes_per_s ? hbm.bytes_per_step / (hbm.bandwidth_bytes_per_s * step) : null };
}
type State = NonNullable<ReturnType<typeof state>>;
/** Energy of one token by level. Standing power is charged for the step's length. */
function energy(s: State) {
  const n = s.tokens, by = (s.run.background.by_component_w ?? {}) as Record<string, number>, w = (f: (k: string) => boolean) => (Object.entries(by).filter(([k]) => f(k)).reduce((a, [, v]) => a + v, 0) * s.step) / n, b = (k: string) => (row(s.run, k)?.actual_energy_j ?? 0) / n;
  const parts = [{ label: "Matrix arithmetic", value: (s.u?.actual_energy_j ?? 0) / n, color: C.array, go: "mac" }, { label: "Vector arithmetic", value: (unit(s.run, "vpu")?.actual_energy_j ?? 0) / n, color: C.vector, go: "die" }, { label: "SRAM beside the arrays", value: b("local"), color: C.sram, go: "hierarchy" }, { label: "Shared SRAM", value: b("sram"), color: 0x9ccdb9, go: "hierarchy" },
    { label: "On-die bus", value: b("logic_controller_to_bank"), color: C.ctrl, go: "lowswing" }, { label: "HBM controllers", value: b("memory_controller:hbm"), color: 0xe9c07f, go: "cells" }, { label: "Wires to HBM", value: b("hbm_attachment"), color: C.copper, go: "interposer" }, { label: "HBM", value: b("hbm"), color: C.hbm2, go: "cells" },
    { label: "Clocks", value: w((k) => k.startsWith("clock:")), color: C.interposer, go: "clock" }, { label: "Leakage and standby", value: w((k) => k === "static"), color: C.steel, go: "gating" }, { label: "Lost in power delivery", value: w((k) => k.includes("grid_loss")), color: C.silicon, go: "heat" }];
  const rest = s.energyJ / n - parts.reduce((a, p) => a + p.value, 0); if (rest > 1e-3 * (s.energyJ / n)) parts.push({ label: "Other standing power", value: rest, color: C.solder, go: "gating" }); return parts.filter((p) => p.value > 0);
}
/** The engine counts a fused attention's few element operations with its products, so attention is what the products with weights leave. */
const peaks = (s: State): Array<{ p: number; of: string }> => { const own = (o: Op) => o.name === "attention" || o.name.startsWith("indexer_scores"); return arrayPeaks(s.u, s.ops.some((o) => own(o) && o.flops) ? (s.u?.flops_per_step ?? 0) - s.ops.filter((o) => !own(o)).reduce((a, o) => a + o.flops, 0) : 0); };
const pct = (v: number | null) => (v == null ? "not known" : `${(100 * v).toFixed(1)}%`);
const ms = (v: number) => `${(v * 1e3).toPrecision(4)} ms`;

export const view: StackView = {
  id: "token", order: 120, title: "One token", about: "One step of this run: its time by operation and boundary, and one token's energy by level.", chip: true,
  options: { pack: 0, hbm: null, array: null },
  build(ctx, o) {
    const s = state(ctx, o); if (!s) return buildToken(null) as unknown as Scene;
    return buildToken({ ops: s.ops, step: s.step, base: s.base, roof: s.roof, pack: o.pack, energy: energy(s) }) as unknown as Scene;
  },
  controls(ctx, o, set) {
    const s = state(ctx, o); if (!s) return []; const f = (v: number) => `${(100 * v).toFixed(0)}%`;
    return [...(s.h ? [{ type: "slider" as const, label: "HBM efficiency while reading", min: .1, max: 1, step: .01, value: s.h, format: f, set: (hbm: number) => set({ hbm }) }] : []), ...(s.a ? [{ type: "slider" as const, label: "Array efficiency while computing", min: .1, max: 1, step: .01, value: s.a, format: f, set: (array: number) => set({ array }) }] : []),
      ...(s.changed ? [{ type: "check" as const, label: "Back to the engine's efficiencies", value: false, set: () => set({ hbm: null, array: null }) }] : [])];
  },
  tools: (_, o, set) => [{ type: "slider", label: "Slide each lane together", min: 0, max: 1, step: .02, value: o.pack, set: (pack) => set({ pack }) }],
  facts(ctx, o) {
    const s = state(ctx, o), d = ctx.data; if (!s) return { notes: ["Waiting for the first run."] };
    const maxes = s.ops.reduce((a, x) => a + x.time - x.rest, 0), rest = s.step - maxes, floor = s.run.summary.time_floor_s as number, by = new Map<string, number>(); for (const x of s.ops) by.set(x.bound, (by.get(x.bound) ?? 0) + x.time);
    const decode = s.run.phase === "decode";
    return {
      warning: s.changed ? `A what-if on this run, not a new engine run: ${((s.step / s.base - 1) * 100).toFixed(1)}% on the step. Energy moved stays the same and standing power is charged for the new time.` : undefined,
      rows: [["Step", ms(s.step)], [decode ? "Tokens per step, one per sequence" : "Tokens per step", s.tokens.toLocaleString()], ["Speed", `${Math.round(s.tokens / s.step).toLocaleString()} tok/s`], ...(decode ? [["Each user waits, per token", ms(s.step)] as [string, string]] : []), ["Energy per token", joules(s.energyJ / s.tokens)], ["MFU", pct(s.mfu)], ["MBU", pct(s.mbu)],
        ...[...by].sort((a, b) => b[1] - a[1]).filter(([, v]) => v > .005 * s.step).map(([k, v]): [string, string] => [`Waiting on ${lower(bound(k)[1] as string)}`, `${ms(v)}, ${((100 * v) / s.step).toFixed(0)}%`])],
      bars: { unit: "mJ", parts: energy(s).map((e) => [e.label, e.value * 1e3]) },
      equations: ["op: an operation, b: a boundary", "t_step = Σ_op max_b t(op, b) + rest", `       = ${ms(maxes)} + ${ms(rest)} = ${ms(s.step)}`, "t_roofline = max_b Σ_op t(op, b)", `           = ${ms(s.roof)}, ${lower(bound(s.busiest)[1] as string)}`, "", "MFU = FLOPs / (peak × t_step)", ...(s.u?.time_floor_s ? [`    = ${ms(s.u.time_floor_s)} at peak / ${ms(s.step)}`] : []), "MBU = bytes / (peak bandwidth × t_step)", ...(s.hbm?.bytes_per_step ? [`    = ${si(s.hbm.bytes_per_step, "B")} / (${si(s.hbm.bandwidth_bytes_per_s, "B/s")} × ${ms(s.step)})`] : [])],
      notes: [`The roofline is shorter because it lets every boundary work through the whole step. In a real step operations run one after another, so while one waits on ${lower(bound(s.busiest)[1] as string)} another boundary stands idle. Slide the lanes together to see it. At full rates, with no efficiency loss, the roofline would be ${ms(floor)}.`,
        "Tall blocks are what each operation waits on; low blocks are what it also needs from the other boundaries meanwhile. Rest is start-up, drain and latency that no boundary's rate explains.",
        ...(peaks(s).length > 1 ? ["The arrays ran two number formats with different peaks, one for attention and one for products with weights, so FLOPs of each format are divided by its own peak."] : []),
        ...(s.ops.some((x) => x.name === "experts.select") ? ["In the plot, products with experts seem to need almost no bytes: a separate operation fetches the experts first."] : []),
        ...(s.exact ? ["Operations of one name are added over all layers. Lengths are the engine's own terms."] : ["Operations of one name are added over all layers. This run gives the boundary each operation waits on exactly. The low blocks are first-order: HBM and bus time shared by bytes, array time shared by FLOPs, vector and SRAM needs left out, and rest counted as waiting."]),
        `Checked: on ${d.a100.model} decode on an A100, ${d.a100.points} points predicted before they were measured came out ${(100 * d.a100.median).toFixed(1)}% off in the median and ${(100 * d.a100.worst).toFixed(1)}% at worst. That is a GPU, not this chip.`,
        `State of the art. ${d.published.map((p: any) => `${p.what}: ${Math.round(p.tokens_per_s).toLocaleString()} tok/s${p.j_per_token ? `, ${(p.j_per_token * 1e3).toFixed(0)} mJ per token` : ""} (${p.who})`).join(". ")}. The ML.ENERGY figures are measured GPU energy with real request lengths. Ours is ${joules(s.energyJ / s.tokens)}, modelled, for the chip and its HBM at 25 °C, without regulators, host or cooling${ctx.workload.model === "qwen3_8b" ? "" : `, and for another model: choose Qwen3-8B to compare`}.`],
      sources: ["Times, bytes and energy: this run", "Boundary times: vlsr/roofline.py; per-operation times: vlsr/evaluate.py", "A100 check: data/validation/a100_vllm_graph.json, the held-out set", "Roofline: Williams, Waterman and Patterson, Communications of the ACM 52(4), 2009", ...d.published.map((p: any) => `${p.cite}. "${p.quote}"`)],
    };
  },
  plot: {
    height: 200, title: () => "Roofline of the step's matrix operations",
    note: (ctx, o) => { const s = state(ctx, o); return s ? `Dot area is time. The ring is the whole step: MFU ${pct(s.mfu)}, MBU ${pct(s.mbu)}.` : ""; },
    draw(c, w, h, ctx, o, _s, css) {
      const s = state(ctx, o), l = 48, r = w - 10, t = 8, b = h - 26, soft = css("--ink-3"), ink = css("--ink"), text = (x: string, a: number, q: number, al: CanvasTextAlign = "left") => { c.textAlign = al; c.fillText(x, a, q); };
      c.clearRect(0, 0, w, h); c.lineWidth = 1; c.strokeStyle = css("--rule"); c.strokeRect(l, t, r - l, b - t); c.fillStyle = soft; if (!s?.hbm?.bandwidth_bytes_per_s) { text("Waiting for a run", l + 10, 60); return; }
      const pts = s.ops.filter((x) => x.flops > 0), BW = s.hbm.bandwidth_bytes_per_s, Q = peaks(s), P = Q.map((q) => q.p), F = pts.reduce((a, x) => a + x.flops, 0), top = Math.log10(Math.max(...P, 1e12)) + .35, X = (v: number) => l + ((Math.max(-1, Math.min(4, Math.log10(v))) + 1) / 5) * (r - l), Y = (v: number) => b - ((Math.max(top - 3.5, Math.log10(v)) - top + 3.5) / 3.5) * (b - t);
      c.lineWidth = 1.4; c.strokeStyle = soft; Q.forEach(({ p, of }) => { c.beginPath(); c.moveTo(X(p / BW), Y(p)); c.lineTo(r, Y(p)); c.stroke(); c.fillStyle = soft; text(`${si(p, "FLOP/s")}${of}`, r - 4, Y(p) - 4, "right"); });
      const hi = P[P.length - 1] ?? 1e13; c.beginPath(); c.moveTo(X(.1), Y(.1 * BW)); c.lineTo(X(hi / BW), Y(hi)); c.stroke(); c.fillStyle = soft; text(`HBM, ${si(BW, "B/s")}`, l + 6, t + 14);
      const big = [...pts].sort((x, y) => y.time - x.time); for (const x of big) { const col = bound(x.bound)[2] as number; c.globalAlpha = .8; c.fillStyle = `#${col.toString(16).padStart(6, "0")}`; c.beginPath(); c.arc(X(x.bytes ? x.flops / x.bytes : 1e4), Y(x.flops / x.time), 2.5 + 11 * Math.sqrt(x.time / s.step), 0, 7); c.fill(); c.globalAlpha = 1; }
      if (s.hbm.bytes_per_step && F) { c.strokeStyle = ink; c.lineWidth = 1.6; c.beginPath(); c.arc(X(F / s.hbm.bytes_per_step), Y(F / s.step), 6, 0, 7); c.stroke(); }
      c.fillStyle = soft; for (const e of [-1, 0, 1, 2, 3, 4]) text(["0.1", "1", "10", "100", "1k", "10k"][e + 1], X(10 ** e), h - 12, e === 4 ? "right" : "center"); for (let e = Math.ceil(top - 3.5); e <= top; e++) text(si(10 ** e, "").replace(/\.0+/, "").trim(), l - 5, Y(10 ** e) + 4, "right"); text("FLOPs per byte of HBM", l + 6, b - 6);
    },
  },
};
