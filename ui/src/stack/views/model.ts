import type { Control, Ctx, Opt, OpRow, PointResult, Scene, StackView } from "../types";
import { arrayPeaks, at, bound, buildA100, buildLayers, buildMixers, buildTraining, joules, secs, si, tableName, words } from "../scenes/model";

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

const modelOf = (ctx: Ctx) => ctx.data?.models?.[ctx.workload.model];
const mxu = (run: PointResult | null) => run?.compute.find((c) => c.unit === "mxu");
/** Matrix FLOPs of one token of the model, by the table read from its config. */
export function flopsPerToken(ctx: Ctx, phase: string, context: number): number | null {
  const m = modelOf(ctx); if (!m || !["decode", "prefill"].includes(phase)) return null;
  const sum = (t: Record<string, any[]>) => Object.values(t).reduce((s, r) => s + at(r[0], ctx.data.lengths, context), 0);
  return m.passes * m.layers.reduce((s: number, t: number) => s + sum(m.types[t][phase]), 0) + sum(m.head[phase]);
}
/** The run on screen, unless it is still the previous model's. */
function current(ctx: Ctx) {
  const want = ctx.run && flopsPerToken(ctx, ctx.run.phase, ctx.workload.context), got = mxu(ctx.run)?.flops_per_step;
  return ctx.run && ctx.run.phase === ctx.workload.phase && want && got && Math.abs(want * ctx.run.tokens_per_step / got - 1) < .06 ? ctx.run : null;
}
/** Array FLOPs for each byte HBM can deliver, in each format the run used. */
function balances(ctx: Ctx): Array<{ k: number; of: string }> {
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

interface LayerOp { name: string; time: number; energy: number; bound: string; rows: Array<[string, string]>; hbm: number }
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

const chosenLayer = (ctx: Ctx, o: Opt) => Math.min(o.layer, (modelOf(ctx)?.layers.length ?? 1) - 1);
function layerState(ctx: Ctx, o: Opt) {
  const run = current(ctx), sel = chosenLayer(ctx, o), ops = run ? layerOps(ctx, run, sel) : [];
  return { run, sel, ops, op: ops.find((x) => x.name === o.op) ?? [...ops].sort((a, b) => b.time - a.time)[0] };
}

const linear = (v: number[], x: number[], s: number) => v[0] + ((v[1] - v[0]) * (s - x[0])) / (x[1] - x[0]);
function trainingState(ctx: Ctx, o: Opt) {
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
function matrix(ctx: Ctx) { const m = modelOf(ctx); if (!m) return null; for (const t of m.types) { const r = t.decode["mlp.down"] ?? t.decode["experts.down"] ?? t.decode["moe.shared.down"]; if (r) return { m: Math.min(r[2], r[3]), n: Math.max(r[2], r[3]), name: t.decode["mlp.down"] ? "feed-forward down matrix" : "expert down matrix" }; } return null; }

/** The view keeps its camera while a step is open. Each of this step's four drawings needs its own. */
let drawn = "";
const SHORT: Record<string, string> = { gqa: "GQA", mla: "MLA", dsa: "DSA", gdn: "Gated DeltaNet", kda: "KDA", mamba2: "Mamba-2" };
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const lane = (c: CanvasRenderingContext2D, css: (n: string) => string) => ({ ink: css("--ink-2"), soft: css("--ink-3"), rule: css("--rule"), a: css("--s1"), b: css("--s2"), c: c });
const cite = (rows: any[]) => rows.map((r) => `${r.cite}. "${r.quote}"`);

export const view: StackView = {
  id: "model", order: 110, title: "Model on the chip", about: "The model's layers from its config file, and what each operation asks of this chip.", chip: true,
  options: { show: "layers", layer: 0, op: "", tokens: 1024, batch: 1, whose: "chip", optimizer: "muon", length: 2 },
  build(ctx, o) {
    if (o.show === "mixers") return buildMixers({ mixers: ctx.data.mixers, lengths: ctx.data.mixer_lengths, i: o.length }) as unknown as Scene;
    if (o.show === "train") {
      if (o.whose === "a100") return buildA100({ rows: ctx.data.a100_steps, optimizer: o.optimizer }) as unknown as Scene;
      const s = trainingState(ctx, o); if (s.scene) return buildTraining(s.scene) as unknown as Scene;
    }
    const m = modelOf(ctx); if (!m) return buildMixers({ mixers: ctx.data.mixers, lengths: ctx.data.mixer_lengths, i: o.length }) as unknown as Scene;
    const { run, sel, ops, op } = layerState(ctx, o), times = new Map((run?.operations.layers ?? []).map((l) => [l.layer, l]));
    return buildLayers({ waiting: o.show !== "train" ? "" : passes(ctx, o).refused ? "The engine refused this step" : "The engine is working out the forward pass", d: m.d, vocab: m.vocab, tied: m.tied, streams: m.streams, sel: o.show === "train" ? -1 : sel, ops: o.show === "train" ? [] : ops, op, headTime: run?.operations.layers.find((l) => l.layer >= m.layers.length)?.time_s,
      layers: m.layers.map((t: number, i: number) => { const l = times.get(i); return { mixer: m.types[t].mixer, mlp: m.types[t].mlp, time: l?.time_s, energy: l?.energy_j, hbm: l?.hbm_bytes }; }) }) as unknown as Scene;
  },
  tools(_, _o, _set, look, scene) { if (scene?.kind && scene.kind !== drawn) { drawn = scene.kind; look(scene.view); } return []; },
  controls(ctx, o, set) {
    const m = modelOf(ctx), show = pick("Show", [["layers", "Layers and operations"], ["train", "A training step"], ["mixers", "Token mixers compared"]], o.show, (v) => set({ show: v }));
    if (o.show === "mixers") return [show, { type: "slider", label: "Context", min: 0, max: ctx.data.mixer_lengths.length - 1, step: 1, value: o.length, format: (v) => ctx.data.mixer_lengths[v].toLocaleString(), set: (length) => set({ length }) }];
    if (o.show === "train") return [show, pick("Whose step", [["chip", "This chip, modelled"], ["a100", "One A100, measured"]], o.whose, (whose) => set({ whose })),
      ...(o.whose === "a100" ? [pick("Optimizer", [["adamw", "AdamW"], ["muon", "Muon"]], o.optimizer, (optimizer) => set({ optimizer }))] : [pick("Tokens per sequence", [512, 1024, 2048].map((n) => [n, n.toLocaleString()]), o.tokens, (v) => set({ tokens: Number(v) })), pick("Sequences", [1, 2, 4].map((n) => [n, String(n)]), o.batch, (v) => set({ batch: Number(v) }))])];
    if (!m) return [show];
    const { sel, ops, op } = layerState(ctx, o);
    return [show, { type: "slider", label: "Layer", min: 0, max: m.layers.length - 1, step: 1, value: sel, set: (layer) => set({ layer, op: "" }) }, ...(op ? [pick("Operation", ops.map((x) => [x.name, words(x.name)]), op.name, (v) => set({ op: v }))] : [])];
  },
  facts(ctx, o) {
    const m = modelOf(ctx), P = ctx.data.published;
    if (o.show === "mixers") {
      const S = ctx.data.mixer_lengths[o.length], own = balances(ctx), col = S <= 4096 ? 0 : 1, runs = ctx.data.mixer_runs, all = Object.entries<any>(ctx.data.mixers);
      return {
        rows: [["This chip, FLOPs per byte", own.length ? own.map((x) => x.k.toFixed(1)).join(" and ") : "run to see"], ["A100, FLOPs per byte", "153"], ...all.map(([k, v]): [string, string] => [`${SHORT[k]}, FLOPs per byte`, (at(v.flops, ctx.data.mixer_lengths, S) / at(v.context_bytes, ctx.data.mixer_lengths, S)).toFixed(1)]),
          ...all.map(([k]): [string, string] => [`${SHORT[k]}, tok/s at ${col ? "32k" : "4k"}`, `${runs[k].nw45[col].toLocaleString()}, A100 ${runs[k].a100[col].toLocaleString()}`])],
        equations: ["Bytes for S tokens of context:", "GQA  2 (K, V) × 2 heads × 256 × 2 B × S", "MLA  (512 + 64) × 2 B × S", "DSA  1,152 min(S, 2,048) + 256 S", "Gated DeltaNet, KDA, Mamba-2: a fixed", "state, read and written, whatever S is"],
        notes: ["FLOPs the arrays can do for every byte HBM can deliver, against what one token asks of one layer, cost only. Each mixer replaces the attention of Qwen3.5-2B (2,048 wide) at equal parameters; nothing here says how well it would learn.", "Cube volumes are to scale, bytes against bytes and FLOPs against FLOPs. A mixer above the chip's own FLOPs per byte waits on arithmetic, one below waits on memory. The chip has one figure for each number format: attention runs in a wider, slower one than products with weights.",
          "Recurrent mixers do most of their work on the vector units (select a mixer), so a chip's matrix FLOPs per byte does not bound them.", "The tok/s rows are full-model decode runs at batch 16 on our 45 nm chip and an A100 file, both modelled, not this run. At 32k our chip's GQA figure is held back by the mapper: 352 tok/s with overlapped blocks.",
          `State of the art. ${P.mixers.map((r: any) => `${r.what}: ${r.figure} (${r.who})`).join(". ")}. Their model and GPUs, so only the direction compares.`],
        sources: ["FLOPs and bytes: the engine's workload builder on docs/results/arch_models/configs, checked by hand in tests/test_arch_models.py", "Tokens per second and the overlapped option: docs/results/arch_models.md", ...cite(P.mixers)],
      };
    }
    if (o.show === "train") {
      const x = matrix(ctx), muon = x ? [`Muon on one ${x.name}`, `  5 (4 m² n + 2 m³) = ${si(muonFlops(x.m, x.n), "FLOP")}`, `  m = ${x.m.toLocaleString()}, n = ${x.n.toLocaleString()}, 5 iterations`, `Forward and backward, T tokens: 6 m n T`, `Equal at T = (10/3) m (1 + m / 2n)`, `           = ${n0(muonBreakEven(x.m, x.n))} tokens a step`] : [];
      const soa = `State of the art. ${P.training.map((r: any) => `${r.what}: ${r.figure} (${r.who})`).join(". ")}.`;
      if (o.whose === "a100") return {
        rows: ctx.data.a100_steps.map((r: any): [string, string] => [`${r.name}, ${r.batch} × ${r.tokens.toLocaleString()}`, `${o.optimizer === "muon" ? "Muon" : "AdamW"} ${((100 * r[o.optimizer][0]) / (r.forward[0] + r.backward[0] + r[o.optimizer][0])).toFixed(0)}% of step`]), equations: muon,
        notes: ["An A100, not this chip: GPU kernel time measured on one A100-SXM4-80GB with eager PyTorch 2.14 in bf16, gaps between kernels left out. Our predictions were fixed before the run.", "Forward, backward and AdamW came within 8%. Muon came out 13 to 15% too fast, and we do not know why yet.", "Muon's cost does not grow with the batch, so it is dear on small steps and nearly free on large ones.", soa],
        sources: ["docs/results/a100_muon_whole_steps.md", "Muon operations: workloads/training.py muon_polynomial, from workloads/optimizers.py's five steps", ...cite(P.training)],
      };
      const s = trainingState(ctx, o), f = s.f, b = s.b, u = mxu(f), v = mxu(b), step = f && b ? f.summary.step_time_s + b.summary.step_time_s : null, used = f?.levels.find((l) => l.name === "hbm")?.used_bytes;
      return {
        warning: s.refused ?? undefined,
        rows: [["Workload", `${o.batch} × ${o.tokens.toLocaleString()} tokens`], ["Forward", f ? `${secs(f.summary.step_time_s)}, ${joules(f.summary.step_energy_j)}` : s.refused ? "no answer" : "running"], ["Backward", b ? `${secs(b.summary.step_time_s)}, ${joules(b.summary.step_energy_j)}` : s.refused ? "no answer" : f ? "running" : "after the forward pass"],
          ...(s.scene?.peak ? [["Activations kept", si(s.scene.peak, "B")] as [string, string]] : []), ...(used ? [["HBM in use, forward (engine)", si(used, "B")] as [string, string]] : []),
          ...(step && u?.time_floor_s && v?.time_floor_s ? [["MFU, forward and backward", `${((100 * (u.time_floor_s + v.time_floor_s)) / step).toFixed(0)}%`] as [string, string]] : [])],
        equations: ["Forward:   Y = X W              2 m n T FLOP", "Backward:  dX = dY Wᵀ           2 m n T", "           dW = Xᵀ dY, needs X  2 m n T", ...muon],
        notes: [m?.saved ? "Every layer's inputs stay in HBM until its own backward pass uses them, so the first layer's wait longest. Slab thickness is bytes and slab length is how long they are kept. Attention scores are not kept: the backward pass works them out again. The engine's HBM figure adds the weights and one layer's scores to what is kept." : "The workload builder has no list of kept activations for this model, so the memory is not drawn.",
          "Boxes on the floor are layers, front to back in order. Lengths are the engine's times. The two engine runs take about 20 seconds for a small model and minutes for a large one. The bright sheet moves through the step at an even rate.", "The optimizer is not drawn here: this page's engine call covers the forward and backward passes only. Measured optimizer times are under One A100.", soa],
        sources: ["Times, energy and bytes: two engine runs of this chip file, phases train_fwd and train_bwd", "Kept activations: the tensors the forward pass writes and the backward pass reads, workloads/builders.py", "MFU = FLOPs / (peak × time), each format against its own peak", ...cite(P.training)],
      };
    }
    if (!m) return { warning: `${ctx.workload.model} is not a bundled model, so its layers are not drawn.` };
    const { run, sel, op } = layerState(ctx, o), t = m.types[m.layers[sel]], F = flopsPerToken(ctx, ctx.workload.phase, ctx.workload.context), inTable = ctx.data.lengths.includes(ctx.workload.context), u = mxu(run);
    return {
      rows: [["Model", `${m.label}, ${m.layers.length} layers${m.passes > 1 ? `, run ${m.passes} times` : ""}`], ["Token mixer", t.mixer.label], ["Feed-forward", t.mlp.kind === "dense" ? `${Number(t.mlp.rows[0][1]).toLocaleString()} wide` : t.mlp.label], ["Residual", m.streams.n > 1 ? `${m.streams.n} streams` : m.streams.label],
        ["FLOPs per token", F ? si(F, "FLOP") : "not known"], ...(run && u ? [["HBM per token", si((run.boundaries.find((b) => b.name === "hbm")?.bytes_per_step ?? 0) / run.tokens_per_step, "B")] as [string, string]] : []), ...(op ? [["Operation", words(op.name)] as [string, string], ...op.rows] : [])],
      notes: [`${m.kind}. FLOPs count matrix products, two for each multiply-add.`, run ? "In front, the chosen layer's operations in order. Length is time and height is average power, so the face of each block is its energy. Colour is what it waits on. Bars left of the stack are each layer's time." : "Waiting for a run of this model. The structure is from the config file.",
        "Time is this layer's own. Energy and bytes are the average over every layer with an operation of that name. Shapes are rows × inner · inner × columns for the whole batch.", ...(m.types.some((x: any) => x.mlp.kind === "moe") ? ["Which experts light up is for illustration. A batch touches more of them than one token does, and HBM reads each touched expert once."] : []), ...(inTable ? [] : ["FLOPs at this context are read between two lengths of the table, so they are approximate."])],
      sources: [`data/models/${ctx.workload.model}/config.json, read by workloads/hf.py`, "Shapes and FLOPs: workloads/builders.py, stored in vlsr/stack/steps/_model_ops.json", "Time, energy, bytes: this run"],
    };
  },
  plot: {
    height: 150,
    title: (_, o) => (o.show === "mixers" ? "FLOPs and bytes of one token, by mixer" : o.show === "train" ? "Muon against forward and backward, one matrix" : "Time by layer"),
    note: (_, o) => (o.show === "mixers" ? "Each line runs from 1k to 128k tokens of context; the dot is the chosen one. Dashed: a chip's own FLOPs per byte." : o.show === "train" ? "FLOPs only. Left of the crossing, Muon costs more than the passes." : "Stacked by what each operation waits on."),
    draw(c, w, h, ctx, o, _s, css) {
      const q = lane(c, css), l = 44, r = w - 10, t = 8, b = h - 26, text = (s: string, x: number, y: number, al: CanvasTextAlign = "left") => { c.textAlign = al; c.fillText(s, x, y); };
      c.clearRect(0, 0, w, h); c.strokeStyle = q.rule; c.lineWidth = 1; c.strokeRect(l, t, r - l, b - t); c.fillStyle = q.soft;
      if (o.show === "layers") {
        const run = current(ctx); if (!run) { text("Waiting for a run of this model", l + 10, (t + b) / 2); return; } const ls = run.operations.layers.filter((x) => x.layer >= 0 && x.layer < 10000), max = Math.max(...ls.map((x) => x.time_s)), bw = (r - l) / ls.length;
        ls.forEach((x, i) => { let y = b; const by = new Map<number, number>(); for (const [, us, k] of x.ops) { const q = bound(k)[2] as number; by.set(q, (by.get(q) ?? 0) + us * 1e-6); } for (const [col, s] of by) { const hh = (s / max) * (b - t - 6); c.fillStyle = `#${col.toString(16).padStart(6, "0")}`; c.fillRect(l + i * bw + .5, y - hh, Math.max(1, bw - 1), hh); y -= hh; } if (i === chosenLayer(ctx, o)) { c.strokeStyle = q.ink; c.strokeRect(l + i * bw, y - 1, bw, b - y + 1); } });
        c.fillStyle = q.soft; text(secs(max), l - 4, t + 12, "right"); text("0", l - 4, b, "right"); text("Layer 0", l, h - 10); text(`Layer ${ls.length - 1}`, r, h - 10, "right"); return;
      }
      const log = (v: number, a: number, z: number, p: number, e: number) => p + ((Math.log10(v) - a) / (z - a)) * (e - p), line = (pts: number[][], col: string, dash: number[] = []) => { c.beginPath(); c.setLineDash(dash); pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.strokeStyle = col; c.lineWidth = 1.6; c.stroke(); c.setLineDash([]); };
      if (o.show === "train") {
        const x = matrix(ctx); if (!x) return; const X = (v: number) => log(v, 2, 7, l, r), Y = (v: number) => log(v, -3, 2, b, t), T0 = muonBreakEven(x.m, x.n), cost = (T: number) => T0 / T;
        c.save(); c.beginPath(); c.rect(l, t, r - l, b - t); c.clip(); line([[X(100), Y(cost(100))], [X(1e7), Y(cost(1e7))]], q.b); line([[l, Y(1)], [r, Y(1)]], q.a, [4, 3]); c.restore();
        c.fillStyle = q.ink; c.beginPath(); c.arc(X(T0), Y(1), 3.5, 0, 7); c.fill(); text(`${n0(T0)} tokens`, X(T0) + 8, Y(1) - 6); c.fillStyle = q.soft; for (const e of [2, 3, 4, 5, 6, 7]) text(["100", "1k", "10k", "100k", "1M", "10M"][e - 2], X(10 ** e), h - 10, e === 7 ? "right" : "center"); for (const e of [-2, 0, 2]) text(e === 0 ? "1" : e === 2 ? "100" : "0.01", l - 4, Y(10 ** e) + (e === 2 ? 10 : 4), "right"); text("tokens per step", l + 6, b - 6); return;
      }
      const X = (v: number) => log(v, 5.8, 8.6, l, r), Y = (v: number) => log(v, 7, 10, b, t), cols = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"].map(css);
      c.save(); c.beginPath(); c.rect(l, t, r - l, b - t); c.clip(); for (const [k, name] of [...balances(ctx).map((x, i) => [x.k, i ? "" : "this chip"]), [153, "A100"]] as Array<[number, string]>) { line([[X(5e5), Y(5e5 * k)], [X(5e8), Y(5e8 * k)]], q.soft, [4, 3]); c.fillStyle = q.soft; if (name === "A100") text(`${name}, ${k}`, X(1.05e7), Y(1.6e9) + 10); else if (name) text(`${name}, ${balances(ctx).map((x) => x.k.toFixed(1)).join(" and ")}`, r - 6, b - 8, "right"); }
      Object.values<any>(ctx.data.mixers).forEach((m, i) => { const pts = ctx.data.mixer_lengths.map((_: number, j: number) => [X(Array.isArray(m.context_bytes) ? m.context_bytes[j] : m.context_bytes), Y(Array.isArray(m.flops) ? m.flops[j] : m.flops)]); line(pts, cols[i]); c.fillStyle = cols[i]; c.beginPath(); c.arc(pts[o.length][0], pts[o.length][1], 4, 0, 7); c.fill(); }); c.restore();
      [["GQA", 6, 14], ["MLA", -4, -8], ["DSA", 7, 13], ["GDN, KDA", -10, 17], ["", 0, 0], ["Mamba-2", 8, 4]].forEach(([name, dx, dy], i) => { const m: any = Object.values(ctx.data.mixers)[i], g = (v: any) => (Array.isArray(v) ? v[o.length] : v); c.fillStyle = q.ink; text(name as string, Math.min(r - 30, X(g(m.context_bytes)) + (dx as number)), Y(g(m.flops)) + (dy as number)); });
      c.fillStyle = q.soft; for (const [v, s] of [[1e6, "1 MB"], [1e7, "10 MB"], [1e8, "100 MB"]] as Array<[number, string]>) text(s, X(v), h - 10, "center"); for (const [v, s] of [[1e8, "0.1 G"], [1e9, "1 G"], [1e10, "10 G"]] as Array<[number, string]>) text(s, l - 4, Y(v) + (v === 1e10 ? 10 : 4), "right");
    },
  },
};
