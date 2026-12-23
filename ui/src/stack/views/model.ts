import { createElement } from "react";
import type { Control, StackView } from "../types";
import { at, joules, secs, si, words } from "../scenes/model";
import { ModelSheet, balances, flopsPerToken, layerState, matrix, modelOf, muonBreakEven, muonFlops, mxu, trainingState } from "../sheets/model";

const SHORT: Record<string, string> = { gqa: "GQA", mla: "MLA", dsa: "DSA", gdn: "Gated DeltaNet", kda: "KDA", mamba2: "Mamba-2" };
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const cite = (rows: any[]) => rows.map((r) => `${r.cite}. "${r.quote}"`), n0 = (x: number) => Math.round(x).toLocaleString();

export const view: StackView = {
  id: "model", order: 110, title: "Model on the chip", about: "The model's matrix products on this chip's arrays: shapes, tiles, cycles, and what each waits on.", chip: true,
  options: { show: "layers", layer: 0, op: "", tokens: 1024, batch: 1, whose: "chip", optimizer: "muon", length: 2 },
  sheet: (ctx, o, set) => createElement(ModelSheet, { ctx, o, set }),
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
          ...all.map(([k]): [string, string] => [`${SHORT[k]}, tok/s at ${col ? "32k" : "4k"}`, `${runs[k].realistic[col].toLocaleString()}, A100 ${runs[k].a100[col].toLocaleString()}`])],
        equations: ["Bytes for S tokens of context:", "GQA  2 (K, V) × 2 heads × 256 × 2 B × S", "MLA  (512 + 64) × 2 B × S", "DSA  1,152 min(S, 2,048) + 256 S", "Gated DeltaNet, KDA, Mamba-2: a fixed", "state, read and written, whatever S is"],
        notes: ["FLOPs the arrays can do for every byte HBM can deliver, against what one token asks of one layer, cost only. Each mixer replaces the attention of Qwen3.5-2B (2,048 wide) at equal parameters; nothing here says how well it would learn.", "A mixer above the chip's own FLOPs per byte waits on arithmetic, one below waits on memory. The chip has one figure for each number format: attention runs in a wider, slower one than products with weights.",
          "Recurrent mixers do most of their work on the vector units (select a mixer), so a chip's matrix FLOPs per byte does not bound them.", `The tok/s rows are full-model decode runs at batch 16 on ${ctx.data.mixer_runs_made.chip} (${ctx.data.mixer_runs_made.date}) and an A100 file, both modelled.`,
          `State of the art. ${P.mixers.map((r: any) => `${r.what}: ${r.figure} (${r.who})`).join(". ")}. Their model and GPUs, so only the direction compares.`],
        sources: ["FLOPs and bytes: the engine's workload builder on docs/results/arch_models/configs, checked by hand in tests/test_arch_models.py", "Tokens per second and the overlapped option: docs/results/arch_models.md", ...cite(P.mixers)],
      };
    }
    if (o.show === "train") {
      const x = matrix(ctx), muon = x ? [`Muon on one ${x.name}`, `  5 (4 m² n + 2 m³) = ${si(muonFlops(x.m, x.n), "FLOP")}`, `  m = ${x.m.toLocaleString()}, n = ${x.n.toLocaleString()}, 5 iterations`, `Forward and backward, T tokens: 6 m n T`, `Equal at T = (10/3) m (1 + m / 2n)`, `           = ${n0(muonBreakEven(x.m, x.n))} tokens a step`] : [];
      const soa = `State of the art. ${P.training.map((r: any) => `${r.what}: ${r.figure} (${r.who})`).join(". ")}.`;
      if (o.whose === "a100") return {
        rows: ctx.data.a100_steps.map((r: any): [string, string] => [`${r.name}, ${r.batch} × ${r.tokens.toLocaleString()}`, `${o.optimizer === "muon" ? "Muon" : "AdamW"} ${((100 * r[o.optimizer][0]) / (r.forward[0] + r.backward[0] + r[o.optimizer][0])).toFixed(0)}% of step`]), equations: muon,
        notes: ["An A100, not this chip: GPU kernel time measured on one A100-SXM4-80GB with eager PyTorch 2.14 in bf16, gaps between kernels left out. The predictions were fixed before the run.", "Forward, backward and AdamW came within 8%. Muon came out 13 to 15% too fast, and the cause is not known.", "Muon's cost does not grow with the batch, so it is dear on small steps and nearly free on large ones.", soa],
        sources: ["docs/results/a100_muon_whole_steps.md", "Muon operations: workloads/training.py muon_polynomial, from workloads/optimizers.py's five steps", ...cite(P.training)],
      };
      const s = trainingState(ctx, o), f = s.f, b = s.b, u = mxu(f), v = mxu(b), step = f && b ? f.summary.step_time_s + b.summary.step_time_s : null, used = f?.levels.find((l) => l.name === "hbm")?.used_bytes;
      return {
        warning: s.refused ?? undefined,
        rows: [["Workload", `${o.batch} × ${o.tokens.toLocaleString()} tokens`], ["Forward", f ? `${secs(f.summary.step_time_s)}, ${joules(f.summary.step_energy_j)}` : s.refused ? "no answer" : "running"], ["Backward", b ? `${secs(b.summary.step_time_s)}, ${joules(b.summary.step_energy_j)}` : s.refused ? "no answer" : f ? "running" : "after the forward pass"],
          ...(s.scene?.peak ? [["Activations kept", si(s.scene.peak, "B")] as [string, string]] : []), ...(used ? [["HBM in use, forward (engine)", si(used, "B")] as [string, string]] : []),
          ...(step && u?.time_floor_s && v?.time_floor_s ? [["MFU, forward and backward", `${((100 * (u.time_floor_s + v.time_floor_s)) / step).toFixed(0)}%`] as [string, string]] : [])],
        equations: ["Forward:   Y = X W              2 m n T FLOP", "Backward:  dX = dY Wᵀ           2 m n T", "           dW = Xᵀ dY, needs X  2 m n T", ...muon],
        notes: [m?.saved ? "Every layer's inputs stay in HBM until its own backward pass uses them, so the first layer's wait longest. Attention scores are not kept: the backward pass works them out again. The engine's HBM figure adds the weights and one layer's scores to what is kept." : "The workload builder has no list of kept activations for this model, so the memory is not drawn.",
          "The two engine runs take about 20 seconds for a small model and minutes for a large one.", "The optimizer is not drawn here: this page's engine call covers the forward and backward passes only. Measured optimizer times are under One A100.", soa],
        sources: ["Times, energy and bytes: two engine runs of this chip file, phases train_fwd and train_bwd", "Kept activations: the tensors the forward pass writes and the backward pass reads, workloads/builders.py", "MFU = FLOPs / (peak × time), each format against its own peak", ...cite(P.training)],
      };
    }
    if (!m) return { warning: `${ctx.workload.model} is not a bundled model, so its layers are not drawn.` };
    const { run, sel, op } = layerState(ctx, o), t = m.types[m.layers[sel]], F = flopsPerToken(ctx, ctx.workload.phase, ctx.workload.context), inTable = ctx.data.lengths.includes(ctx.workload.context), u = mxu(run);
    return {
      rows: [["Model", `${m.label}, ${m.layers.length} layers${m.passes > 1 ? `, run ${m.passes} times` : ""}`], ["Token mixer", t.mixer.label], ["Feed-forward", t.mlp.kind === "dense" ? `${Number(t.mlp.rows[0][1]).toLocaleString()} wide` : t.mlp.label], ["Residual", m.streams.n > 1 ? `${m.streams.n} streams` : m.streams.label],
        ["FLOPs per token", F ? si(F, "FLOP") : "not known"], ...(run && u ? [["HBM per token", si((run.boundaries.find((b) => b.name === "hbm")?.bytes_per_step ?? 0) / run.tokens_per_step, "B")] as [string, string]] : []), ...(op ? [["Operation", words(op.name)] as [string, string], ...op.rows] : [])],
      notes: [`${m.kind}. FLOPs count matrix products, two for each multiply-add.`, run ? "Tiles: every array holds a 64 × 64 block of int8 weights or a 64 × 32 block of bf16 keys or values. The cycles drawn are max(rows streamed, rows to load ÷ load rate) for each tile. The engine adds fill and drain." : "Waiting for a run of this model. The structure is from the config file.",
        "Time is this layer's own. Energy and bytes are the average over every layer with an operation of that name. Shapes are rows × inner · inner × columns for the whole batch.", ...(inTable ? [] : ["FLOPs at this context are read between two lengths of the table, so they are approximate."])],
      sources: [`data/models/${ctx.workload.model}/config.json, read by workloads/hf.py`, "Shapes and FLOPs: workloads/builders.py, stored in vlsr/stack/steps/_model_ops.json", "Time, energy, bytes: this run", "A100: 312 TFLOP/s in bf16 and 2.04 TB/s, NVIDIA A100 80 GB datasheet", "Ironwood: 4,614 TFLOP/s and 7.4 TB/s, P. Makhija, TPU Rack Overview, Hot Chips 2025. https://hc2025.hotchips.org/assets/program/tutorials/HC2025.T1DCRacks.S7.Pankaj.pdf"],
    };
  },
};
