import type { Control, Ctx, Opt, Scene, StackView } from "../types";
import { C } from "../stage";
import { buildParallel } from "../scenes/parallel";
import { type RackAnswer, type Shape, type Strategy, WIDTH, askRack, bytesText, chipOf, crossover, pct, rackStep, refusal, si, terms } from "../scenes/scale";

type Mode = Strategy | "dp_tp" | "pp_tp";
const MODES: Array<[Mode, string]> = [["tp", "Tensor: cut every matrix"], ["ep", "Expert: deal the experts out"], ["pp", "Pipeline: deal the layers out"], ["dp", "Data: copy the model"], ["dp_tp", "Data × tensor"], ["pp_tp", "Pipeline × tensor"]];
const NETS: Array<[string, string]> = [["nvl72", "NVLink 5 class switches, 72"], ["dgx_h100_nvswitch", "NVLink 4 class switches, 8"], ["nv4_a100", "Four chips joined directly"]];
const ALGOS: Array<[string, string]> = [["ring", "Ring"], ["tree", "Two trees"], ["switch", "In the switch"]];
const SAYS: Record<Mode, string> = {
  tp: "Tensor parallel cuts the inner side of every matrix, so each chip needs the whole hidden vector in and makes only its part of the sum. Matrices that widen are cut by column and matrices that narrow by row, and one all-reduce after attention and one after the MLP adds the parts up.",
  ep: "Expert parallel gives each chip its own requests and its own experts. Each token's vector goes to the chips that hold its experts and comes back: two all-to-alls a layer.",
  pp: "A pipeline gives each chip a run of layers. A batch passes its hidden vectors to the next chip once a stage. It raises total speed, but one token is no faster.",
  dp: "Data parallel copies the whole model to every chip. Serving needs no collective. Training sums the gradients of every weight once a step.",
  dp_tp: "Each group of chips cuts the model by tensor, and the groups are copies that serve different requests.",
  pp_tp: "Each stage of the pipeline is a group of chips that cuts its layers by tensor.",
};
const shapeOf = (ctx: Ctx): Shape | undefined => ctx.all.parallel?.models?.[ctx.workload.model]?.shape;
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const s3 = (x: number) => si(x, "s");

interface Setup { model: any; shape: Shape | null; mode: Mode; n: number; groups: number; cut: number; topology: string; algo: string; latency: "a100" | "gb200"; refused: string | null }
function setup(ctx: Ctx, o: Opt): Setup {
  const model = ctx.data?.models?.[ctx.workload.model], shape: Shape | null = model?.shape ?? null, mode = o.mode as Mode, n = Number(o.n), cut = mode === "tp" ? n : mode.endsWith("_tp") ? Math.max(1, Math.min(Number(o.cut), n / 2)) : 1, topology = o.topology, algo = topology === "nv4_a100" && o.algo === "switch" ? "ring" : o.algo;
  let refused: string | null = null; const cap = ctx.all.collectives?.domains?.[topology]?.gpus ?? 72;
  if (n > cap && topology === "nv4_a100") refused = "This board holds four chips.";
  else if (n > cap && n % cap) refused = `${n} chips do not fill whole groups of ${cap}.`;
  else if (shape) refused = mode.endsWith("_tp") ? refusal(shape, "tp", cut) ?? (mode === "pp_tp" ? refusal(shape, "pp", n / cut) : null) : refusal(shape, mode as Strategy, n);
  return { model, shape, mode, n, cut, groups: n / cut, topology, algo, latency: o.latency, refused };
}
interface Priced { compute: number; comm: number; bubble: number; step: number; tokens_per_s: number; efficiency: number; bytes: number; ops: RackAnswer["ops"]; one: RackAnswer | null; grad: number }
/** Gradient bytes the chips sum, recovered from the engine's own backward-pass answer. */
const gradient = (net: any, n: number, algo: string, other: number) => (net && n > 1 ? Math.max(0, (net.bytes_per_step - other) / (algo === "switch" ? 1 : (2 * (n - 1)) / n)) : 0);
function price(ctx: Ctx, q: Setup, n = q.n, cut = q.cut, grad = 0): Priced | null {
  const K = ctx.all.collectives, one = chipOf(ctx, shapeOf(ctx)); if (!K?.terms || !q.shape || !one) return null; const net = { topology: q.topology, latency: q.latency };
  try {
    if (!q.mode.endsWith("_tp")) { const r = rackStep(K, q.shape, one, n, q.mode as Strategy, q.algo, net, WIDTH, grad); return { compute: r.compute, comm: r.comm, bubble: r.bubble, step: r.step, tokens_per_s: r.tokens_per_s, efficiency: r.efficiency, bytes: r.parts.reduce((s, p) => s + p.bytes, 0), ops: r.ops, one: r, grad }; }
    const groups = n / cut, t = rackStep(K, q.shape, one, cut, "tp", q.algo, net, WIDTH), p = q.mode === "pp_tp" ? rackStep(K, q.shape, one, groups, "pp", q.algo, net, WIDTH) : null, comm = t.comm + (p?.comm ?? 0), bubble = p && one.phase.startsWith("train") ? ((groups - 1) / groups) * t.compute : 0, step = t.compute + comm + bubble, tok = (one.tokens * groups) / step;
    return { compute: t.compute, comm, bubble, step, tokens_per_s: tok, efficiency: (tok * one.step) / (n * one.tokens), bytes: [t, p].reduce((s, r) => s + (r?.parts.reduce((a, b) => a + b.bytes, 0) ?? 0), 0), ops: [...t.ops, ...(p?.ops ?? [])], one: null, grad };
  } catch { return null; }
}
const NAMES: Record<string, string> = { all_reduce: "all-reduce", all_to_all: "all-to-all", p2p: "send", reduce_scatter: "reduce-scatter", all_gather: "all-gather" };
/** The engine's own rack run for this chip, for the splits it prices. */
const engine = (ctx: Ctx, q: Setup) => (chipOf(ctx, shapeOf(ctx)) && !q.refused && !q.mode.endsWith("_tp") && q.n > 1 ? askRack(ctx, { chips: q.n, strategy: q.mode, topology: q.topology, algorithm: q.algo }) : null);
function full(ctx: Ctx, o: Opt) { const q = setup(ctx, o), ask = engine(ctx, q), training = ctx.run?.phase === "train_bwd" && (q.mode === "dp" || q.mode === "ep"), net = ask?.result?.ok ? ask.result.rack?.network[0] : null; const base = training ? price(ctx, q) : null, grad = training && net ? gradient(net, q.n, q.algo, base?.bytes ?? 0) : 0; return { q, ask, r: q.refused ? null : price(ctx, q, q.n, q.cut, grad), waiting: training && !net }; }
/** Stored simulations of each chip's real share. They ran on the 72-chip network with the switch adding. */
const simulated = (ctx: Ctx, q: Setup) => (q.topology !== "nvl72" || (q.mode === "tp" && q.algo !== "switch") ? [] : ctx.data?.simulated ?? []).filter((r: any) => r.model === ctx.workload.model && r.strategy === q.mode && r.compute === "rank graph");
const sameWork = (ctx: Ctx) => { const a = ctx.data?.simulated_at; return a && ctx.workload.phase === a.phase && ctx.workload.batch === a.batch && ctx.workload.context === a.context; };
/** The share of a layer's time in its MLP or experts, from this chip's own run. */
const mlpShare = (ctx: Ctx) => { let a = 0, b = 0; for (const r of ctx.run?.operations.by_name ?? []) { if (/^(lm_head|sample|final_norm|embed)/.test(r.name)) continue; if (/^(expert|mlp|moe|router|post_attn|gate|up_proj|down_proj|act)/.test(r.name)) b += r.time_s; else a += r.time_s; } return a + b ? b / (a + b) : 0.5; };

export const view: StackView = {
  id: "parallel", order: 95, title: "Splitting a model", about: "One layer's weight matrices, to one scale, cut the way each strategy cuts them. The bars show how long each part of a layer takes.",
  options: { mode: "tp", n: 8, cut: 4, topology: "nvl72", algo: "switch", latency: "a100", back: false, apart: 1, play: true },
  build: (ctx, o) => {
    const { q, r } = full(ctx, o), m = q.model?.shape ? q.model : { shape: { hidden: 4096, runs: 32, experts: 0, kv_heads: 8, heads: 32 }, matrices: [["Matrix", 4096, 4096, "out", 1]] }, runs = m.shape.runs, share = mlpShare(ctx), stages: any[] = [], net = (name: string, pairs: string, time: number, sub: string) => stages.push({ name, pairs, time, sub, colour: C.ctrl, back: o.back });
    const work = (op: number, f: number) => stages.push({ name: op ? (m.shape.experts ? "Experts" : "MLP") : "Attention", op, time: ((r?.compute ?? 1e-3) / runs) * f, sub: s3(((r?.compute ?? 0) / runs) * f), colour: op ? C.array : C.vector });
    const mode = q.mode, comm = r?.comm ?? 0, each = mode === "tp" || mode === "dp_tp" || mode === "ep" ? comm / (2 * runs) : 0, dpTime = o.back && (mode === "dp" || mode === "dp_tp");
    if (mode === "pp") { stages.push({ name: "Stage's layers", op: -1, time: r?.compute ? r.compute / q.groups : 1e-3, sub: s3(r?.compute ? r.compute / q.groups : 0), colour: C.array }); net("Send to the next", "hop", comm / q.n, s3(comm / q.n)); }
    else {
      const seq = o.back ? [1, 0] : [0, 1], link = mode === "ep" ? "all" : "ring", word = mode === "ep" ? "All-to-all" : "All-reduce", tp = q.cut > 1 || mode === "ep", tpEach = mode === "pp_tp" ? (rackTp(ctx, q) ?? 0) / (2 * runs) : each;
      if (mode === "ep") { for (const op of seq) { if (op) net(word, link, each, s3(each)); work(op, op ? share : 1 - share); if (op) net(word, link, each, s3(each)); } }
      else for (const op of seq) { work(op, op ? share : 1 - share); if (tp) net(word, link, tpEach, s3(tpEach)); }
      if (dpTime) net("Sum gradients", "group", r && r.grad ? comm / runs : ((r?.compute ?? 1e-3) / runs) * 0.2, r && r.grad ? s3(comm / runs) : "length not priced");
    }
    const parts = (i: number, g: number, c: number): Array<[string, string]> => [["Holds", mode === "dp" ? "the whole model" : mode === "ep" ? `experts ${Math.round((g * m.shape.experts) / q.groups)} to ${Math.round(((g + 1) * m.shape.experts) / q.groups) - 1}, all else` : mode === "pp" ? `layers ${Math.round((g * runs) / q.groups)} to ${Math.round(((g + 1) * runs) / q.groups) - 1}` : `part ${c + 1} of ${q.cut} of each matrix`], ["Requests", mode === "tp" ? "shared by all" : mode === "pp" ? "each batch in turn" : `its ${q.cut > 1 ? "group's " : ""}own`], ["Chip", String(i)]];
    return buildParallel(m, { mode, groups: q.refused ? 1 : q.groups, cut: q.refused ? 1 : q.cut, apart: Number(o.apart), play: o.play && !!r }, { stages: r ? stages : [], inSwitch: q.algo === "switch", hub: q.topology === "nv4_a100" ? null : [["Port of each chip", q.topology === "nvl72" ? "900 GB/s each way" : "450 GB/s each way"], ["All-reduce", ALGOS.find(([a]) => a === q.algo)![1].toLowerCase()]], chip: parts, sheets: [["Height", `hidden width, ${m.shape.hidden.toLocaleString("en-US")}`], ["Length", "the other side"], ["Scale", "the same for all"]] }) as unknown as Scene;
  },
  controls: (ctx, o, set) => {
    const q = setup(ctx, o), sizes = [2, 4, 8, 16, 32, 64, 72, 144];
    return [pick("Split", MODES, q.mode, (mode) => set({ mode })), pick("Chips", sizes.map((n) => [n, String(n)]), q.n, (n) => set({ n: Number(n) })), ...(q.mode.endsWith("_tp") ? [pick("Chips in a group", sizes.filter((c) => c < q.n && q.n % c === 0).map((c) => [c, String(c)]), q.cut, (cut) => set({ cut: Number(cut) }))] : []),
      pick("Network", NETS, q.topology, (topology) => set({ topology, ...(topology === "nv4_a100" && q.n > 4 ? { n: 4 } : {}) })), pick("All-reduce", ALGOS.filter(([a]) => a !== "switch" || q.topology !== "nv4_a100"), q.algo, (algo) => set({ algo })), pick("Latency", [["a100", "Fitted on A100s (engine)"], ["gb200", "Published for GB200"]], q.latency, (latency) => set({ latency }))];
  },
  tools: (_, o, set) => [{ type: "slider", label: "Take apart", min: 0, max: 1, step: 0.02, value: Number(o.apart), set: (apart) => set({ apart }) }, pick("Pass", [["f", "Forward"], ["b", "Backward"]], o.back ? "b" : "f", (v) => set({ back: v === "b" })), { type: "check", label: "Play", value: o.play, set: (play) => set({ play }) }],
  facts: (ctx, o, scene) => {
    const { q, ask, r, waiting } = full(ctx, o), one = chipOf(ctx, shapeOf(ctx)), K = ctx.all.collectives, notes = [SAYS[q.mode]], pub = ctx.data?.published ?? [], art = `State of the art. ${pub.map((p: any) => `${p.what}: ${p.value}`).join(". ")}.`, sources = [...pub.map((p: any) => `${p.what}: ${p.source}. ${p.url}`), "Time and bytes: vlsr/rack.py on this chip's own run", "Simulated shares: vlsr/arch_scale.py, docs/results/arch_scale.md", "How the cuts are taught: J. Austin et al., How to Scale Your Model, 2025, jax-ml.github.io/scaling-book"];
    if (!q.shape) return { warning: "This model's shape is not in the page's data, so its split is not priced.", notes: [...notes, art], sources };
    if (q.refused) return { warning: `Refused: ${q.refused}`, notes: [...notes, art], sources };
    if (!one || !r) return { notes: ["Waiting for this chip's own run.", ...notes, art], sources };
    const rows: Array<[string, string]> = [["One chip's step", s3(one.step)], ["Each chip works", s3(r.compute)], ["Network", s3(r.comm)], ...(r.bubble ? [["Fill and drain", s3(r.bubble)] as [string, string]] : []), [`Step on ${q.n} chips`, s3(r.step)], ["Speed", `${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s`], ["Efficiency", pct(r.efficiency)]];
    for (const [kind, size, count] of r.ops) if (q.n > 1) rows.push([`${count} × ${NAMES[kind]}`, `${bytesText(size)} each`]); rows.push(["Each chip sends", bytesText(r.bytes)]);
    const equations: string[] = [], main = r.ops[0], rep = q.mode === "tp" ? ctx.data.repeated?.[ctx.workload.model] : null;
    if (q.mode === "tp" && q.latency === "a100") {
      const [a0, a1] = terms(K, "all_reduce"), L = main[2]; equations.push(q.algo === "switch" ? "T(N) = C / N + L (a0 + a1 + bytes / ηB)" : q.algo === "tree" ? "T(N) = C / N + L (a0 + a1 log2 N + bytes / ηB)" : "T(N) = C / N + L (a0 + a1 (N-1) + bytes / ηB)", `C ${s3(one.step)}, L ${L}, a0 ${(a0 * 1e6).toFixed(2)} µs, a1 ${(a1 * 1e6).toFixed(2)} µs`);
      if (q.algo !== "tree") {
        const ring = q.algo === "ring", at = (x: number) => crossover(one.step, x, L, ring ? a0 : a0 + a1, ring ? a1 : 0), n0 = at(0);
        if (ring) equations.push(`N* = sqrt(C / (L a1)) = ${Math.sqrt(one.step / (L * a1)).toFixed(1)}`); else equations.push(`N* = C / (L (a0 + a1)) = ${(n0 ?? 0).toFixed(1)}`);
        rows.push(["Network takes over at", n0 ? `${n0.toFixed(1)} chips` : "never"]);
        if (rep) { const n1 = at(rep.r); rows.push([`With ${pct(rep.r)} of work repeated`, n1 ? `${n1.toFixed(1)} chips` : "never"]); notes.push(`With repeated work r, L (a0 + a1 (N - 1)) = C (r + (1 - r) / N)${ring ? "" : ", where a switch that adds has no N - 1 term"}. r is from simulating one of ${rep.ranks} chips on the reference chip, not this one.`); }
      }
    }
    if (!equations.length && q.latency === "a100") equations.push(...({ ep: ["T(N) = C + L (a0 + a1 (N-1) + bytes / ηB)", "tokens grow N times"], pp: ["T(N) = C + N (a0 + a1 + bytes / ηB)", "N batches at once, tokens grow N times"], dp: [waiting || r.grad ? "T(N) = C + one all-reduce of the gradients" : "T(N) = C", "tokens grow N times"] } as Record<string, string[]>)[q.mode] ?? []);
    const answer = ask?.result; if (answer?.ok && answer.rack) { const e = Number(answer.rack.rack.step_s), mine = q.latency === "a100" ? r.step : (price(ctx, { ...q, latency: "a100" }, q.n, q.cut, r.grad)?.step ?? NaN), off = mine / e - 1; rows.push(["Engine's rack run", `${s3(e)}${Math.abs(off) < 1e-6 ? ", the same" : `, ${(100 * off).toFixed(1)}% apart`}`]); } else if (ask) rows.push(["Engine's rack run", ask.state === "running" ? "running" : "failed, see below"]);
    if (answer && !answer.ok) notes.push(`The engine's own rack run stopped: ${answer.reason}. The numbers here use the same formulas on this chip's run.`);
    if (waiting) notes.push("The gradient bytes come from the engine's rack run. Until it answers, their all-reduce is missing from the time.");
    if (q.mode.endsWith("_tp")) notes.push("The engine prices one kind of cut at a time. This pair is put together here from its two formulas.");
    const sims = simulated(ctx, q).filter((x: any) => x.gpus === q.n);
    if (q.mode === "tp") notes.push(`This split is ideal: the chip's work is divided evenly${q.shape.kv_heads < q.cut ? `, although ${q.shape.kv_heads} key and value heads cannot be, so chips hold copies` : ""}. Simulating each chip's real share gives less. For Qwen4 on 16 chips it is 22 to 25%, against 59% for the ideal split.`);
    if (q.mode === "ep") notes.push("This keeps the whole one-chip step on every chip. Really a chip reads only its own experts, so expert parallel can beat 100%.");
    if (sims.length) { const e = sims.map((x: any) => 100 * x.scaling_efficiency); rows.push(["Simulated share", `${Math.round(Math.min(...e))} to ${Math.round(Math.max(...e))}%`]); notes.push("Simulated share: each chip's real work on the shipped 45 nm chip at batch 16 and 4,096 tokens, with the switch adding. The low end uses A100 latency and the high end GB200's."); }
    if (q.latency === "gb200") notes.push("Published latency was measured on GB200 with its own software. It has no all-to-all, so that one is an assumption.");
    else if (q.n > 4 && main) notes.push("The latency was fitted on 2 and 4 chips and carried to more.");
    if (scene && (scene.drawn as number) < (scene.of as number)) notes.push(`${scene.drawn} of ${scene.of} chips are drawn.`);
    if (o.back) notes.push(ctx.run?.phase === "train_bwd" ? "Backward: gradients cross the same cuts in the other direction." : "The backward pass is drawn only. The times are for the phase chosen at the top.");
    if (q.model.note) notes.push(q.model.note); notes.push("Sheets are to one scale. Their thickness, the chips and the gaps are not.", art);
    return { rows, equations: equations.length ? equations : undefined, notes, sources };
  },
  plot: {
    title: () => "Step time against chips", height: 170,
    note: (ctx, o) => { const q = setup(ctx, o); return `Blue: step. Grey: work and network.${simulated(ctx, q).length && sameWork(ctx) ? " Orange: each chip's real share simulated, reference chip." : ""}`; },
    draw: (c, w, h, ctx, o, _, css) => {
      const q = setup(ctx, o), one = chipOf(ctx, shapeOf(ctx)); c.fillStyle = css("--ink-3"); if (!one || !q.shape) { c.fillText("Waiting for this chip's own run", 8, 20); return; }
      const r0 = full(ctx, o).r, pts: Array<{ n: number; r: Priced }> = [], cap = ctx.all.collectives.domains[q.topology].gpus; for (let n = 1; n <= 128; n *= 2) { const cut = q.mode.endsWith("_tp") ? q.cut : q.mode === "tp" ? n : 1; if (n < cut || n > cap || (q.mode === "tp" ? refusal(q.shape, "tp", n) : q.mode === "pp_tp" ? refusal(q.shape, "pp", n / cut) : q.mode.endsWith("_tp") ? null : refusal(q.shape, q.mode as Strategy, n))) continue; const r = price(ctx, q, n, cut, r0?.grad ?? 0); if (r) pts.push({ n, r }); }
      if (!pts.length) { c.fillText("No chip count fits this split", 8, 20); return; }
      const sims = sameWork(ctx) ? simulated(ctx, q).filter((x: any) => x.latency === q.latency) : [], vals = [...pts.flatMap(({ r }) => [r.step, r.compute, r.comm]), ...sims.map((x: any) => x.step_s)].filter((v) => v > one.step * 1e-4), lo = Math.floor(Math.log10(Math.min(...vals))), hi = Math.ceil(Math.log10(Math.max(...vals))), L = 44, B = 24, T = 8, X = (n: number) => L + 8 + (Math.log2(n) / 7) * (w - L - 24), Y = (t: number) => h - B - ((Math.log10(Math.max(t, 10 ** lo)) - lo) / Math.max(1, hi - lo)) * (h - B - T);
      c.lineWidth = 1; c.strokeStyle = css("--rule"); c.textAlign = "right"; for (let e = lo; e <= hi; e++) { c.beginPath(); c.moveTo(L, Y(10 ** e)); c.lineTo(w - 8, Y(10 ** e)); c.stroke(); c.fillText(si(10 ** e, "s"), L - 6, Y(10 ** e) + 4); } c.textAlign = "center"; for (let n = 1; n <= 128; n *= 2) c.fillText(String(n), X(n), h - 7);
      const line = (f: (r: Priced) => number, colour: string, width: number, dash: number[] = []) => { c.setLineDash(dash); c.strokeStyle = css(colour); c.lineWidth = width; c.beginPath(); let on = false; for (const { n, r } of pts) { const v = f(r); if (v < 10 ** lo) continue; if (on) c.lineTo(X(n), Y(v)); else c.moveTo(X(n), Y(v)); on = true; } c.stroke(); c.setLineDash([]); };
      line((r) => r.compute, "--ink-3", 1.25); line((r) => r.comm, "--ink-3", 1.25, [4, 3]); line((r) => r.step, "--s1", 2); const here = pts.find((p) => p.n === q.n); if (here) { c.fillStyle = css("--s1"); c.beginPath(); c.arc(X(q.n), Y(here.r.step), 4, 0, 7); c.fill(); } c.fillStyle = css("--s2"); for (const x of sims) { c.beginPath(); c.arc(X(x.gpus), Y(x.step_s), 3.5, 0, 7); c.fill(); }
      c.textAlign = "left";
    },
  },
};
/** Seconds of all-reduce in the tensor half of a pipeline of groups. */
function rackTp(ctx: Ctx, q: Setup): number | null { const one = chipOf(ctx, shapeOf(ctx)); if (!one || !q.shape) return null; try { return rackStep(ctx.all.collectives, q.shape, one, q.cut, "tp", q.algo, { topology: q.topology, latency: q.latency }, WIDTH).comm; } catch { return null; } }
