import type { Control, Ctx, Facts, Opt, OpRow, StackView } from "../types";
import { buildArray, type ArrayScene } from "../scenes/array";
import { fill, plan, skewBits, type ArrayCfg, type Job } from "../scenes/arraysim";
import { chip } from "../scenes/chip";

type Size = { m: number; k: number; n: number; copies: number; fmt: string };
const N = (v: number, d = 0) => v.toLocaleString("en-US", { maximumFractionDigits: d }), X = (s: Size) => `${N(s.m)} × ${N(s.k)} × ${N(s.n)}`;
const DESIGNS: Array<[string, string]> = [["32x32", "32 × 32, 32 arrays"], ["64x32", "64 × 32, 16 arrays"], ["64x64", "64 × 64, 8 arrays"], ["32x128", "32 × 128, 8 arrays"], ["128x32", "128 × 32, 8 arrays"], ["128x64", "128 × 64, 4 arrays"], ["128x128", "128 × 128, 2 arrays"]];
const WHO: Record<string, string> = { "compute:mxu": "the arrays", "memory:local": "local SRAM", "memory:sram": "shared SRAM", "memory:hbm": "HBM", "link:logic_controller_to_bank": "the bus", "link:hbm_attachment": "the HBM link", "compute:vpu": "vector units" };

/** Size of each operation in this run. The run gives names; vlsr/stack/steps/_array_ops.py gives sizes for the bundled models. */
export function sizes(ctx: Ctx): Array<{ id: string; size: Size; row: OpRow | null }> {
  const d = ctx.data, table = d?.ops?.[ctx.workload.model]?.[ctx.workload.phase] as Record<string, any[]> | undefined; if (!table) return [];
  const { batch: b, context: c } = ctx.workload, near = (list: number[], v: number) => list.reduce((a, x) => (Math.abs(Math.log(x / v)) < Math.abs(Math.log(a / v)) ? x : a), list[0]), at = d.batches.indexOf(near(d.batches, b)) * d.contexts.length + d.contexts.indexOf(near(d.contexts, c));
  const val = (x: any) => (x === "b" ? b : x === "c" ? c : x === "bc" ? b * c : Array.isArray(x) ? x[at] : x), rows = ctx.run?.operations.by_name ?? [];
  return Object.entries(table).flatMap(([id, t]) => { const [m, k, n, copies] = t.slice(0, 4).map(val), row = rows.find((r) => r.name === id || r.name === `${id}.gemm_epilogue`) ?? (id === "qk" || id === "pv" ? rows.find((r) => r.name === "attention") ?? null : null); return m && t[4] !== "fp32" ? [{ id, size: { m, k, n, copies, fmt: t[4] }, row }] : []; }).sort((a, z) => (z.row?.time_s ?? 0) - (a.row?.time_s ?? 0));
}
const OWN = "own";
function chosen(ctx: Ctx, o: Opt) {
  const all = sizes(ctx), pick = o.op === OWN ? null : all.find((s) => s.id === o.op) ?? all.find((s) => s.id === "experts.gate_up" || s.id === "mlp.gate_up") ?? all[0] ?? null;
  return pick ?? { id: OWN, row: null, size: { m: 2 ** o.m, k: 2 ** o.k, n: 2 ** o.n, copies: 1, fmt: "int8" } as Size };
}
function setup(ctx: Ctx, o: Opt) {
  const c = chip(ctx), op = chosen(ctx, o), s = op.size, bf = s.fmt !== "int8", cols = bf ? c.shape[1] / 2 : c.shape[1], os = c.flow === "output_stationary";
  const cfg: ArrayCfg = { rows: c.shape[0], cols, flow: c.flow, buffer: c.buffer, loader: o.loader, load: c.load, hop: bf ? 3 : 1, busBytes: c.bus, sumBytes: o.sram ? c.sums : Infinity, bytesPerWeight: bf ? 2 : 1 };
  const panels = s.copies * Math.ceil(s.n / cols) * (os ? Math.ceil(s.m / c.shape[0]) : 1), used = Math.min(c.count, panels), each = Math.ceil(panels / c.count);
  const job: Job = { m: os ? Math.min(s.m, c.shape[0]) : s.m, k: s.k, n: Math.min(s.n, cols), copies: each };
  return { c, op, s, cfg, job, panels, used, each, p: plan(cfg, job) };
}

const live: { paint?: () => void } = {};
let kept: { key: string; scene: ArrayScene } | null = null;

function facts(ctx: Ctx, o: Opt): Facts {
  const { c, op, s, cfg, used, p } = setup(ctx, o), d = ctx.data, os = c.flow === "output_stationary", cyc = p.wall, per = s.m * s.k * s.n * s.copies / (c.count * cfg.rows * cfg.cols * cyc), us = c.hz ? (cyc / c.hz) * 1e6 : null;
  if (o.page === "designs") {
    const own = Boolean(d.recorded?.[ctx.workload.model]?.["64x64"]), r = d.recorded?.[own ? ctx.workload.model : "qwen4_35b_a3b"], b = String([1, 16, 64].includes(ctx.workload.batch) ? ctx.workload.batch : 16), names: Array<[string, string]> = [...DESIGNS, ["output_stationary", "64 × 64, output-stationary"], ["1 row", "64 × 64, 1 row loaded per cycle"], ["double", "64 × 64, drained every block"]];
    return { rows: r ? names.filter(([k]) => r[k] && b in r[k]).map(([k, t]) => [t, r[k][b] === null ? "refused" : `${N(r[k][b])} tok/s`]) : [], notes: [r ? `${own ? "" : "There are none for this model, so these are Qwen4-35B-A3B. "}Recorded engine runs of this chip at batch ${b}, 4,096 context, decode, 25 °C. Every design has 32,768 int8 multipliers. Pick one above to run it now.` : "No recorded runs for this model. Pick a design above to run it now.", "No mesh above 64 rows was routed: larger ones are composed from our routed 8 × 8 block."], sources: ["docs/results/arch_arrays.json, written by tools/array_sweep.py"] };
  }
  if (o.page === "art") return { rows: [["This chip", `${c.count} of ${c.shape[0]} × ${c.shape[1]}, ${c.hz ? N(c.hz / 1e6) : "–"} MHz`], ...d.published.map((x: any) => [`${x.maker} ${x.part}, ${x.year}, ${x.node}`, `${x.size}, ${N(x.mhz)} MHz`])], notes: ["Ours is a 45 nm open cell library, so its clock is lower. Later TPU papers give no array size.", "The TPU hides weight loading the way this array does, with a second weight register in each cell. It shifts one row in per cycle; this chip file writes several."], sources: d.published.map((x: any) => `${x.part}: ${x.source}`) };
  if (o.page === "check") {
    const one: ArrayCfg = { ...cfg, rows: 64, cols: 64, hop: 1, bytesPerWeight: 1, busBytes: Infinity, sumBytes: Infinity, loader: "wave" };
    return { rows: d.scalesim.slice(0, 6).map(([m, k, n, ws, so]: number[]) => { const sim = os ? so : ws, our = plan({ ...one, load: os ? one.load : 1, buffer: "single" }, { m, k, n }).cycles, now = plan({ ...one, buffer: "pipelined", load: 32 }, { m, k, n }).cycles; return [`${N(m)} × ${N(k)} × ${N(n)}`, os ? `${N(sim)} / ${N(our)}` : `${N(sim)} / ${N(our)} / ${N(now)}`]; }),
      notes: [os ? "Cycles: SCALE-Sim, then this simulation. SCALE-Sim fills and empties the array for every block, and we start the next block at once. Neither charges the last block's sums for shifting out." : "Cycles: SCALE-Sim, this simulation set up the same way (one weight register, one row per cycle), and this chip (32 rows, overlapped).", "SCALE-Sim never overlaps blocks, so it is the cost of not having the second weight register and the wave. Its bandwidth model was set to supply every request on time.", "The simulation multiplies real matrices in the tests and gets the exact product. Starting blocks one cycle sooner gives wrong answers."], sources: ["SCALE-Sim v3.0.0, Raj et al., ISPASS 2025, arXiv:2504.15377, run on 64 × 64", "tests/test_stack_compute.py"] };
  }
  const sum = p.sumsLimit ? p.sumsLimit / p.blocks : 0, parts: Array<[string, number]> = [...p.interval.parts, ...(sum ? [["Sums in local SRAM", sum] as [string, number]] : [])], busy = `${(100 * per).toFixed(per < 0.1 ? 1 : 0)}%`;
  const wait = p.sumsLimit > p.cycles ? "sums in local SRAM" : p.interval.why, flat = cfg.loader === "flat" && !os && cfg.buffer === "pipelined", kb = skewBits(cfg);
  return {
    bars: { unit: "cycles", parts },
    rows: [["Matrix product", X(s)], ...(s.copies > 1 ? [["Copies", N(s.copies)] as [string, string]] : []), ["Number format", s.fmt], ["Arrays used", `${used} of ${c.count}`], ["Blocks per array", N(p.blocks)], ["Average cycles per block", N(p.wall / p.blocks, 1)], ["Held back by", wait], ["Multipliers busy", busy], ["Time, this simulation", us ? `${N(us, 2)} µs` : "run to see"], ...(op.row ? [["Time, engine", `${N((op.row.time_s / op.row.count) * 1e6, 2)} µs`], ["Engine says it waits on", WHO[op.row.bound_by] ?? op.row.bound_by]] as Array<[string, string]> : [])],
    warning: flat ? `If the loader writes all ${cfg.cols} columns at once, a new block can start only every ${N(p.interval.cycles)} cycles. The engine does not model this.` : undefined,
    equations: os ? ["block = rows of A × columns of B", `start to start = max(K, rows)`, `last cell = rows + columns − 2 = ${fill(cfg)} later`] : ["block = rows × columns of weights", `start to start = max(M, load${Number.isFinite(cfg.busBytes) ? ", bus" : ""})`, `last cell = ${cfg.hop > 1 ? `${cfg.hop} × (rows − 1) + columns − 1` : "rows + columns − 2"} = ${fill(cfg)} later`, "sums = 8 bytes × M × columns per block"],
    notes: [
      op.id === OWN ? "Your own size: it is not part of the model." : op.row?.name === "attention" ? "The engine's time is for all of attention, which joins two products and the softmax." : `One of ${N(op.row?.count ?? 1)} in this step. Rows of A × inner × columns of B.`,
      ...(os ? [] : [cfg.loader === "wave" ? `The loader is delayed cell by cell to follow the wave. Those delays would take ${N(kb / 1e6, 2)} million register bits per array, ${N((kb * d.flop_um2) / 1e6, 1)} mm² of 45 nm flip-flops, which the engine does not count.` : "The loader setting is only in this drawing: the chip file has no such choice."]),
      "Blocks start on whole cycles here. The engine divides bytes by bandwidth, so its times can be a little shorter.",
      "Weights are assumed to be on the chip in time. When the engine says HBM, that wait is not drawn.",
    ],
    sources: ["Sizes: workloads.builders for this model", "Clock, bus and SRAM rates: this run", d.wave, "Second weight register: PE.scala in ucb-bar/gemmini, and vlsr/logic.py"],
  };
}

export const view: StackView = {
  id: "array", order: 30, title: "Systolic array", about: "One array multiplying one operation of this run, clock by clock. Blue and green are alternate blocks of weights; yellow cells are being loaded.", chip: true,
  options: { op: "", speed: 14, loader: "wave", sram: true, m: 4, k: 9, n: 7, page: "op" },
  build: (ctx, o) => {
    const { cfg, job } = setup(ctx, o), key = JSON.stringify([cfg, job], (_, v) => (v === Infinity ? "inf" : v)), scene = buildArray(cfg, job, { speed: o.speed }, live, kept?.key === key ? kept.scene : undefined);
    kept = { key, scene }; return scene;
  },
  controls: (ctx, o, set) => {
    const c = chip(ctx), all = sizes(ctx), op = chosen(ctx, o), now = `${c.shape[0]}x${c.shape[1]}`, sel = (label: string, options: Array<[string | number, string]>, value: string | number, f: (v: string) => void): Control => ({ type: "select", label, options, value, set: f });
    const own: Control[] = op.id === OWN ? ([["m", "Rows of A (M)", 12], ["k", "Inner size (K)", 13], ["n", "Columns of B (N)", 13]] as const).map(([key, label, max]) => ({ type: "slider", label, min: 0, max, step: 1, value: o[key], format: (v: number) => N(2 ** v), set: (v: number) => set({ [key]: v }) })) : [];
    return [
      sel("Details", [["op", "This operation"], ["designs", "Other array designs"], ["art", "State of the art"], ["check", "Check against SCALE-Sim"]], o.page, (page) => set({ page })),
      sel("Operation", [...all.map((s) => [s.id, `${s.id}  ${X(s.size)}`] as [string, string]), [OWN, "Your own size"]], op.id, (v) => set({ op: v })), ...own,
      sel("Array shape", DESIGNS.some(([k]) => k === now) ? DESIGNS : [[now, `${c.shape[0]} × ${c.shape[1]}, ${c.count} arrays`], ...DESIGNS], now, (v) => { const [r, k] = v.split("x").map(Number); ctx.edit([["compute.arrays.shape", [r, k]], ["compute.arrays.count", 32768 / r / k], ...(c.load > r ? [["compute.arrays.weight_load.rows_per_cycle", r] as [string, unknown]] : [])]); }),
      sel("Dataflow", [["weight_stationary", "Weights stay"], ["output_stationary", "Sums stay"]], c.flow, (v) => ctx.edit([["compute.arrays.dataflow", v]])),
      ...(c.flow === "output_stationary" ? [] : [
        sel("Rows loaded per cycle", [1, 2, 4, 8, 16, 32].filter((n) => n <= c.shape[0]).map((n) => [n, String(n)]), c.load, (v) => ctx.edit([["compute.arrays.weight_load.rows_per_cycle", Number(v)], ["compute.arrays.weight_load.mode", "broadcast"]])),
        sel("Weight registers", [["pipelined", "Two, blocks overlap"], ["double", "Two, drain every block"], ["single", "One"]], c.buffer, (v) => ctx.edit([["compute.arrays.weight_load.buffer", v]])),
        sel("Weights arrive", [["wave", "With the wave (engine)"], ["flat", "All columns at once"]], o.loader, (loader) => set({ loader })), { type: "check", label: "Wait for the SRAM that holds the sums", value: o.sram, set: (sram: boolean) => set({ sram }) } as Control,
      ]),
    ];
  },
  tools: (_, o, set) => [
    { type: "slider", label: "Speed", min: 0, max: 60, step: 1, value: o.speed, set: (speed) => set({ speed }) },
  ],
  facts,
  plot: {
    title: () => "Blocks passing through the array", height: 178,
    draw: (c, w, h, ctx, o, scene, css) => {
      const s = scene as ArrayScene | null; if (!s?.sim) return;
      const ink = css("--ink-3"), strong = css("--ink"), rule = css("--rule-strong"), { cfg } = setup(ctx, o), F = fill(cfg), colours = ["#3f78dd", "#22a394"], top = 18, mid = 104, L = 34;
      live.paint = () => {
        const { sim } = s, len = cfg.flow === "output_stationary" ? sim.j.k : sim.j.m, span = Math.max(2.6 * sim.T, 1.5 * F, 60), px = (w - L) / span, x0 = sim.cycle - span * 0.6, sx = (t: number) => L + (t - x0) * px, sy = (hop: number) => top + (hop / Math.max(1, F)) * (mid - top);
        c.clearRect(0, 0, w, h); c.save(); c.beginPath(); c.rect(L, top, w - L, mid - top); c.clip();
        for (let b = Math.max(0, Math.floor((x0 - F - sim.start0 - len) / sim.T)); b < sim.blocks; b++) { const a = sim.startOf(b); if (a > x0 + span) break; c.fillStyle = colours[b & 1]; c.beginPath(); c.moveTo(sx(a), sy(0)); c.lineTo(sx(a + len), sy(0)); c.lineTo(sx(a + len + F), sy(F)); c.lineTo(sx(a + F), sy(F)); c.fill(); }
        c.restore(); c.strokeStyle = rule; c.strokeRect(L + 0.5, top + 0.5, w - L - 1, mid - top); c.strokeStyle = strong; c.beginPath(); c.moveTo(sx(sim.cycle), top - 4); c.lineTo(sx(sim.cycle), mid + 4); c.stroke();
        c.fillStyle = ink; c.textAlign = "right"; c.fillText("first", L - 4, top + 9); c.fillText("last", L - 4, mid - 1); c.textAlign = "left";
        c.fillStyle = strong; c.fillText(`Cycle ${N(sim.wall)}, block ${N(Math.min(sim.blocks, Math.max(1, Math.floor((sim.cycle - sim.start0) / sim.T) + 1)))} of ${N(sim.blocks)}${sim.stalled ? ", waiting for SRAM" : sim.cycle < sim.start0 ? ", loading" : sim.cycle > sim.startOf(sim.blocks - 1) + len ? ", draining" : ""}`, L, 10);
        const base = h - 16, high = 40, W = s.trace.length, step = (w - L) / W, full = cfg.rows * cfg.cols; c.strokeStyle = rule; c.beginPath(); c.moveTo(L, base + 0.5); c.lineTo(w, base + 0.5); c.stroke();
        for (let i = 0; i < W && s.seen.from + i < sim.wall; i++) { const v = s.trace[i]; c.fillStyle = v < 0 ? "#e3b04b" : "#6f86ad"; const y = v < 0 ? high * 0.12 : (high * v) / full; c.fillRect(L + i * step, base - y, step + 0.3, y); }
        c.fillStyle = ink; c.textAlign = "right"; c.fillText("100%", L - 4, base - high + 8); c.fillText("0", L - 4, base); c.textAlign = "left"; c.fillText(`Cells busy, last ${W} cycles. Yellow: waiting for SRAM.`, L, h - 3);
      };
      live.paint();
    },
    note: () => "Up to down is the distance from the first cell to the last. The vertical line is now.",
  },
};
