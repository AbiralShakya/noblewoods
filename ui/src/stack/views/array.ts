import type { Control, Ctx, Facts, Opt, OpRow, StackView } from "../types";
import { createElement } from "react";
import { ArraySheet, arrivesOf, plan, type Picked } from "../sheets/array";
import { chip } from "../scenes/chip";
import { kindOf } from "../../workbench/focus";

type Size = { m: number; k: number; n: number; copies: number; fmt: string };
const N = (v: number, d = 0) => v.toLocaleString("en-US", { maximumFractionDigits: d }), X = (s: Size) => `${N(s.m)} × ${N(s.k)} × ${N(s.n)}`;
const DESIGNS: Array<[string, string]> = [["32x32", "32 × 32, 32 arrays"], ["64x32", "64 × 32, 16 arrays"], ["64x64", "64 × 64, 8 arrays"], ["32x128", "32 × 128, 8 arrays"], ["128x32", "128 × 32, 8 arrays"], ["128x64", "128 × 64, 4 arrays"], ["128x128", "128 × 128, 2 arrays"]];

/** Size of each operation in this run. The run gives names; vlsr/stack/steps/_array_ops.py gives sizes for the bundled models. */
export function sizes(ctx: Ctx): Array<{ id: string; size: Size; row: OpRow | null }> {
  const d = ctx.data, table = d?.ops?.[ctx.workload.model]?.[ctx.workload.phase] as Record<string, any[]> | undefined; if (!table) return [];
  const { batch: b, context: c } = ctx.workload, near = (list: number[], v: number) => list.reduce((a, x) => (Math.abs(Math.log(x / v)) < Math.abs(Math.log(a / v)) ? x : a), list[0]), at = d.batches.indexOf(near(d.batches, b)) * d.contexts.length + d.contexts.indexOf(near(d.contexts, c));
  const val = (x: any) => (x === "b" ? b : x === "c" ? c : x === "bc" ? b * c : Array.isArray(x) ? x[at] : x), rows = ctx.run?.operations.by_name ?? [];
  return Object.entries(table).flatMap(([id, t]) => { const [m, k, n, copies] = t.slice(0, 4).map(val), row = rows.find((r) => r.name === id || r.name === `${id}.gemm_epilogue`) ?? (id === "qk" || id === "pv" ? rows.find((r) => r.name === "attention") ?? null : null); return m && t[4] !== "fp32" ? [{ id, size: { m, k, n, copies, fmt: t[4] }, row }] : []; }).sort((a, z) => (z.row?.time_s ?? 0) - (a.row?.time_s ?? 0));
}
const OWN = "own";
/** Of a kind of operation, the one with the most multiply-adds: what a page shows until the run says which takes longest. */
const mine = (all: ReturnType<typeof sizes>, kind: string) => { const work = (s: Size) => s.m * s.k * s.n * s.copies; return all.filter((s) => kindOf(s.id) === kind).sort((a, z) => work(z.size) - work(a.size))[0]; };
export function chosen(ctx: Ctx, o: Opt): Picked {
  const all = sizes(ctx), pick = o.op === OWN ? null : all.find((s) => s.id === o.op) ?? (o.kind ? mine(all, o.kind) : undefined) ?? all.find((s) => s.id === "experts.gate_up" || s.id === "mlp.gate_up") ?? all[0] ?? null;
  return pick ?? { id: OWN, row: null, size: { m: 2 ** o.m, k: 2 ** o.k, n: 2 ** o.n, copies: 1, fmt: "int8" } as Size };
}

function facts(ctx: Ctx, o: Opt): Facts {
  const op = chosen(ctx, o), p = plan(ctx, op), d = ctx.data, us = (clk: number) => (p.hz ? `${N((clk / p.hz) * 1e6, 1)} µs` : "–"), row = op.row, engine = row?.terms_s?.["compute:mxu"];
  return {
    rows: [["Tiles on each array", N(p.tiles)], ["Tiles between drains", N(p.run)], ["Tile to tile", `${N(p.T, 1)} clocks`], ["Set by", p.why], ["Fill and drain", `${N(p.fill)} clocks`], ["Array time", us(p.arrayClk)], ["Partial-sum time", us(p.sumsClk)], ...(engine && row ? [["Array time, engine", `${N((engine / row.count) * 1e6, 1)} µs`], ["Operation, engine", `${N((row.time_s / row.count) * 1e6, 1)} µs`]] as Array<[string, string]> : [])],
    equations: p.os ? ["T = max(K, R)", "array = tiles × T + output folds × fill"] : ["load = R / rows a clock", "T_array = max(M, load)", "sums = 8 B × M × C × (F − 1) / F / port", "array = F × T_array + fill, per output fold", "operation = max(array, sums, bus)"],
    notes: [
      row?.name === "attention" ? "Attention is one kernel: this product, the softmax, and the other product. Its array term in the engine covers both products, which have the same number of tiles, and each drains once per pass of queries." : "One output fold is C columns of the result. It takes F = K / R tiles, which add into the same sums, and then the array drains once.",
      "The bands are the closed form. A register-by-register simulation of the array gives the same clocks, and starting tiles one clock sooner gives wrong products (tests/test_stack_compute.py). SCALE-Sim v3 agrees to one clock in a whole run when it is set to one weight register and one row a clock.",
      "The drawing spaces tiles evenly at the slowest resource. The engine takes the larger of the two totals, which needs a small buffer for sums between the array and the SRAM. That buffer is not in the area.",
      "No mesh above 8 × 8 was routed. Larger ones are composed from the routed block.",
    ],
    sources: ["Sizes: workloads.builders for this model", "Clock, bus and SRAM rates: this run", "Fill rule and folds: vlsr/mappers/accelforge.py", "Delay registers of the skewed loader: vlsr/weight_arrival.py", d.wave, ...d.published.map((x: any) => `${x.part}: ${x.source}. "${x.quote}"`), "SCALE-Sim v3.0.0, Raj et al., ISPASS 2025, arXiv:2504.15377", "Cell registers: PE.scala, ucb-bar/gemmini"],
  };
}

export const view: StackView = {
  id: "array", order: 30, title: "Systolic array", about: "One operation of this run on one array: when each cell works, which resource spaces the tiles, and what crosses the array's edges.", chip: true,
  options: { op: "", m: 4, k: 12, n: 12 },
  sheet: (ctx, o) => { const op = chosen(ctx, o); return createElement(ArraySheet, { ctx, op, p: plan(ctx, op) }); },
  controls: (ctx, o, set) => {
    const c = chip(ctx), all = sizes(ctx), op = chosen(ctx, o), now = `${c.shape[0]}x${c.shape[1]}`, sel = (label: string, options: Array<[string | number, string]>, value: string | number, f: (v: string) => void): Control => ({ type: "select", label, options, value, set: f });
    const own: Control[] = op.id === OWN ? ([["m", "Rows of A (M)", 12], ["k", "Inner size (K)", 13], ["n", "Columns of B (N)", 13]] as const).map(([key, label, max]) => ({ type: "slider", label, min: 0, max, step: 1, value: o[key], format: (v: number) => N(2 ** v), set: (v: number) => set({ [key]: v }) })) : [];
    return [
      sel("Operation", [...all.map((s) => [s.id, `${s.id}  ${X(s.size)}`] as [string, string]), [OWN, "Another size"]], op.id, (v) => set({ op: v })), ...own,
      sel("Array shape", DESIGNS.some(([k]) => k === now) ? DESIGNS : [[now, `${c.shape[0]} × ${c.shape[1]}, ${c.count} arrays`], ...DESIGNS], now, (v) => { const [r, k] = v.split("x").map(Number); ctx.edit([["compute.arrays.shape", [r, k]], ["compute.arrays.count", 32768 / r / k], ...(c.load > r ? [["compute.arrays.weight_load.rows_per_cycle", r] as [string, unknown]] : [])]); }),
      sel("Dataflow", [["weight_stationary", "Weights stay"], ["output_stationary", "Sums stay"]], c.flow, (v) => ctx.edit([["compute.arrays.dataflow", v]])),
      ...(c.flow === "output_stationary" ? [] : [
        sel("Rows loaded per clock", [1, 2, 4, 8, 16, 32].filter((n) => n <= c.shape[0]).map((n) => [n, String(n)]), c.load, (v) => ctx.edit([["compute.arrays.weight_load.rows_per_cycle", Number(v)], ["compute.arrays.weight_load.mode", "broadcast"]])),
        sel("Weight loader", [["skewed", "Skewed with the wave"], ["together", "A row in all columns at once"], ["dot_tiles", "8 × 8 dot-product tiles"]], arrivesOf(ctx), (v) => ctx.edit([["accuracy.weight_load", v]])),
        sel("Weight registers", [["pipelined", "Two, tiles overlap"], ["double", "Two, drain every tile"], ["single", "One"]], c.buffer, (v) => ctx.edit([["compute.arrays.weight_load.buffer", v]])),
      ]),
    ];
  },
  facts,
};
