import { createElement } from "react";
import type { StackView } from "../types";
import { TokenSheet, energyParts, lower, state } from "../sheets/token";

const ms = (v: number) => `${(v * 1e3).toPrecision(4)} ms`, pct = (v: number | null) => (v == null ? "not known" : `${(100 * v).toFixed(1)}%`);

export const view: StackView = {
  id: "token", order: 120, title: "One token", about: "One step of this run on a time axis: every operation, every resource it uses, and where one token's energy goes.", chip: true,
  options: { layer: 1, hbm: null, array: null },
  sheet: (ctx, o) => createElement(TokenSheet, { ctx, o }),
  controls(ctx, o, set) {
    const s = state(ctx, o); if (!s) return []; const f = (v: number) => `${(100 * v).toFixed(0)}%`;
    return [{ type: "slider" as const, label: "Layer", min: 0, max: Math.max(0, s.layers - 1), step: 1, value: Number(o.layer), set: (layer: number) => set({ layer }) },
      ...(s.h ? [{ type: "slider" as const, label: "HBM rate, of its pins", min: .1, max: 1, step: .01, value: s.h, format: f, set: (hbm: number) => set({ hbm }) }] : []), ...(s.a ? [{ type: "slider" as const, label: "Array rate, of peak", min: .1, max: 1, step: .01, value: s.a, format: f, set: (array: number) => set({ array }) }] : []),
      ...(s.changed ? [{ type: "check" as const, label: "Back to the engine's rates", value: false, set: () => set({ hbm: null, array: null }) }] : [])];
  },
  facts(ctx, o) {
    const s = state(ctx, o), d = ctx.data; if (!s) return { notes: ["Waiting for the first run."] };
    const by = new Map<string, number>(); for (const x of s.ops) by.set(x.bound, (by.get(x.bound) ?? 0) + x.time);
    return {
      warning: s.changed ? `A calculation on this run, not a new engine run: ${s.step < s.base ? "−" : "+"}${Math.abs((s.step / s.base - 1) * 100).toFixed(1)}% on the step. Energy per byte and per operation stays the same and standing power is charged for the new time.` : undefined,
      rows: [["Step", ms(s.step)], ["Tokens per step", s.tokens.toLocaleString()], ["Speed", `${(s.tokens / s.step).toFixed(1)} tok/s`], ["Energy per token", `${((1e3 * s.energy) / s.tokens).toFixed(1)} mJ`],
        ...s.busy.map((b): [string, string] => [`${b.name}: busy, sets the pace`, `${ms(b.t)}, ${ms(by.get(b.k) ?? 0)}`]), ["Fill, drain and latency", ms(s.rest)]],
      bars: { unit: "mJ", parts: energyParts(s).map(([k, v]) => [k, v * 1e3]) },
      equations: ["t_step = Σ_op ( max_b t(op, b) + rest )", `       = ${ms(s.step)}`, "t_roofline = max_b Σ_op t(op, b)", `           = ${ms(s.roof.t)}, ${lower(s.roof.name)}`, ...(s.mxu?.time_floor_s ? [`MFU = ${ms(s.mxu.time_floor_s)} at peak / ${ms(s.step)} = ${pct(s.mxu.time_floor_s / s.step)}`] : [])],
      notes: [
        "Operations of one name share one record in the engine's answer. A layer's bars are that record scaled to the layer's own time, which is exact when all layers are alike.",
        "The arrays run two number formats, one for attention and one for products with weights, each with its own peak.",
        `Check of the method: ${d.a100.model} decode on an A100, ${d.a100.points} points predicted before measurement, ${(100 * d.a100.median).toFixed(1)}% off in the median and ${(100 * d.a100.worst).toFixed(1)}% at worst. That is a GPU, not this chip.`,
      ],
      sources: ["Times, bytes and energy: this run, vlsr/evaluate.py and vlsr/roofline.py", "A100 check: data/validation/a100_vllm_graph.json, the held-out set", "S. Williams, A. Waterman and D. Patterson, Roofline, Communications of the ACM 52(4), 2009. https://doi.org/10.1145/1498765.1498785", ...d.published.map((p: any) => `${p.cite}. "${p.quote}"`)],
    };
  },
};
