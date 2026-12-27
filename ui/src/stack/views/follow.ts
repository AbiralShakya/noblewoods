import { createElement } from "react";
import type { StackView } from "../types";
import { FollowSheet, batchOf, stepOf } from "../sheets/follow";

const times = (v: number) => `× ${v.toFixed(2)}`;
const STEPS: Array<[string, string]> = [["forward", "Forward pass"], ["backward", "Backward pass"], ["training", "Training step"], ["generating", "Generating, one token"], ["prompt", "Reading a prompt"]];

export const view: StackView = {
  id: "follow", order: 0.5, title: "Follow a change", about: "One change, from the circuit or the operation to one chip and to hundreds.",
  options: { what: "attention", faster: 20, energy: 0.7, period: 0.8, step: "", chip: "", batch: 0 },
  sheet: (ctx, o) => createElement(FollowSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const circuit = ctx.data.circuits.some(([id]: [string]) => id === o.what), timed = ctx.data.timed.includes(o.what);
    return [
      // Circuits go into our own designs: what a published chip's blocks are is not published.
      { type: "select", label: "Change", options: [...ctx.data.parts, ...ctx.data.circuits], value: o.what, set: (what) => set({ what, ...(ctx.data.circuits.some(([id]: [string]) => id === what) ? { chip: "" } : {}) }) },
      ...(circuit ? [
        { type: "slider" as const, label: "Energy, times ours", min: 0, max: 1.5, step: 0.05, value: o.energy, format: times, set: (energy: number) => set({ energy }) },
        ...(timed ? [{ type: "slider" as const, label: "Period, times ours", min: 0.2, max: 1.5, step: 0.05, value: o.period, format: times, set: (period: number) => set({ period }) }] : []),
      ] : [{ type: "slider" as const, label: "Assume it is faster by", min: 5, max: 300, step: 5, value: o.faster, unit: "%", set: (faster: number) => set({ faster }) }]),
      ...(circuit ? [] : [{ type: "select" as const, label: "Chip", options: ctx.data.chips, value: o.chip, set: (chip: string) => set({ chip }) }]),
      { type: "select", label: "Step", options: STEPS, value: o.step || stepOf(ctx.workload.phase), set: (step) => set({ step }) },
      { type: "select", label: "Sequences on a chip", options: [...new Set([1, 2, 4, 8, 16, o.batch || batchOf(o.step, ctx.workload)])].sort((a, b) => a - b).map(String).map((b): [string, string] => [b, b]), value: String(o.batch || batchOf(o.step, ctx.workload)), set: (batch) => set({ batch: Number(batch) }) },
    ];
  },
};
