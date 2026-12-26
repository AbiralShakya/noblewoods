import { createElement } from "react";
import type { StackView } from "../types";
import { CircuitSheet } from "../sheets/circuit";

const times = (v: number) => `× ${v.toFixed(2)}`;

export const view: StackView = {
  id: "circuit", order: 0, title: "Replace a block", about: "One block of this chip replaced by yours, over the step on screen.", chip: true,
  options: { block: "mac:bf16", energy: 0.7, period: 0.8 },
  sheet: (ctx, o) => createElement(CircuitSheet, { ctx, o }),
  controls: (ctx, o, set) => [
    { type: "select", label: "Block", options: ctx.data.blocks.map((b: any) => [b.id, b.name]), value: o.block, set: (block) => set({ block }) },
    { type: "slider", label: "Energy, times ours", min: 0, max: 1.5, step: 0.05, value: o.energy, format: times, set: (energy) => set({ energy }) },
    ...(ctx.data.blocks.find((b: any) => b.id === o.block)?.timed ? [{ type: "slider" as const, label: "Period, times ours", min: 0.2, max: 1.5, step: 0.05, value: o.period, format: times, set: (period: number) => set({ period }) }] : []),
  ],
};
