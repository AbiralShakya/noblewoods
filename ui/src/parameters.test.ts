import { describe, expect, it } from "vitest";
import { cleanLabel, defaultSweep, isChipSpec, panelGroups, sweepMenu, sweepValuesFor } from "./parameters";
import type { Assumption } from "./types";

const yaml = (hw: string, workload: Record<string, unknown> = {}) =>
  `hardware:\n  extends: ${hw}\nworkload:\n${Object.entries({ model: "qwen3_8b", phase: "decode", batch: 1, context: 4096, ...workload }).map(([k, v]) => `  ${k}: ${v}`).join("\n")}\n`;
const setting = (path: string, value: unknown, over: Partial<Assumption> = {}): Assumption => ({ path, label: path, value, ...over });

const WORKLOAD = [
  setting("workload.model", "qwen3_8b", { options: ["qwen3_8b", "llama3_1_8b"] }),
  setting("workload.phase", "decode", { options: ["decode", "prefill"] }),
  setting("workload.context", 4096, { options: [512, 4096, 32768], impact_label: "context 4096→8192: -24% tok/s" }),
  setting("workload.batch", 64, { options: [1, 64, 128] }),
];
const FABRIC = [
  ...WORKLOAD,
  setting("hardware.extends", "fabric_hbm", { options: ["fabric_hbm", "fabric_edge"] }),
  setting("workload.parallelism.tp", 4, { options: [1, 2, 4, 8] }),
  setting("hardware.logic.fold_pipelining", "none", { options: ["none", "pipelined"], impact_label: "fold pipelining none→pipelined: +49% tok/s" }),
  setting("hardware.logic.split_reduction", false, { options: [false, true] }),
];
const paths = (groups: Array<{ options?: Array<{ value: string }>; items?: Assumption[] }>) => groups.flatMap((g) => g.items?.map((a) => a.path) ?? g.options!.map((o) => o.value));

describe("the Parameters panel", () => {
  it("lists only what the workload strip does not already set", () => {
    expect(paths(panelGroups(FABRIC))).toEqual(["workload.parallelism.tp", "hardware.logic.fold_pipelining", "hardware.logic.split_reduction"]);
  });

  it("is empty for a bundled chip, which is why it is not shown for one", () => {
    expect(panelGroups(WORKLOAD)).toEqual([]);
    expect([isChipSpec(yaml("chip:nw45_vlsr")), isChipSpec(yaml("fabric_hbm")), isChipSpec(yaml("nvidia_b200"))]).toEqual([true, false, false]);
  });
});

describe("the Sweep menu", () => {
  it("offers a bundled chip everything in its strip, in that order, with what one step does", () => {
    const [group] = sweepMenu([...WORKLOAD].reverse());
    expect(group.options).toEqual([
      { value: "workload.model", label: "Model", sub: "Featured and imported models on this design" },
      { value: "workload.phase", label: "Phase", sub: "Decode and prefill side by side" },
      { value: "workload.context", label: "Context length", sub: "4K→8K: -24% tok/s" },
      { value: "workload.batch", label: "Batch size", sub: undefined },
    ]);
  });

  it("offers a fabric its hardware too, but nothing with only one value to try", () => {
    expect(paths(sweepMenu(FABRIC))).toEqual([
      "workload.model", "workload.phase", "workload.context", "workload.batch", "workload.parallelism.tp", "hardware.logic.fold_pipelining", "hardware.logic.split_reduction",
    ]);
    expect(sweepMenu([setting("hardware.logic.array_count", 8, { sweepable: false }), setting("hardware.name", "x")])).toEqual([]);
  });

  it("starts with what binds first: batch for decode, prompt length for prefill", () => {
    expect(defaultSweep(yaml("fabric_hbm"))).toEqual({ param: "workload.batch", values: [1, 2, 4, 8, 16, 32, 64] });
    expect(defaultSweep(yaml("fabric_hbm", { phase: "prefill", context: 4096 })).param).toBe("workload.context");
    // SRAM-only chips run out of memory at larger batches.
    expect(defaultSweep(yaml("groq_tsp")).values).toEqual([1, 2, 4, 8]);
  });

  it("always includes the value the design has now", () => {
    expect(defaultSweep(yaml("fabric_hbm", { batch: 24 })).values).toContain(24);
    expect(defaultSweep(yaml("fabric_hbm", { phase: "prefill", context: 6000 })).values).toContain(6000);
  });
});

it("tries values around a number and says nothing where no range makes sense", () => {
  expect(sweepValuesFor(setting("x", 8))).toEqual([2, 4, 6, 8, 12, 16, 32]);
  expect(sweepValuesFor(setting("x", 1))).toEqual([1, 2, 4]);
  expect(sweepValuesFor(setting("x", 0.5, { min: 0, max: 1 }))).toHaveLength(7);
  expect([sweepValuesFor(setting("x", 0)), sweepValuesFor(setting("x", "shift_chain"))]).toEqual([[], []]);
});

it("names settings in words", () => {
  expect(cleanLabel("workload.parallelism.tp", "workload.parallelism.tp")).toBe("Tensor parallel");
  expect(cleanLabel("hardware.logic.new_knob", "hardware.logic.new_knob")).toBe("New knob");
});
