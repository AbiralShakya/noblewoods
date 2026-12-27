import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CategorySweep, rankPoints } from "./components/CategorySweep";
import { EdaSweepPlot } from "./components/EdaWaveformPlot";
import { MetricsStrip } from "./components/Kpis";
import { WorkloadStrip } from "./components/TopBar";
import { baselineGap } from "./feasibility";
import { MAX_SWEEP, activeSweep, atValue, currentValue, modelsToSweep, sweptSetting, valueName, type Names } from "./parameters";
import { sweepKey } from "./results";
import type { ModelEntry, SweepPoint, SweepResponse, SweepValue } from "./types";

const none = () => undefined;
const yaml = (workload: Record<string, unknown> = {}, hw = "chip:nw45_vlsr") =>
  `hardware:\n  extends: ${hw}\nworkload:\n${Object.entries({ model: "qwen3_8b", phase: "decode", batch: 1, context: 4096, ...workload }).map(([k, v]) => `  ${k}: ${v}`).join("\n")}\n`;
const MODELS: ModelEntry[] = [
  { id: "muse", name: "Muse-Glimmer", featured: true }, { id: "qwen4", name: "Qwen4-35B", featured: true },
  { id: "qwen3_8b", name: "Qwen3-8B", path: "models/qwen3_8b.yaml" }, { id: "old", name: "Old-1B" },
];
const NAMES: Names = {
  modelId: (stated) => MODELS.find((m) => m.id === stated || m.path === stated)?.id ?? stated,
  model: (id) => MODELS.find((m) => m.id === id)?.name ?? id,
  design: (id) => (id === "nvidia_b200" ? "NVIDIA B200" : id),
};
const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ").trim();
const runs = (value: SweepValue, tokens_per_s: number, energy_mj_per_token: number | null, system_power_w: number | null, over: Partial<SweepPoint> = {}): SweepPoint =>
  ({ value, feasible: true, tokens_per_s, energy_mj_per_token, system_power_w, binding_label: "HBM4 pin rate", ...over });
const refused = (value: SweepValue, infeasible_category: string, infeasible_reason: string): SweepPoint =>
  ({ value, feasible: false, infeasible_category, infeasible_reason, refusal_reason: `long form: ${infeasible_reason}` });

describe("which models a sweep opens with", () => {
  it("takes the design's own, the featured ones and what was imported, newest first", () => {
    const imported = [{ id: "org/a@1", name: "a", imported: true }, { id: "org/b@2", name: "b", imported: true }];
    expect(modelsToSweep([...MODELS, ...imported], "qwen3_8b")).toEqual(["qwen3_8b", "muse", "qwen4", "org/b@2", "org/a@1"]);
    expect(modelsToSweep(MODELS, "muse"), "the design's own is not repeated").toEqual(["muse", "qwen4"]);
  });

  it("stays within what one request takes", () => {
    const many = Array.from({ length: 30 }, (_, i): ModelEntry => ({ id: `org/m${i}`, name: `m${i}`, imported: true }));
    expect(modelsToSweep([...MODELS, ...many], "qwen3_8b")).toHaveLength(MAX_SWEEP);
  });
});

describe("the sweep that is shown", () => {
  it("has the design's own value among the names it compares", () => {
    expect(activeSweep({ param: "workload.model", values: ["muse", "qwen4"] }, yaml(), NAMES).values).toContain("qwen3_8b");
    expect(activeSweep({ param: "workload.model", values: ["muse", "qwen3_8b"] }, yaml({ model: "models/qwen3_8b.yaml" }), NAMES).values, "a file and an id are one model").toEqual(["muse", "qwen3_8b"]);
    expect(activeSweep({ param: "workload.phase", values: ["decode", "prefill"] }, yaml(), NAMES).values).toEqual(["decode", "prefill"]);
  });

  it("keeps the numbers that were asked for, and falls back to batch", () => {
    expect(activeSweep({ param: "workload.batch", values: [4, 8] }, yaml(), NAMES)).toEqual({ param: "workload.batch", values: [4, 8] });
    expect(activeSweep(null, yaml(), NAMES).param).toBe("workload.batch");
  });

  it("reads the design's value from its configuration, and from the settings only where that leaves it out", () => {
    const settings = [{ path: "workload.batch", label: "batch", value: 64 }, { path: "hardware.logic.fold_pipelining", label: "fold", value: "none" }];
    expect(currentValue("workload.batch", yaml({ batch: 8 }), NAMES, settings)).toBe(8);
    expect(currentValue("hardware.logic.fold_pipelining", yaml(), NAMES, settings)).toBe("none");
    expect(currentValue("hardware.extends", yaml(), NAMES)).toBe("chip:nw45_vlsr");
    expect(currentValue("hardware.logic.unknown", yaml(), NAMES, settings)).toBeUndefined();
  });

  it("names every value the way the page does", () => {
    const name = (param: string, v: SweepValue) => valueName(param, v, NAMES);
    expect([name("workload.model", "qwen4"), name("workload.phase", "prefill"), name("workload.context", 16384), name("workload.batch", 4), name("hardware.extends", "nvidia_b200"), name("hardware.logic.split_reduction", true)])
      .toEqual(["Qwen4-35B", "Prefill", "16K", "4", "NVIDIA B200", "On"]);
    expect([atValue("workload.model", "Qwen3-8B", "Model"), atValue("workload.phase", "Decode", "Phase"), atValue("workload.context", "4K", "Context length"), atValue("workload.batch", "1", "Batch size"), atValue("x.tp", "4", "Tensor parallel")])
      .toEqual(["with Qwen3-8B", "in decode", "at 4K context", "at batch 1", "Tensor parallel 4"]);
  });
});

describe("results of a sweep", () => {
  it("are kept for a design whatever value the swept setting has, and for no other design", () => {
    expect(sweepKey(yaml({ model: "muse" }), "workload.model")).toBe(sweepKey(yaml({ model: "qwen4" }), "workload.model"));
    expect(sweepKey(yaml({ batch: 1 }), "workload.model")).not.toBe(sweepKey(yaml({ batch: 4 }), "workload.model"));
    expect(sweepKey(yaml({ batch: 1 }), "workload.batch")).not.toBe(sweepKey(yaml({ batch: 1 }, "nvidia_b200"), "workload.batch"));
  });
});

describe("the strip while one of its settings is swept", () => {
  const swept = (param: string, values: SweepValue[], workload = {}) => sweptSetting({ param, values }, yaml(workload), NAMES);
  const strip = (s: ReturnType<typeof swept>) => renderToStaticMarkup(
    <WorkloadStrip models={MODELS} model="qwen3_8b" onChangeModel={none} onImportModel={async () => ""} phase="decode" onChangePhase={none} context={4096} onChangeContext={none}
      batch={1} peak={false} onChangeBatch={none} swept={s} onStopSweep={none} loading={false} />,
  );

  it("says what the chart runs through", () => {
    expect(swept("workload.batch", [1, 2, 4, 8, 64])).toMatchObject({ text: "Swept 1–64", title: "Batch size is swept in the chart below: 1, 2, 4, 8, 64. The design itself runs at batch 1." });
    expect(swept("workload.context", [2048, 32768])?.text).toBe("Swept 2K, 32K");
    expect(swept("workload.model", ["muse", "qwen4", "qwen3_8b"])).toMatchObject({ text: "Swept 3 models", short: "3 swept" });
    expect(swept("workload.phase", ["decode", "prefill"], { phase: "prefill" })).toMatchObject({ text: "Phase swept", title: expect.stringContaining("runs in prefill") });
  });

  it("says nothing of a setting it does not hold, or when nothing is swept", () => {
    expect(swept("workload.parallelism.tp", [1, 2])).toBeNull();
    expect(sweptSetting(null, yaml(), NAMES)).toBeNull();
    expect(text(strip(null))).not.toMatch(/swept/i);
  });

  it.each([
    ["workload.model", ["muse", "qwen3_8b"], "Model"], ["workload.phase", ["decode", "prefill"], "Phase"],
    ["workload.context", [2048, 4096, 8192, 16384], "Context length"], ["workload.batch", [1, 2, 4, 8], "Batch size"],
  ])("puts it in place of the %s control, and leaves the other three as they are", (param, values, control) => {
    const html = strip(swept(param as string, values as SweepValue[]));
    expect(html.match(/swept in the chart below/g)).toHaveLength(1);
    // The control is still there, out of sight, so that nothing beside it moves.
    const hidden = html.split('class="flex invisible"');
    expect(hidden).toHaveLength(2);
    expect(hidden[1].slice(0, 400)).toContain(`aria-label="${control}"`);
    for (const other of ["Model", "Phase", "Context length", "Batch size"]) expect(html).toContain(`aria-label="${other}"`);
  });

  it("captions the design's own numbers with the value they are for", () => {
    const h = { tokens_per_s: 235 };
    expect(text(renderToStaticMarkup(<MetricsStrip result={{ ok: true, feasible: true, headline: h }} at="with Qwen3-8B" onVerify={none} verifying={false} verifyNote={null} />))).toContain("with Qwen3-8B");
  });
});

describe("models and phases side by side", () => {
  const sweep = (points: SweepPoint[], over: Partial<SweepResponse> = {}): SweepResponse => ({ ok: true, param: "workload.model", points, ...over });
  const show = (s: SweepResponse, over: Partial<Parameters<typeof CategorySweep>[0]> = {}) => renderToStaticMarkup(
    <CategorySweep sweep={s} title="Sweep" current="qwen3_8b" nameOf={(v) => valueName(s.param, v, NAMES)} ranked onCursor={none} onUse={none} {...over} />,
  );
  const POINTS = [runs("qwen3_8b", 235, 453, 106), refused("muse", "memory", "Out of memory: weights fit in no memory level"), runs("qwen4", 328, null, 85.4), { value: "old", pending: true }];

  it("ranks the best first, and puts what has no number after what has one", () => {
    expect(rankPoints(POINTS, "tokens_per_s").map((p) => p.value)).toEqual(["qwen4", "qwen3_8b", "old", "muse"]);
    expect(rankPoints(POINTS, "energy_mj_per_token").map((p) => p.value), "less energy is better, and none reported is not zero").toEqual(["qwen3_8b", "qwen4", "old", "muse"]);
    expect(rankPoints(POINTS, "system_power_w").map((p) => p.value).slice(0, 2)).toEqual(["qwen4", "qwen3_8b"]);
    expect(rankPoints(POINTS, "tokens_per_s", true).map((p) => p.value), "only the numbers turn around").toEqual(["qwen3_8b", "qwen4", "old", "muse"]);
  });

  it("says of each one what it reaches, what limits it, or why it cannot run", () => {
    const said = text(show(sweep(POINTS)));
    expect(said).toContain("Qwen3-8B current Limited by HBM4 pin rate 235 453 106");
    expect(said).toContain("Qwen4-35B Limited by HBM4 pin rate 328 — 85.4");
    expect(said).toContain("Muse-Glimmer Too large Out of memory: weights fit in no memory level");
    expect(said).toContain("Old-1B Evaluating…");
    expect(said).not.toContain("long form");
  });

  it("marks the best of what competes, which decode and prefill do not", () => {
    const bold = (html: string) => (html.match(/font-bold/g) ?? []).length;
    expect(bold(show(sweep(POINTS)))).toBe(2);
    const phases = sweep([runs("decode", 421, 3057, 1288, { step_time_ms: 2.37 }), runs("prefill", 107828, 15.8, 1709, { step_time_ms: 38 })], { param: "workload.phase" });
    const html = show(phases, { current: "decode", ranked: false });
    expect(bold(html)).toBe(0);
    expect(text(html)).toContain("Decode current Limited by HBM4 pin rate 2.37 ms per output token");
    expect(text(html)).toContain("38 ms to first token");
    expect(html).not.toContain("Sort by");
  });

  it("draws each bar from zero to its share of the longest one", () => {
    const widths = [...show(sweep([runs("qwen3_8b", 100, 1, 1), runs("qwen4", 400, 1, 1)])).matchAll(/width:max\(2px, ([\d.]+)%\)/g)].map((m) => Number(m[1]));
    expect(widths, "tok/s, mJ/tok and watts of the faster model, then of the other").toEqual([100, 100, 100, 25, 100, 100]);
  });

  it("measures a baseline against the same model, and names it once", () => {
    const html = show(sweep(POINTS, { compare_points: [runs("qwen3_8b", 470, 453, 106), runs("qwen4", 164, 1, 1)] }), { baseline: "NVIDIA B200" });
    expect(text(html).match(/NVIDIA B200/g)).toHaveLength(1);
    expect(text(html)).toContain("235 0.5");
  });
});

describe("a baseline in a sweep", () => {
  const plot = (compare_points: SweepPoint[] | null) => renderToStaticMarkup(
    <EdaSweepPlot sweep={{ ok: true, param: "workload.parallelism.tp", points: [1, 2, 4].map((v) => runs(v, 100 * v, 1, 1)), compare_points }} metric="tokens_per_s" unit="tok/s" title="Sweep" baseline="nw45_vlsr"
      current={0} cursor={null} onCursor={none} nameOf={String} height={240} />,
  );
  it("says that it is on its way, or what keeps it from running", () => {
    expect(baselineGap([runs(1, 1, 1, 1), { value: 2, pending: true }])).toEqual({ note: "evaluating…" });
    expect(baselineGap([refused(1, "topology", "Needs 2 chips"), refused(2, "topology", "Needs 4 chips")])).toEqual({ note: "Cannot be split", title: "Needs 2 chips" });
    expect(baselineGap([refused(1, "topology", "a"), refused(2, "memory", "b")])?.note).toBe("Infeasible");
    expect(baselineGap([runs(1, 1, 1, 1), refused(2, "memory", "b")])).toBeNull();
    expect(baselineGap([])).toBeNull();
    expect(text(plot([1, 2, 4].map((value) => ({ value, pending: true }))))).toContain("nw45_vlsr evaluating…");
  });

  it("is drawn where only one of its points runs", () => {
    const dots = (html: string) => (html.match(/<circle[^>]*style="fill:/g) ?? []).length;
    expect(dots(plot([runs(1, 50, 1, 1), refused(2, "topology", "a"), refused(4, "topology", "a")]))).toBe(1);
    expect(dots(plot([runs(1, 50, 1, 1), runs(2, 60, 1, 1), refused(4, "topology", "a")])), "two points have a line").toBe(0);
    expect(dots(plot(null))).toBe(0);
  });
});
