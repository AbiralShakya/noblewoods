import { describe, expect, it } from "vitest";
import catalog from "../../data/models/catalog.json";
import { outOfReach, buildIndex, ghost, parseCommand, parseWorkload, resolveModel } from "./ask";
import { parseCanvasIntent, type CanvasState } from "./canvasPrompt";
import { modelFacts, modelGroups } from "./presetGroups";
import type { HardwarePreset, ModelEntry } from "./types";

const MODELS = catalog.models as ModelEntry[];
const PRESETS: HardwarePreset[] = [
  { id: "chip:nw45_vlsr", name: "nw45_vlsr (45 nm)", kind: "chip", aliases: ["nw45_vlsr"] },
  { id: "fabric_hbm", name: "HBM3 Fabric (45 nm)", aliases: ["HBM3 fabric", "HBM3"] },
  { id: "fabric_direct_dram", name: "Direct-Bonded DRAM Fabric (45 nm)", aliases: ["Direct DRAM", "Direct-bonded DRAM"] },
  { id: "nvidia_a100_sxm4_80gb", name: "NVIDIA A100 SXM4 80GB", aliases: ["A100"] },
  { id: "nvidia_b200", name: "NVIDIA B200", aliases: ["B200"] },
  { id: "amd_mi300x", name: "AMD Instinct MI300X", aliases: ["MI300X"] },
  { id: "nvidia_h100_sxm", name: "NVIDIA H100 SXM", aliases: ["H100"], llm_ready: false, compatibility_note: "random-read gather not characterized" },
];
const INDEX = buildIndex(PRESETS, MODELS);
const CANVAS: CanvasState = {
  chips: ["chip:nw45_vlsr", "amd_mi300x"], model: "qwen3_8b", phase: "decode", context: 4096, batch: null, lens: "performance",
  yMetric: "tok_s_per_w", pinnedMetrics: [],
};
const intent = (q: string) => parseCanvasIntent(q, PRESETS, MODELS, CANVAS);
const command = (q: string) => parseCommand(q, INDEX, MODELS);

describe("parseWorkload", () => {
  it.each([
    ["batch 16 context 4096", { batch: 16, context: 4096 }],
    ["context 4096 batch 16", { batch: 16, context: 4096 }],
    ["4k context 16 batch", { batch: 16, context: 4096 }],
    ["batch 32, context 8k", { batch: 32, context: 8192 }],
    ["tp 4 context 8192", { tp: 4, context: 8192 }],
    ["batch 16, 8k context, tp 8", { batch: 16, context: 8192, tp: 8 }],
    ["batch size of 8 at 16k", { batch: 8, context: 16384 }],
    ["context 8,192", { context: 8192 }],
    ["compare a100 vs mi300x", {}],
  ])("reads %s", (text, set) => {
    expect(parseWorkload(text)).toMatchObject({ set, errors: [] });
  });

  it("reports values out of range and leaves ranges to the sweep", () => {
    expect(parseWorkload("batch 0").errors).toHaveLength(1);
    expect(parseWorkload("batch 1 to 64")).toMatchObject({ set: {}, range: true });
  });
});

describe("resolveModel", () => {
  it.each([
    ["llama 70b", "llama3_1_70b"], ["llama 3.1 8b", "llama3_1_8b"], ["Llama 1B prefill", "llama3_2_1b"],
    ["qwen3 0.6b", "qwen3_0p6b"], ["Qwen3-8B decode", "qwen3_8b"], ["qwen 3", "qwen3_8b"], ["qwen3.5", "qwen3_5_2b"], ["qwen3_5_2b prefill", "qwen3_5_2b"],
    ["Qwen4 MoE", "qwen4_35b_a3b"], ["mixtral-8x7b", "mixtral_8x7b"], ["inkling", "inkling_2_mini"], ["smollm2", "smollm2_135m"],
    ["llama 70b batch 16 context 4096", "llama3_1_70b"],
  ])("%s is %s", (text, id) => {
    expect(resolveModel(text, MODELS)).toMatchObject({ id });
  });

  it.each(["llama 405b", "llama 3.3 70b", "llama", "mixtral 8x22b", "deepseek moe", "qwen3-coder-30b"])("never answers %s with another model", (text) => {
    const r = resolveModel(text, MODELS);
    expect(r.id).toBeUndefined();
    expect(r.unknown).toBeTruthy();
  });

  it("reports an unknown id by its whole name, and reads nothing out of it", () => {
    expect(resolveModel("llama3_3_70b batch 4", MODELS)).toEqual({ unknown: "llama3_3_70b", rest: `${"#".repeat(12)} batch 4` });
    expect(resolveModel("is phi3mini faster?", MODELS)).toMatchObject({ unknown: "phi3mini" });
    expect(resolveModel("try deepseek.", MODELS)).toMatchObject({ unknown: "deepseek" });
  });

  it("does not take the digit of a model name for a setting", () => {
    expect(intent("qwen 3 context 8192")).toMatchObject({ setModel: "qwen3_8b", setContext: 8192 });
  });
});

describe("parseCanvasIntent settings", () => {
  it("keeps the batch next to the context", () => {
    expect(intent("batch 16 context 4096")).toMatchObject({ setBatch: 16, setContext: 4096, workloadOnly: true, summary: "Batch 16" });
  });

  it("changes nothing for a model that is not bundled", () => {
    const r = intent("llama 405b batch 8");
    expect(r.error).toContain("llama 405b");
    expect(r.setBatch).toBeUndefined();
  });

  it("is about the comparison once a design or metric is named", () => {
    expect(intent("compare a100 batch 16").workloadOnly).toBe(false);
    expect(intent("prefill").workloadOnly).toBe(true);
  });

  it("says why a named chip is not added, and which formula name is unknown", () => {
    expect(intent("compare h100 vs b200")).toMatchObject({ netAddChips: ["nvidia_b200"] });
    expect(intent("compare h100 vs b200").summary).toContain("H100 is reference-only");
    expect(intent("plot throughput / foo").error).toContain("foo");
  });
});

describe("a design named without a verb", () => {
  const onDesign = (q: string, design: string) => parseCanvasIntent(q, PRESETS, MODELS, { ...CANVAS, design });

  it.each([
    ["llama 70b on b200", { setModel: "llama3_1_70b" }], ["how fast is llama 70b on b200?", { setModel: "llama3_1_70b" }],
    ["b200 context 8192", { setContext: 8192 }], ["b200 prefill", { setPhase: "prefill" }], ["b200 batch 8 tp 4", { setBatch: 8, setTp: 4 }],
  ])("%s joins the comparison with its settings", (q, settings) => {
    const r = intent(q);
    expect(r).toMatchObject({ handled: true, netAddChips: ["nvidia_b200"], runsOn: ["nvidia_b200"], workloadOnly: false, ...settings });
    expect(r.summary).toContain("Added 1 design (NVIDIA B200)");
  });

  it("says a design is already there, and takes several at once", () => {
    expect(intent("llama 70b on mi300x")).toMatchObject({ netAddChips: [], alreadyOnCanvas: ["amd_mi300x"], setModel: "llama3_1_70b" });
    expect(intent("a100 or b200 prefill").runsOn).toHaveLength(2);
  });

  it("leaves a bare name and number formats to the compiler", () => {
    for (const q of ["b200", "b200 int8", "llama 70b on b200 int8"]) expect(intent(q).handled).toBe(false);
  });

  it("edits the design on screen when it is the one named, and opens another", () => {
    expect(onDesign("b200 context 8192", "nvidia_b200")).toMatchObject({ workloadOnly: true, setContext: 8192, summary: "Context 8k" });
    expect(onDesign("b200 context 8192", "chip:nw45_vlsr")).toMatchObject({ workloadOnly: false, runsOn: ["nvidia_b200"] });
  });

  it("is not claimed by a prompt that says what to do with the design", () => {
    for (const q of ["compare a100 prefill", "add b200 batch 8", "only b200 prefill", "remove mi300x"]) expect(intent(q).runsOn).toBeUndefined();
  });

  it("changes nothing when the design cannot be evaluated", () => {
    const r = intent("llama 70b on h100");
    expect(r.error).toContain("H100 is reference-only");
    expect(r.setModel).toBeUndefined();
  });
});

describe("ghost", () => {
  it.each([
    ["compare a1", "00"], ["compare direct d", "RAM"], ["qwe", "n3-8B"], ["compare A100 b", ""], ["compare A100 b2", "00"],
    ["compare A100 a1", ""], ["compare a100", ""], ["batch 16", ""], ["", ""], ["/co", "mpare "], ["/res", "et"], ["/sweep con", "text"],
    ["/export y", "aml"], ["/preset mi", "300X"], ["/compare h10", ""],
    ["qwen4", "-35B-A3B"], ["qwen3.5", "-2B"], ["qwen 3.5", "-2B"], ["qwen4_", "35B-A3B"], ["qwen4 35", "B-A3B"], ["qwen3_5", "_2b"],
    ["compare a100 with qwen4", "-35B-A3B"], ["llama3", ".1-8B"], ["qwen3.5-2b", ""], ["qwen3_5_2b", ""], ["llama 1b", ""], ["qwen4 ", ""],
  ])("%j + %j", (text, rest) => {
    expect(ghost(text, INDEX)).toBe(rest);
  });

  it("never completes a model name to one the page cannot read", () => {
    for (const m of MODELS) for (const name of [m.name.replace(/\s*\(.*\)/, ""), m.id, ...(m.aliases ?? [])]) for (const sep of ["-", "_", " ", ""]) {
      const spelled = name.replace(/[\s_-]/g, sep);
      for (let n = 2; n <= spelled.length; n++) {
        const typed = spelled.slice(0, n);
        const rest = ghost(typed, INDEX);
        // A design may complete the same letters; only model completions are checked.
        if (rest && !PRESETS.some((p) => [p.name, p.id, ...(p.aliases ?? [])].some((k) => k.toLowerCase().includes((typed + rest).toLowerCase())))) {
          expect(resolveModel(typed + rest, MODELS).id, `${typed}|${rest}`).toBeTruthy();
        }
      }
    }
  });
});

describe("slash commands", () => {
  it("compares exactly the named designs", () => {
    expect(command("/compare A100, direct dram vs MI300X with llama 70b")).toEqual({
      type: "compare", chips: ["nvidia_a100_sxm4_80gb", "fabric_direct_dram", "amd_mi300x"], model: "llama3_1_70b",
    });
  });

  it.each([
    ["/sweep batch 1..64", "workload.batch", [1, 2, 4, 8, 16, 32, 64]],
    ["/sweep context 2k,8k,32k", "workload.context", [2048, 8192, 32768]],
    ["/sweep tp 1 to 6", "workload.parallelism.tp", [1, 2, 4, 6]],
  ])("%s", (q, param, values) => {
    expect(command(q)).toEqual({ type: "sweep", param, values });
  });

  it.each([
    ["/sweep model", "workload.model", undefined], ["/sweep models", "workload.model", undefined],
    ["/sweep model qwen4, muse and inkling", "workload.model", ["qwen4_35b_a3b", "muse_glimmer_30b", "inkling_2_mini"]],
    ["/sweep model Muse-Glimmer-1.5-30B vs deepseek_v4_1_flash", "workload.model", ["muse_glimmer_30b", "deepseek_v4_1_flash"]],
    ["/sweep phase", "workload.phase", ["decode", "prefill"]],
  ])("%s", (q, param, values) => {
    expect(command(q)).toMatchObject({ type: "sweep", param, ...(values && { values }) });
    if (!values) expect(command(q)).not.toHaveProperty("values.0");
  });

  it("sweeps every bundled model when asked for all", () => {
    expect(command("/sweep model all")).toMatchObject({ type: "sweep", param: "workload.model", values: MODELS.map((m) => m.id) });
  });

  it("completes what can be swept, and the models by name", () => {
    expect(["/sweep m", "/sweep ph", "/sweep model ink", "/sweep model qwen4, muse"].map((q) => ghost(q, INDEX))).toEqual(["odel", "ase", "ling-2-Mini", "-Glimmer-1.5-30B"]);
    expect(ghost("/sweep model b20", INDEX), "a design is not a model").toBe("");
  });

  it("opens, resets and exports", () => {
    expect(command("/preset B200")).toEqual({ type: "preset", id: "nvidia_b200" });
    expect(command("/reset")).toEqual({ type: "reset" });
    expect(command("/export")).toEqual({ type: "export" });
    expect(command("/export cli")).toEqual({ type: "export", format: "cli" });
    expect(command("compare a100")).toBeNull();
  });

  it.each([
    ["/compare a100 zzz", "zzz"], ["/compare h100 b200", "not characterized"], ["/compare a100 with llama 405b", "llama 405b"],
    ["/preset b20", "B200"], ["/sweep clock 1..2", "batch, context, model, phase or tp"], ["/sweep batch 0..4", "Couldn't read"],
    ["/sweep model qwen9", "qwen9"],
    ["/export pdf", "csv, yaml, data, cli, link"], ["/undo", "/undo"],
  ])("%s explains itself", (q, part) => {
    const c = command(q);
    expect(c?.type).toBe("error");
    expect((c as { message: string }).message).toContain(part);
  });
});

describe("prompts about several models or both phases", () => {
  it.each([
    "compare decode vs prefill", "prefill/decode on mi300x", "sweep the phase", "both phases on nw45_vlsr", "compare the featured models", "sweep across all models",
    "Muse-Glimmer-1.5-30B vs Qwen4-35B-A3B vs Inkling-2-Mini", "compare qwen4 with muse glimmer on mi300x", "qwen3-8b, llama 3.1 8b and inkling prefill",
  ])("%s is a sweep, which the compiler reads", (q) => expect(intent(q)).toMatchObject({ handled: false }));

  it("one model or phase still changes Overview", () => {
    expect(intent("muse glimmer decode")).toMatchObject({ handled: true, setModel: "muse_glimmer_30b" });
    expect(intent("qwen3-8b with qwen3-0.6b as its draft model")).toMatchObject({ handled: true, setModel: "qwen3_8b" });
    expect(intent("a100 vs mi300x prefill")).toMatchObject({ handled: true, setPhase: "prefill" });
  });

  it("a name that is not bundled is said, not dropped", () => {
    expect(intent("compare qwen9 vs muse glimmer")).toMatchObject({ handled: true, error: expect.stringMatching(/qwen9/i) });
  });
});

describe("2026 models in a prompt", () => {
  it.each([
    ["muse glimmer on b200", "muse_glimmer_30b"], ["deepseek v4 batch 16", "deepseek_v4_1_flash"], ["deepseek v4 pro", "deepseek_v4_pro"],
    ["kimi k3 prefill", "kimi_k3_1_pro"], ["nemotron cascade", "nemotron_cascade3_30b_a3b"], ["glm 5.3", "glm5_3_flash"], ["inkling", "inkling_2_mini"],
    ["zai-org/GLM-5.3-Flash", "glm5_3_flash"], ["https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/main batch 4", "kimi_k3_1_pro"],
  ])("%s", (text, id) => expect(resolveModel(text, MODELS).id).toBe(id));

  it.each(["kimi k2", "deepseek r1", "muse spark 816b", "glm 4.7", "nemotron 3 super 120b"])("%s is never answered with another model", (text) => {
    const found = resolveModel(text, MODELS);
    expect(found.id).toBeUndefined();
    expect(found.unknown).toBeTruthy();
  });

  it("reads the settings around a repository name, and none inside it", () => {
    expect(intent("meta-models/Muse-Glimmer-1.5-30B batch 16 context 8k")).toMatchObject({ setModel: "muse_glimmer_30b", setBatch: 16, setContext: 8192, handled: true });
    expect(intent("https://huggingface.co/zai-org/GLM-5.3-Flash")).toMatchObject({ setModel: "glm5_3_flash", handled: true });
    expect(intent("deepseek-ai/DeepSeek-R1")).toMatchObject({ handled: true, error: expect.stringContaining("Model menu") });
  });
});

describe("model menu", () => {
  it("shows four 2026 models and keeps the others one click away", () => {
    const [featured, more] = modelGroups(MODELS);
    expect(featured.options.map((o) => o.value)).toEqual(["muse_glimmer_30b", "qwen4_35b_a3b", "inkling_2_mini", "deepseek_v4_1_flash"]);
    expect(more).toMatchObject({ collapsed: true });
    expect(more.options).toHaveLength(MODELS.length - 4);
  });

  it("is searched by lab, architecture and Hugging Face id", () => {
    const options = modelGroups(MODELS).flatMap((g) => g.options);
    const found = (q: string) => options.filter((o) => `${o.label} ${o.sub} ${o.keywords}`.toLowerCase().includes(q)).map((o) => o.value);
    expect(found("nvidia")).toEqual(["nemotron_cascade3_30b_a3b"]);
    expect(found("mamba")).toEqual(["nemotron_cascade3_30b_a3b"]);
    expect(found("moonshot")).toEqual(["kimi_k3_1_pro"]);
    expect(found("zai-org/glm-5.3-flash")).toEqual(["glm5_3_flash"]);
    expect(found("linear attention")).toEqual(["kimi_k3_1_pro", "glm5_3_flash"]);
    expect(found("compressed attention")).toEqual(["deepseek_v4_1_flash", "deepseek_v4_pro"]);
  });

  it("lists imported models on their own, and says what each model is", () => {
    const added: ModelEntry = { id: `org/New-7B@${"a".repeat(40)}`, name: "New-7B", kind: "Dense · 4:1 GQA", params_b: 7.25, active_params_b: 7.25, imported: true };
    const groups = modelGroups([...MODELS, added]);
    expect(groups.map((g) => g.label)).toEqual(["", "Imported", "More models"]);
    expect(groups[1].options).toMatchObject([{ value: added.id, label: "New-7B", sub: "Dense · 4:1 GQA · 7.3B" }]);
    expect(modelFacts(MODELS.find((m) => m.id === "kimi_k3_1_pro")!)).toBe("MoE · linear attention + MLA · 2.8T, 106B active");
    expect(modelFacts({ id: "x", name: "x", params_b: 0.0154 })).toBe("15.4M");
  });

  it("is searched by id, name and alias", () => {
    const options = modelGroups(MODELS).flatMap((g) => g.options);
    for (const m of MODELS) for (const q of [m.id, m.name, ...(m.aliases ?? [])]) {
      expect(options.find((o) => o.value === m.id)?.keywords?.toLowerCase()).toContain(q.toLowerCase());
    }
  });
});

describe("what the bar does not do", () => {
  const index = buildIndex([{ id: "chip:b200", name: "NVIDIA B200", aliases: ["B200"] }, { id: "fabric_sram_mesh", name: "SRAM mesh", aliases: ["SRAM mesh"] }] as never, [{ id: "qwen3_8b", name: "Qwen3-8B" }] as never);
  it("says so for a question, and for a change to a part of a chip", () => {
    for (const q of ["what if sram used half the energy", "sram at half energy", "30% less multiplier energy", "fewer hbm stacks"]) expect(outOfReach(q, index), q).toMatch(/Replace a block/);
    for (const q of ["how much energy does hbm take", "why is prefill slow", "which chip is best", "what is hbm"]) expect(outOfReach(q, index), q).toMatch(/doesn't answer questions/);
    for (const q of ["show me 3 nm", "add a 4nm chip"]) expect(outOfReach(q, index), q).toMatch(/5 nm \(an estimate/);
    for (const q of ["add 5 nm", "add asap5"]) expect(outOfReach(q, index), q).toBeNull();
  });
  it("lets everything it can do through", () => {
    for (const q of ["compare A100 vs MI300X", "how fast is qwen3 8b", "batch 1 to 64", "double the batch", "sram mesh with 4 chips", "is the b200 faster?", "/sweep batch 1..64"]) expect(outOfReach(q, index), q).toBeNull();
  });
});
