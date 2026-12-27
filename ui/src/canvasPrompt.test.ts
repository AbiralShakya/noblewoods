import { describe, expect, it } from "vitest";
import { parseCanvasIntent, type CanvasState } from "./canvasPrompt";
import type { HardwarePreset, ModelEntry } from "./types";

const PRESETS: HardwarePreset[] = [
  { id: "fabric_hbm", name: "HBM Fabric" },
  { id: "fabric_direct_dram", name: "Direct-Bonded DRAM" },
  { id: "fabric_hbm_hybrid_cache", name: "HBM Hybrid Cache" },
  { id: "fabric_edge", name: "Edge LPDDR" },
  { id: "fabric_sram_mesh", name: "SRAM Mesh" },
  { id: "fabric_wafer_sram", name: "Wafer SRAM" },
  { id: "amd_mi300x", name: "AMD MI300X" },
];

const MODELS: ModelEntry[] = [
  { id: "qwen3_8b", name: "Qwen3 8B" },
  { id: "llama3_2_1b", name: "Llama 3.2 1B" },
  { id: "qwen4_35b_a3b", name: "Qwen4 35B-A3B" },
];

const PROMPT = "Compare an SRAM-rich multi-chip design with an HBM3 design for Qwen3-8B decode at 4K context.";

const DEFAULT_CANVAS: CanvasState = {
  chips: ["fabric_hbm", "fabric_direct_dram", "fabric_hbm_hybrid_cache", "fabric_edge", "amd_mi300x"],
  model: "qwen3_8b",
  phase: "decode",
  context: 4096,
  lens: "performance",
  yMetric: "tok_s_per_w",
  pinnedMetrics: [],
};

describe("parseCanvasIntent: SRAM-rich vs HBM3 comparison", () => {
  it("matches both the SRAM-rich multi-chip design and the HBM3 design plus the workload", () => {
    const intent = parseCanvasIntent(PROMPT, PRESETS, MODELS);
    expect(intent.handled).toBe(true);
    expect(intent.addChips).toEqual(expect.arrayContaining(["fabric_sram_mesh", "fabric_hbm"]));
    expect(intent.addChips).toHaveLength(2);
    expect(intent.setModel).toBe("qwen3_8b");
    expect(intent.setPhase).toBe("decode");
    expect(intent.setContext).toBe(4096);
    expect(intent.unmatched ?? []).toEqual([]);
  });

  it("only reports genuinely new designs as added when HBM is already on the canvas", () => {
    const intent = parseCanvasIntent(PROMPT, PRESETS, MODELS, DEFAULT_CANVAS);
    expect(intent.netAddChips).toEqual(["fabric_sram_mesh"]);
    expect(intent.alreadyOnCanvas).toEqual(["fabric_hbm"]);
    expect(intent.noop).toBeFalsy();
    expect(intent.summary).toContain("Added 1 design (SRAM Mesh)");
    expect(intent.summary).toContain("Already on canvas: HBM Fabric");
    // Workload already matches the canvas, so it is not reported as a change.
    expect(intent.summary).not.toContain("Switched to decode");
  });

  it("does not claim to add anything when both designs are already on the canvas", () => {
    const canvas: CanvasState = { ...DEFAULT_CANVAS, chips: [...DEFAULT_CANVAS.chips, "fabric_sram_mesh"] };
    const intent = parseCanvasIntent(PROMPT, PRESETS, MODELS, canvas);
    expect(intent.handled).toBe(true);
    expect(intent.netAddChips).toEqual([]);
    expect(intent.noop).toBe(true);
    expect(intent.summary).not.toMatch(/Added \d+ design/);
    expect(intent.summary).toContain("Already on canvas: SRAM Mesh, HBM Fabric");
  });

  it("reports workload changes even when designs are already present", () => {
    const canvas: CanvasState = { ...DEFAULT_CANVAS, chips: [...DEFAULT_CANVAS.chips, "fabric_sram_mesh"], context: 8192 };
    const intent = parseCanvasIntent(PROMPT, PRESETS, MODELS, canvas);
    expect(intent.noop).toBeFalsy();
    expect(intent.summary).toContain("Context 4k");
    expect(intent.summary).not.toMatch(/Added \d+ design/);
  });
});

describe("parseCanvasIntent: SRAM aliases and unmatched concepts", () => {
  it("maps a bare SRAM design request to the SRAM mesh", () => {
    const intent = parseCanvasIntent("add an SRAM design", PRESETS, MODELS);
    expect(intent.addChips).toEqual(["fabric_sram_mesh"]);
  });

  it("prefers wafer-scale SRAM when explicitly named", () => {
    const intent = parseCanvasIntent("add a wafer-scale SRAM design", PRESETS, MODELS);
    expect(intent.addChips).toEqual(["fabric_wafer_sram"]);
  });

  it("surfaces architecture concepts that no design matched", () => {
    const intent = parseCanvasIntent("compare a photonic design with HBM", PRESETS, MODELS, DEFAULT_CANVAS);
    expect(intent.unmatched).toEqual(["photonics"]);
    expect(intent.noop).toBe(true);
    expect(intent.summary).toContain("No design matched: photonics");
  });

  it("adds a reference chip by its spec name", () => {
    const presets = [...PRESETS, { id: "chip:nw45_vlsr", name: "nw45_vlsr (45 nm)", kind: "chip" }];
    expect(parseCanvasIntent("add nw45_vlsr", presets, MODELS, DEFAULT_CANVAS).netAddChips).toEqual(["chip:nw45_vlsr"]);
  });

  it("finds the chip of a node by the node or its kit", () => {
    const nodes = ["45", "7", "5"].map((n) => ({ id: `chip:nw${n}_vlsr_realistic`, name: `Baseline chip, ${n} nm`, kind: "chip" }));
    const added = (q: string) => parseCanvasIntent(q, [...PRESETS, ...nodes], MODELS, { ...DEFAULT_CANVAS, chips: [] }).netAddChips;
    expect(added("add 5 nm")).toEqual(["chip:nw5_vlsr_realistic"]);
    expect(added("add asap5")).toEqual(["chip:nw5_vlsr_realistic"]);
    expect(added("add 7 nm")).toEqual(["chip:nw7_vlsr_realistic"]);
    expect(added("add 45 nm")).toEqual(["chip:nw45_vlsr_realistic"]);
  });
});
