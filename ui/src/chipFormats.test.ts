import { describe, expect, it } from "vitest";
import { chipOf, formatFacts, formatName, formatOf, inFormat, qualityOf } from "./chipFormats";
import { formatWords, memoryLevelName, partName } from "./labels";
import { csvText, fileName } from "./tableCsv";
import type { ChipFormat, FrontierPoint } from "./types";

const about = (status: ChipFormat["quality"]["status"], text: string) => ({ status, text, model: "qwen4_35b_a3b" });
const FORMATS: ChipFormat[] = [
  { id: "", label: "INT8 weights and activations", quality: about("measured", "measured: perplexity 14.30 against 14.23, decode KL 0.028; our B300 run") },
  { id: "bf16", label: "BF16 weights and activations", quality: about("reference", "reference") },
  { id: "int4", label: "INT4 weights, INT8 activations", quality: about("unverified", "unverified on this model") },
];
const name = (id: string) => (id === "qwen4_35b_a3b" ? "Qwen4-35B-A3B" : id);

describe("a chip of ours in another number format", () => {
  it("is named by the chip and the format", () => {
    const id = inFormat("chip:nw45_vlsr3", "bf16");
    expect([id, chipOf(id), formatOf(id), inFormat(id, ""), inFormat(id, "int4")]).toEqual(["chip:nw45_vlsr3@bf16", "chip:nw45_vlsr3", "bf16", "chip:nw45_vlsr3", "chip:nw45_vlsr3@int4"]);
    expect([formatName("nw45_vlsr3 (45 nm)", id, FORMATS), formatName("AMD Instinct MI300X", "amd_mi300x", FORMATS)]).toEqual(["nw45_vlsr3 (45 nm), BF16", "AMD Instinct MI300X"]);
  });

  it("claims a measured quality only for the model it was measured on", () => {
    expect(qualityOf(FORMATS[0], "qwen4_35b_a3b", name)).toMatchObject({ short: "measured, perplexity 14.30 (BF16 14.23)", known: true });
    const other = qualityOf(FORMATS[0], "qwen3_8b", name)!;
    expect([other.short, other.known]).toEqual(["not verified on this model", false]);
    expect(other.long).toContain("On Qwen4-35B-A3B: measured");
    expect(qualityOf(FORMATS[2], "qwen4_35b_a3b", name)).toMatchObject({ short: "not verified on this model", known: false });
    expect(qualityOf(undefined, "qwen3_8b", name)).toBeNull();
  });

  it("says what it changes in silicon, and how much its rounding of bits matters", () => {
    const p = { throughput_tps: 583.2, energy_j_per_token: 0.1138 } as FrontierPoint;
    expect(formatFacts({ ...p, format_array_mm2: -48 })).toBe("Arrays 48 mm² smaller than in INT8, in the same die outline");
    expect(formatFacts({ ...p, format_other: { tokens_per_s: 583.7, j_per_token: 0.1085 } })).toBe("Array area unchanged; with the scales' bits rounded down: 584 tok/s, 109 mJ/tok");
  });
});

it("writes the engine's names in words", () => {
  expect(["Interconnect (logic controller to bank)", "Interconnect (hbm3 dq)", "HBM4 pin rate", "Matrix arrays"].map(partName))
    .toEqual(["Bus across the die, from the HBM controllers", "HBM3 pin rate", "HBM4 pin rate", "Matrix arrays"]);
  expect(["mxu stationary registers (int8)", "local", "sram", "my_level"].map(memoryLevelName)).toEqual(["Weight registers in the INT8 arrays", "Local SRAM, at the arrays", "Shared SRAM", "my level"]);
  expect(["INT8, BF16 cache", "BF16"].map(formatWords)).toEqual(["INT8, keys and values in BF16", "BF16"]);
});

it("quotes what a CSV would misread, and names files plainly", () => {
  expect(csvText([["a", "b,c"], [1, 'say "x"'], [null, undefined]])).toBe('a,"b,c"\n1,"say ""x"""\n,\n');
  expect(fileName("nw45_vlsr3 (45 nm)_Where a token goes")).toBe("nw45_vlsr3_45_nm_Where_a_token_goes");
});
