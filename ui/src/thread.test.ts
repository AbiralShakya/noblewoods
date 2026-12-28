import { describe, expect, it } from "vitest";
import { EXAMPLE, FIRST, decode, encode, splitFor, type Thread } from "./thread";
import { check, fieldOf, fromPaths, put, putAll, sameValue, strangers, valueOf } from "./workbench/knobs";
import { askRow, focusOf, kindOf, kindOfRow, takeRow } from "./workbench/focus";
import { chosen } from "./stack/views/array";
import { blocksOf, factorsOf } from "./workbench/Own";
import { barScale, judged, lostLine, more, racks, times } from "./workbench/format";
import { baselineOf, type Knob, type Row } from "./workbench/data";

const T: Thread = { ...FIRST, set: { "local.ports": 512, "array.load_rows": 16, "array.shape": "128x64" }, format: { weights: "int8", cache: "bf16" }, split: "ep", base: "nw45_vlsr2" };

describe("the design in the address", () => {
  it("comes back as it went in, and can be read", () => {
    const said = encode(T);
    expect(said).toContain("set=local.ports:512,array.load_rows:16,array.shape:128x64");
    expect(decode(`?${said}`)).toEqual({ thread: T, refused: [] });
  });
  it("keeps the design it is compared with", () => {
    const kept: Thread = { ...T, set: { "local.ports": 256 }, compare: null };
    expect(decode(`?${encode({ ...T, compare: kept })}`).thread.compare).toEqual(kept);
  });
  it("has no change of its own when nothing is chosen, nor in a link that states none", () => {
    expect(decode("").thread).toEqual(FIRST); expect(FIRST.set).toEqual({});
    expect(decode("?chip=nw45_vlsr3").thread).toMatchObject({ chip: "nw45_vlsr3", base: "nw45_vlsr3", set: {} });
  });
  it("refuses what it cannot read by its name and drops nothing in silence", () => {
    expect(decode("?users=many&phase=dreaming&split=zz&set=a.b,c.d:4&format=soup:int8&context=0").refused).toEqual(["users=many", "context=0", "phase=dreaming", "split=zz", "format=soup:int8", "set=a.b"]);
  });
});

const ports: Knob = { id: "local.ports", name: "Sum ports", kind: "number", value: 256, min: 128, max: 512 }, users: Knob = { id: "users", name: "Users", kind: "number", value: 16 };
it("a model without experts is not split by them", () => expect([splitFor("Qwen4-35B-A3B (MoE)", "ep"), splitFor("Qwen3-8B", "ep"), splitFor("Qwen3-8B", "pp")]).toEqual(["ep", "tp", "pp"]));

describe("settings", () => {
  it("are entries of the design, but for the work and the formats, which are fields of it", () => {
    expect([fieldOf("users"), fieldOf("format.cache"), fieldOf("local.ports"), fieldOf("array.chips")]).toEqual(["users", "format.cache", null, null]);
    expect(put(FIRST, "users", 32)).toEqual({ users: 32 });
    expect(valueOf(putAll(FIRST, { users: 32 }), users)).toBe(32);
    expect(putAll({ ...FIRST, set: EXAMPLE }, { "local.ports": null }).set).toEqual({});
    expect(valueOf({ ...FIRST, set: EXAMPLE }, ports)).toBe(512);
  });
  it("say what is wrong with a value and give one that works", () => {
    expect(check(ports, "1,024")).toEqual({ wrong: "At most 512", use: 512 });
    expect(check(ports, "x")).toMatchObject({ wrong: "Give a number" });
    expect(check(ports, "300")).toEqual({ value: 300 });
    expect(sameValue("8", 8)).toBe(true);
  });
  it("written by a page as fields of the chip file are the same settings, and what is not one is left to the page", () => {
    expect(fromPaths([["compute.arrays.shape", [128, 64]], ["compute.arrays.count", 4], ["compute.arrays.weight_load.rows_per_cycle", 16], ["compute.arrays.weight_load.mode", "broadcast"]])).toEqual({ "array.rows": 128, "array.columns": 64, "array.count": 4, "array.load_rows": 16 });
    expect(fromPaths([["compute.arrays.shape", null]])).toEqual({ "array.rows": null, "array.columns": null });
    expect(fromPaths([["accuracy.weight_load", "together"]])).toBeNull();
    expect(fromPaths([["overrides.hardware.tiers.local.active_banks_per_region", 64]])).toBeNull();      // ports a region, not ports
  });
  it("of a link that this chip does not have are named", () => { expect(strangers({ ...FIRST, set: { "no.such": 1 } }, { levels: [{ id: "a", name: "A", knobs: [ports] }], chips: [], models: [], can: [] })).toEqual(["no.such"]); });
  it("have a baseline without the changes", () => { expect(baselineOf(T)).toMatchObject({ chip: "nw45_vlsr2", set: {}, users: 16 }); });
});

const row = (id: string, name: string, ratio: number): Row => ({ id, level: id, name, unit: "", better: "lower", before: 1, after: 1 / ratio, ratio, kind: "estimate" });
describe("the table", () => {
  const rows = [row("tile.dense", "Dense tile", 2), row("chip.tokens_per_s", "Speed", 1.196), row("scale.64", "64 chips", 1.02)];
  it("draws equal gains and losses equally long, on one scale", () => { const x = barScale(rows); expect(x(2)).toBeCloseTo(50); expect(x(0.5)).toBeCloseTo(-50); expect(x(Math.SQRT2)).toBeCloseTo(25); });
  it("says where the gain went: inside the chip when it is lost there", () => {
    expect(lostLine(rows)).toBe("Most of the gain is lost between dense tile, 2.00×, and speed, 1.20×.");
    // What five people read as "lost between 8 and 64 chips": the tile gained 2.00 and the chip 1.10.
    const theirs = [row("tile.expert", "One expert", 2), row("layer.experts", "Experts", 1.3), row("chip.tokens_per_s", "Speed", 1.1), row("scale.8", "8 chips", 1.09), row("scale.64", "64 chips", 1.06)];
    expect(lostLine(theirs)).toBe("Most of the gain is lost between one expert, 2.00×, and experts, 1.30×.");
    expect(lostLine(rows.map((r) => ({ ...r, ratio: 1 })))).toBeNull();
  });
  it("does not speak of a gain when the chip got slower", () => {
    const slow = [{ ...row("layer.dense", "Dense products", 0.5), before: 10, after: 20 }, { ...row("layer.rest", "Norms", 0.99), before: 5, after: 5.05 }, row("chip.tokens_per_s", "Speed", 0.6), row("scale.64", "64 chips", 0.9)];
    expect(lostLine(slow)).toBe("One chip is slower, 0.60× the speed. Most of the added time is in dense products: 10.0 → 20.0 ms.");
  });
  it("shows many chips by the tokens they give, all and each, not by a step beside one chip's", () => {
    const r = { ...row("scale.64", "64 chips", 1.12), unit: "ms a step", before: 80.6, after: 72, tokens_per_s_before: 12709, tokens_per_s_after: 14225 };
    expect(racks(r)).toMatchObject({ unit: "tokens/s", before: 12709, after: 14225, ratio: 14225 / 12709, each: [12709 / 64, 14225 / 64] });
    expect(racks(rows[1])).toBe(rows[1]);
  });
  it("does not judge power: a slower chip that takes less is not better", () => {
    const w = { ...row("chip.watts", "Power", 1.28), before: 57.1, after: 44.6 };
    expect([judged(w), judged(rows[1]), more(w), more({ ...w, after: 62.2 })]).toEqual([false, true, "−21.9%", "+8.9%"]);
    expect(barScale([w, { ...w, ratio: 100 }])(2)).toBeCloseTo(50);
  });
  it("calls no change the same", () => expect([times(1), times(1.004), times(12.3)]).toEqual(["same", "1.004×", "12.3×"]));
});

describe("a block of your own", () => {
  const all: Knob[] = [["mac_bf16.energy", "BF16 multiply-add, energy"], ["mac_bf16.period", "BF16 multiply-add, shortest clock"], ["bus.energy", "Bus lane, energy"]].map(([id, name]) => ({ id, name, kind: "factor", value: 1 })).concat([{ ...ports }] as never) as Knob[];
  it("has the settings its block has", () => expect(blocksOf(all)).toEqual([{ id: "mac_bf16", name: "BF16 multiply-add", has: ["energy", "period"] }, { id: "bus", name: "Bus lane", has: ["energy"] }]));
  it("20% faster takes 1/1.2 of the time, and 30% less energy is 0.7 of it", () => expect(factorsOf("mac_bf16", { period: "20", energy: "30%" })).toEqual({ set: { "mac_bf16.period": 0.83333, "mac_bf16.energy": 0.7 } }));
  it("says which percentage cannot be", () => { expect(factorsOf("bus", { energy: "100" })).toEqual({ wrong: "Less energy by 100%: from -200 to 90" }); expect(factorsOf("bus", { energy: "half" })).toMatchObject({ wrong: expect.stringContaining("Less energy by") }); expect(factorsOf("bus", {})).toHaveProperty("wrong"); });
});

describe("a page opened from a row", () => {
  const op = (name: string, time_s: number) => ({ name, time_s }), run = { operations: { by_name: [op("experts.gate_up.rest", 9), op("in_proj_qkv", 3), op("out_proj", 1), op("state_fused", 2)], layers: [{ layer: -1, ops: [["embed", 1, ""]] }, { layer: 0, ops: [["in_proj_qkv", 5, ""], ["state_fused", 9, ""]] }, { layer: 3, ops: [["attention", 7, ""], ["q_proj", 1, ""]] }] } } as never;
  it("starts at that row's operation, layer and number of chips", () => {
    expect(focusOf("tile.dense", "array", "ep", run)).toEqual({ op: "in_proj_qkv" });
    expect(focusOf("tile.expert", "array", "ep", run)).toEqual({ op: "experts.gate_up" });
    expect(focusOf("layer.attention", "model", "ep", run)).toEqual({ show: "layers", layer: 3, op: "attention" });
    expect(focusOf("scale.64", "parallel", "ep", null)).toEqual({ n: 64, mode: "ep" });
    expect(focusOf("tile.dense", "array", "ep", null)).toBeNull();
    expect([kindOfRow("tile.dense"), kindOfRow("tile.expert"), kindOfRow("layer.attention"), kindOfRow("scale.64")]).toEqual(["dense", "experts", "attention", null]);
    expect([kindOf("experts.down"), kindOf("attn_hc.mix_up"), kindOf("lm_head"), kindOf("pre_norm")]).toEqual(["experts", "streams", "dense", "rest"]);
  });
});

describe("the array page before its run is there", () => {
  const table = { "experts.gate_up": [2, 2048, 1024, 102, "int8"], q_proj: ["b", 2048, 512, 1, "int8"], lm_head: ["b", 2048, 151936, 1, "int8"] };
  const ctx = { run: null, workload: { model: "m", phase: "decode", batch: 16, context: 4096 }, data: { ops: { m: { decode: table } }, batches: [16], contexts: [4096] } } as never;
  it("shows the kind of operation it was opened for, never an expert for a dense row", () => {
    expect(chosen(ctx, { op: "", kind: "dense" })).toMatchObject({ id: "lm_head", size: { m: 16 } });
    expect(chosen(ctx, { op: "", kind: "experts" })).toMatchObject({ id: "experts.gate_up", size: { m: 2 } });
    expect(chosen(ctx, { op: "q_proj", kind: "experts" })).toMatchObject({ id: "q_proj" });
  });
});

it("keeps the Overview's row until Circuits takes it, once", () => { askRow("tile.expert"); expect([takeRow(), takeRow()]).toEqual(["tile.expert", null]); });
