import { describe, expect, it } from "vitest";
import { asap5, busLayers, busSides, kitOf, nodeName } from "./kit";
import type { Ctx } from "../types";

const kits = { "45||iso_45": { clock: 1 }, "7||iso_45": { clock: 1 }, "7||asap7_signoff": { clock: 0.88 }, "5||iso_45": { clock: 1, area: 0.03 }, "5|asap5|iso_45": { clock: 1, area: 0.036 }, "5|asap5|asap5_estimate": { clock: 0.59, area: 0.036 } };
const ctx = (said: Record<string, unknown>, sides: Record<string, number[][]> = {}) => ({ get: (p: string, d: unknown) => said[p] ?? d, all: { wire: { kits } }, run: { geometry: { dies: [{ role: "logic", sides }] } } }) as unknown as Ctx;
const five = { "process.node": 5, "clock.basis": "asap5_estimate", "accuracy.node_chain": "asap5", "accuracy.bus_edge": "stacks", "accuracy.bus_cross_section": "asap7_m9" }, two = { north: [[14.2, 11]], south: [[14.2, 11]], east: [], west: [] };

describe("what a page takes from the engine at the chip's node", () => {
  it("is the way the chip file reached the node, with its clock", () => {
    expect(kitOf(ctx({})).clock).toBe(1);
    expect(kitOf(ctx({ "process.node": 7, "clock.basis": "asap7_signoff" })).clock).toBe(0.88);
    expect(kitOf(ctx(five))).toEqual(kits["5|asap5|asap5_estimate"]);
    expect(kitOf(ctx({ "process.node": 5 })).area).toBe(0.03);
  });
  it("names ASAP5 an estimate and not the scaling rules", () => {
    expect([nodeName(ctx({})), nodeName(ctx({ "process.node": 7 })), nodeName(ctx(five)), nodeName(ctx({ "process.node": 5 }))]).toEqual(["45 nm", "7 nm", "5 nm, an estimate", "5 nm"]);
    expect(asap5(ctx({ "process.node": 5 }))).toBe(false);
  });
  it("counts the bus on the sides and the metals the chip file says", () => {
    expect([busSides(ctx(five, two)), busSides(ctx({ "process.node": 7 }, two))]).toEqual([2, 1]);
    expect(busLayers(ctx(five))).toMatchObject({ per: 3.125, name: "metal 9 of ASAP7" });
  });
});
