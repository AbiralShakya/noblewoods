import { describe, expect, it } from "vitest";
import { kernelsOf, waitOf, type PricedOp } from "./sheets/priced";

const op = (name: string, kernels: string[], time_s: number, direction: PricedOp["direction"] = "forward") => ({ name, direction, price: { kernels, shared_by: [], time_s, waited_on: "compute:mxu", terms_s: {}, energy_j: 0, energy_by_component_j: {} } }) as unknown as PricedOp;

describe("a layer on the clock", () => {
  it("counts a shared kernel once", () => {
    const ks = kernelsOf([op("q", ["q"], 1), op("qk", ["attention"], 5), op("softmax", ["attention"], 5), op("pv", ["attention"], 5)]);
    expect(ks.map((k) => k.ops.length)).toEqual([1, 3]);
    expect(ks.reduce((s, k) => s + k.price.time_s, 0)).toBe(6);
  });
  it("leaves out operations the engine gave no price", () => expect(kernelsOf([{ ...op("x", ["x"], 1), price: null }])).toEqual([]));
  it("names what a kernel waits for", () => expect(["compute:mxu", "compute:vpu:div", "memory:hbm", "memory:local", "link:hbm_attachment", "link:logic_controller_to_bank", "launch"].map((b) => waitOf(b)[1])).toEqual(["Matrix units", "Vector units", "HBM", "SRAM", "HBM pins and wires", "On-chip bus", "Order and launch"]));
});
