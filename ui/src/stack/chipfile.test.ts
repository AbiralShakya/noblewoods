import { describe, expect, it } from "vitest";
import { parseDocument } from "yaml";
import { setPath, stated } from "./chipfile";
import { NOTES } from "./notes";
import chip from "../../../examples/chips/nw45_vlsr_realistic.yaml?raw";

const corrected = { "45": { corner: "slow", array_glitches: "spice" }, "7": { corner: "slow" }, other: { corner: "slow" } };

describe("accuracy: corrected", () => {
  it("is written out for the pages, by node, and a stated choice wins", () => {
    expect(stated({ accuracy: "corrected", process: { node: "nangate45" } }, corrected).accuracy).toEqual(corrected["45"]);
    expect(stated({ accuracy: { use: "corrected", corner: "library" }, process: { node: "asap7" } }, corrected).accuracy).toEqual({ corner: "library" });
    expect(stated({ accuracy: { corner: "library" } }, corrected).accuracy).toEqual({ corner: "library" });
  });
  it("keeps the other corrections when one changes", () => {
    const d = parseDocument("accuracy: corrected\n"); setPath(d, "accuracy.array_glitches", "counted");
    expect(d.toJS()).toEqual({ accuracy: { use: "corrected", array_glitches: "counted" } });
  });
  it("takes every change a page offers", () => {
    const edits = Object.values(NOTES).flatMap((n) => n.sweeps).filter((s) => s.edit);
    expect(edits.length).toBeGreaterThan(20);
    for (const s of edits) { const d = parseDocument(chip); for (const [path, value] of s.edit!) setPath(d, path, value); expect(parseDocument(d.toString()).errors, s.change).toEqual([]); }
  });
});
