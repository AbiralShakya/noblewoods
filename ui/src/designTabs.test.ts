import { describe, expect, it } from "vitest";
import {
  closeTabInLayout, findDesignTab, focusCompareInLayout, initialDockLayout, openDocInLayout, updateDocInLayout, type DockLayout,
} from "./components/DockWorkspace";
import { designHwId, effectiveYamlOf, isEdited, mergeAssumptions, newDesignDoc, presetYaml, type DesignDoc } from "./designDoc";
import { readPath } from "./config";
import type { Assumption } from "./types";

const yaml = (hw: string, context = 4096) =>
  `hardware:\n  extends: ${hw}\nworkload:\n  model: qwen3_8b\n  phase: decode\n  batch: 1\n  context: ${context}\n`;
const FINAL = "chip:nw45_final";
const VLSR = "chip:nw45_vlsr";
const NAMES: Record<string, string> = { [FINAL]: "nw45_final", [VLSR]: "nw45_vlsr", fabric_hbm: "HBM3 Fabric" };
const titleFor = (id: string) => NAMES[id] ?? id;

const open = (layout: DockLayout, y: string, replace = false) =>
  openDocInLayout(layout, newDesignDoc(y), { title: titleFor(designHwId(y)), replace });
const active = (layout: DockLayout) => {
  const g = layout.groups.find((x) => x.id === layout.activeGroupId)!;
  return g.tabs.find((t) => t.id === g.activeTabId)!;
};
const override = (path: string, value: unknown) => (d: DesignDoc): DesignDoc =>
  ({ ...d, overrides: [...d.overrides, { path, value, origin: "clicked" }] });

describe("design tabs carry their own design", () => {
  it("shows the neighbour's own configuration after the active tab is closed", () => {
    let l = open(open(initialDockLayout(), yaml(FINAL)), yaml(VLSR));
    expect(active(l).title).toBe("nw45_vlsr");
    l = closeTabInLayout(l, "g1", active(l).id);
    expect(active(l).title).toBe("nw45_final");
    expect(designHwId(effectiveYamlOf(active(l).doc!))).toBe(FINAL);
  });

  it("keeps edits across a tab switch, on the edited tab only", () => {
    let l = open(open(initialDockLayout(), yaml(FINAL)), yaml(VLSR));
    const vlsr = active(l).id;
    l = updateDocInLayout(l, vlsr, override("workload.phase", "prefill"), titleFor);
    const final = findDesignTab(l, FINAL)!;
    l = { ...l, groups: l.groups.map((g) => ({ ...g, activeTabId: final.id })) };
    expect(readPath(effectiveYamlOf(active(l).doc!), "workload.phase")).toBe("decode");
    l = { ...l, groups: l.groups.map((g) => ({ ...g, activeTabId: vlsr })) };
    expect(readPath(effectiveYamlOf(active(l).doc!), "workload.phase")).toBe("prefill");
  });

  it("keeps edits when the same design is opened again, and replaces them for another configuration", () => {
    let l = open(initialDockLayout(), yaml(VLSR));
    l = updateDocInLayout(l, active(l).id, override("workload.batch", 8), titleFor);
    l = open(focusCompareInLayout(l), yaml(VLSR));
    expect(readPath(effectiveYamlOf(active(l).doc!), "workload.batch")).toBe(8);
    expect(isEdited(open(l, yaml(VLSR), true).groups[0].tabs[1].doc!)).toBe(false);
    l = open(l, yaml(VLSR, 16384));
    expect(l.groups[0].tabs).toHaveLength(2);
    expect(isEdited(active(l).doc!)).toBe(false);
    expect(readPath(effectiveYamlOf(active(l).doc!), "workload.context")).toBe(16384);
  });

  it("renames a tab whose hardware is edited, and opens the original hardware beside it", () => {
    let l = open(initialDockLayout(), yaml(VLSR));
    l = updateDocInLayout(l, active(l).id, override("hardware.extends", "fabric_hbm"), titleFor);
    expect(active(l)).toMatchObject({ hwId: "fabric_hbm", title: "HBM3 Fabric" });
    l = open(l, yaml(VLSR));
    expect(l.groups[0].tabs.map((t) => t.title)).toEqual(["Overview", "HBM3 Fabric", "nw45_vlsr"]);
    expect(new Set(l.groups[0].tabs.map((t) => t.id)).size).toBe(3);
  });

  it("keeps a custom chip's title through workload edits", () => {
    let l = openDocInLayout(initialDockLayout(), newDesignDoc(yaml("fabric_hbm")), { hwId: "__custom", title: "My chip" });
    l = updateDocInLayout(l, active(l).id, override("workload.batch", 4), titleFor);
    expect(active(l)).toMatchObject({ hwId: "__custom", title: "My chip" });
  });
});

describe("designHwId", () => {
  it("reads the preset from either hardware form and never guesses one", () => {
    expect(designHwId(yaml(VLSR))).toBe(VLSR);
    expect(designHwId("hardware: fabric_edge\n")).toBe("fabric_edge");
    expect(designHwId("hardware:\n  name: mine\n")).toBe("custom");
  });
});

describe("presetYaml", () => {
  it("runs a reference chip as one chip and a fabric at its default parallelism", () => {
    const w = { model: "qwen3_8b", phase: "prefill", context: 8192 };
    const chip = presetYaml({ id: VLSR, name: "nw45_vlsr" }, w);
    expect(readPath(chip, "workload.parallelism")).toBeUndefined();
    expect(readPath(chip, "workload.phase")).toBe("prefill");
    expect(readPath(presetYaml({ id: "fabric_hbm", name: "HBM" }, w), "workload.parallelism.tp")).toBe(4);
    const gpu = presetYaml({ id: "amd_mi300x", name: "MI300X", supported_formats: ["bf16", "fp32"] }, w);
    expect(readPath(gpu, "workload.precision")).toBeUndefined();      // unstated: the checkpoint's own
  });
});

describe("mergeAssumptions", () => {
  it("adds impact values without moving the rows on screen", () => {
    const row = (path: string, impact_pct: number | null = null): Assumption => ({ path, label: path, value: 1, impact_pct });
    const merged = mergeAssumptions(
      [row("workload.phase"), row("workload.batch"), row("workload.context")],
      [row("workload.context", 40), row("extra", 9), row("workload.batch", 5), row("workload.phase", 1)],
    );
    expect(merged.map((a) => [a.path, a.impact_pct])).toEqual([
      ["workload.phase", 1], ["workload.batch", 5], ["workload.context", 40], ["extra", 9],
    ]);
  });
});
