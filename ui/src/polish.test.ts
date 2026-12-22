/// <reference types="vite/client" />
import { parse } from "yaml";
import { describe, expect, it } from "vitest";
import example from "../../examples/serving/speculative.yaml?raw";
import { nearestPoint, tipPosition } from "./chartTip";
import { operandIngressLabel, processNote } from "./labels";
import { clampSpec, specStudyYaml, tokensPerRound } from "./specDecode";

describe("tipPosition", () => {
  const plot = { width: 326, height: 280 };
  const tip = { width: 180, height: 90 };

  it("sits right of the point, and left of it near the right edge", () => {
    expect(tipPosition(60, 200, tip, plot)).toEqual({ left: 72, top: 98 });
    expect(tipPosition(300, 200, tip, plot).left).toBe(108);
  });

  it("never leaves the plot", () => {
    for (let x = 0; x <= plot.width; x += 13) for (let y = 0; y <= plot.height; y += 13) {
      const { left, top } = tipPosition(x, y, tip, plot);
      expect(left).toBeGreaterThanOrEqual(0);
      expect(top).toBeGreaterThanOrEqual(0);
      expect(left + tip.width).toBeLessThanOrEqual(plot.width);
      expect(top + tip.height).toBeLessThanOrEqual(plot.height);
    }
    expect(tipPosition(50, 50, { width: 400, height: 90 }, plot).left).toBe(0);
  });
});

it("snaps to the nearest point within reach only", () => {
  const pts = [{ id: "a", px: 10, py: 10 }, { id: "b", px: 30, py: 10 }];
  expect(nearestPoint(pts, 24, 12)?.id).toBe("b");
  expect(nearestPoint(pts, 200, 200)).toBeNull();
});

it("gives every operand-ingress row its own name", () => {
  const at = "hardware.compute.mxu.operand_ingress_bytes_per_s";
  expect([at, `${at}_by_format.bf16`, `${at}_by_format.int8`].map(operandIngressLabel))
    .toEqual(["Operand ingress", "Operand ingress · BF16", "Operand ingress · INT8"]);
});

describe("processNote", () => {
  const yaml = (hw: string) => `hardware:\n  extends: fabric_hbm\n${hw}workload:\n  model: qwen3_8b\n`;
  it("speaks only when ASAP7 is selected on a 45 nm fabric", () => {
    expect(processNote(yaml("  process: asap7\n"))).toContain("no effect");
    expect(processNote(yaml(""))).toBeNull();
    expect(processNote("hardware: fabric_hbm\n")).toBeNull();
    expect(processNote(yaml("  process: asap7\n  dies: [{name: logic, node: asap7}]\n"))).toBeNull();
    expect(processNote("hardware:\n  extends: amd_mi300x\n  process: asap7\n")).toBeNull();
  });
});

describe("speculative decode", () => {
  it("counts the verifier's token in the expected round", () => {
    expect(tokensPerRound({ lookahead: 4, acceptance: 0 })).toBe(1);
    expect(tokensPerRound({ lookahead: 4, acceptance: 1 })).toBe(5);
    expect(tokensPerRound({ lookahead: 2, acceptance: 0.5 })).toBe(1.75);
  });

  it("keeps stored settings in range", () => {
    expect(clampSpec({ lookahead: 99, acceptance: 7 })).toEqual({ lookahead: 16, acceptance: 1 });
    expect(clampSpec({ lookahead: NaN, acceptance: "x" as never })).toEqual({ lookahead: 4, acceptance: 0.6 });
  });

  it("writes the bundled example study at its settings", () => {
    expect(parse(specStudyYaml({ lookahead: 4, acceptance: 0.6 }))).toEqual(parse(example));
    expect(parse(specStudyYaml({ lookahead: 6, acceptance: 0.75 })).schedule).toMatchObject({ lookahead: 6, acceptance: 0.75 });
  });
});
