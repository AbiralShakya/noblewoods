import { describe, expect, it } from "vitest";
import { fmtNum } from "./config";

describe("fmtNum", () => {
  it("formats [1, 10) with decimal precision, never scientific", () => {
    expect(fmtNum(9.6107, 1)).toBe("9.6");
    expect(fmtNum(8.5899, 1)).toBe("8.6");
    expect(fmtNum(9.6107, 2)).toBe("9.61");
    expect(fmtNum(9.6107, 3)).toBe("9.61");
    expect(fmtNum(9.96, 1)).toBe("10");
    expect(fmtNum(8.6, 0)).toBe("9");
  });

  it("formats [10, 1000) with one decimal", () => {
    expect(fmtNum(45.1662, 1)).toBe("45.2");
    expect(fmtNum(45.1662, 3)).toBe("45.2");
    expect(fmtNum(45.1662, 0)).toBe("45");
    expect(fmtNum(99.96, 1)).toBe("100");
    expect(fmtNum(512.7, 1)).toBe("513");
  });

  it("formats [0.01, 1) with significant digits in fixed-point", () => {
    expect(fmtNum(0.0436, 2)).toBe("0.044");
    expect(fmtNum(0.24, 1)).toBe("0.24");
    expect(fmtNum(0.1, 1)).toBe("0.1");
    expect(fmtNum(0.0436, 3)).toBe("0.0436");
  });

  it("never emits scientific notation in [0.01, 1000)", () => {
    for (const v of [0.01, 0.0999, 0.5, 0.999, 1, 1.05, 3.05, 9.6107, 9.99, 10, 45.17, 99.99, 100.4, 999.4]) {
      for (const d of [0, 1, 2, 3]) {
        expect(fmtNum(v, d)).not.toMatch(/e/i);
        expect(fmtNum(-v, d)).not.toMatch(/e/i);
      }
    }
  });

  it("formats large values", () => {
    expect(fmtNum(1500, 0)).toBe((1500).toLocaleString(undefined, { maximumFractionDigits: 0 }));
    expect(fmtNum(1500, 0)).not.toMatch(/e/i);
    expect(fmtNum(1e7, 2)).toBe("1.00e+7");
  });

  it("handles zero and missing values", () => {
    expect(fmtNum(0, 1)).toBe("0");
    expect(fmtNum(null, 1)).toBe("—");
    expect(fmtNum(undefined, 1)).toBe("—");
    expect(fmtNum(Number.NaN, 1)).toBe("—");
  });
});
