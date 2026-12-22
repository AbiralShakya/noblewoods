import { expect, it } from "vitest";
import { thermalSolver } from "./thermal";

const solver = (thermal: Record<string, unknown>) => thermalSolver({ ok: true, raw_summary: { thermal } });

it("names HotSpot only when it solved a temperature", () => {
  expect(solver({ model: "hotspot", peak_temp_c: 71 })).toBe("HotSpot");
  expect(solver({ model: "hotspot", peak_temp_c: null })).toBe("None");
  expect(solver({ model: "fixed_junction", fixed_junction_c: 25 })).toContain("held at 25 °C");
  expect(solver({ model: "hotspot", w_per_mm2: 0.2 })).toBe("Power-density screen");
});
