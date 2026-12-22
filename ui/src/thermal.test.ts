import { expect, it } from "vitest";
import { thermalSolver, thermalStatus } from "./thermal";

const solver = (thermal: Record<string, unknown>) => thermalSolver({ ok: true, raw_summary: { thermal } });

it("names HotSpot only when it solved a temperature", () => {
  expect(solver({ model: "hotspot", peak_temp_c: 71 })).toBe("HotSpot");
  expect(solver({ model: "hotspot", peak_temp_c: null })).toBe("None");
  expect(solver({ model: "fixed_junction", fixed_junction_c: 25 })).toContain("held at 25 °C");
  expect(solver({ model: "hotspot", w_per_mm2: 0.2 })).toBe("Power-density screen");
});

it("states a held junction once and keeps every other verdict as the server words it", () => {
  const status = (thermal: Record<string, unknown>, thermal_label: string) => thermalStatus({ ok: true, raw_summary: { thermal }, headline: { thermal_label } });
  expect(status({ fixed_junction_c: 25 }, "Junction held at 25 °C for pricing; cooling not checked in fast mode")).toBe("Cooling not checked");
  expect(status({ w_per_mm2: 0.04 }, "Power-density screen OK (0.04 W/mm² of 0.5)")).toBe("Power-density screen OK (0.04 W/mm² of 0.5)");
  expect(thermalStatus(null)).toBeNull();
});
