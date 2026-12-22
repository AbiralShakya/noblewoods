import type { EvaluateResponse } from "./types";

/** What produced this result's thermal answer. Never names a solver that did not run. */
export function thermalSolver(result: EvaluateResponse | null): string {
  if (!result) return "—";
  const th = ((result.raw_summary ?? {}).thermal ?? {}) as Record<string, unknown>;
  if (typeof th.fixed_junction_c === "number") return `None · held at ${th.fixed_junction_c} °C`;
  if (th.model === "hotspot" && (th.peak_temp_c ?? result.headline?.peak_temp_c) != null) return "HotSpot";
  if (typeof th.w_per_mm2 === "number") return "Power-density screen";
  if (th.board_limit_status === "checked") return "Board power limit";
  return "None";
}

/** One-line thermal verdict. A held junction is an input, so the only news is that cooling was not checked. */
export function thermalStatus(result: EvaluateResponse | null): string | null {
  const th = ((result?.raw_summary ?? {}).thermal ?? {}) as Record<string, unknown>;
  if (typeof th.fixed_junction_c === "number") return "Cooling not checked";
  return result?.headline?.thermal_label ?? null;
}
