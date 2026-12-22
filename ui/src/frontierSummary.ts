import type { FrontierPoint, FrontierSeries } from "./types";

/**
 * What one design card and table row show. Every workload-dependent number comes from a single evaluated point, the
 * batch with the highest throughput, and a value that point lacks stays null: it is never borrowed from another batch.
 * `system` power covers every installed chip, as energy per token does, so energy × throughput = power on every card.
 * Batch-1 interactivity is the one exception and is labelled B1 wherever it is shown.
 */
export function summarizeSeries(s: FrontierSeries) {
  const ok = s.points.filter((pt) => pt.feasible);
  const b1 = ok.find((pt) => pt.batch === 1) ?? null;
  const op = ok.reduce<FrontierPoint | null>(
    (best, pt) => (best == null || (pt.throughput_tps ?? -1) > (best.throughput_tps ?? -1) ? pt : best),
    null,
  );
  return {
    op,
    b1,
    feasible: op != null,
    refusal: s.points.find((pt) => !pt.feasible && pt.refusal_reason)?.refusal_reason ?? null,
    batch: op?.batch ?? null,
    throughput: op?.throughput_tps ?? null,
    energyMj: op?.energy_j_per_token != null ? op.energy_j_per_token * 1000 : null,
    systemPower: op?.system_power_w ?? null,
    chipPower: op?.power_w ?? null,
    b1Interactivity: b1?.interactivity_tps ?? null,
    powerDensity: op?.power_density_w_mm2 ?? null,
    maxWmm2: op?.max_w_per_mm2 ?? null,
    area: op?.die_area_mm2 ?? null,
    areaBreakdown: op?.area_breakdown ?? null,
    memBw: op?.memory_bw_gb_s ?? null,
    memCap: op?.memory_cap_gb ?? null,
    memTech: op?.memory_tech ?? null,
    binding: op?.binding_label ?? null,
  };
}

export type SeriesSummary = ReturnType<typeof summarizeSeries>;

/** "8 chips, 1 active" for the system the power and energy cover. */
export function systemLabel(pt: Pick<FrontierPoint, "chips" | "installed_chips"> | null): string {
  const active = pt?.chips ?? 1;
  const installed = pt?.installed_chips ?? active;
  if (installed <= 1) return "1 chip";
  return active < installed ? `${installed} chips, ${active} active` : `${installed} chips`;
}
