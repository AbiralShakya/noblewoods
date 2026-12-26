import type { FrontierPoint, FrontierSeries, Headline } from "./types";

/**
 * What one design's row shows. Every number that depends on the workload comes from a single evaluated point, the solid
 * dot on its curve: the requested `batch`, or else the one with the highest throughput. A value that point lacks stays
 * null and is never borrowed from another batch. Power and energy are of the chips that run the model, so energy ×
 * throughput = power in every row.
 */
export function summarizeSeries(s: FrontierSeries, batch: number | null = null) {
  const asked = batch == null ? s.points : s.points.filter((pt) => pt.batch === batch);
  const op = asked.filter((pt) => pt.feasible).reduce<FrontierPoint | null>(
    (best, pt) => (best == null || (pt.throughput_tps ?? -1) > (best.throughput_tps ?? -1) ? pt : best),
    null,
  );
  return {
    op,
    feasible: op != null,
    /** Stands for a design that cannot run: its first point, the smallest batch and so the one closest to running. */
    refused: op ? null : asked.find((pt) => pt.infeasible_reason ?? pt.refusal_reason) ?? asked[0] ?? null,
    /** The smallest batch above the listed one that has no result. It may be all that keeps the throughput from peaking later. */
    beyond: op && asked.filter((pt) => !pt.feasible && pt.batch > op.batch).reduce<FrontierPoint | null>((first, pt) => (first && first.batch < pt.batch ? first : pt), null),
    batch: op?.batch ?? null,
    throughput: op?.throughput_tps ?? null,
    interactivity: op?.interactivity_tps ?? null,
    energyMj: op?.energy_j_per_token != null ? op.energy_j_per_token * 1000 : null,
    systemPower: op?.system_power_w ?? null,
    chipPower: op?.power_w ?? null,
    powerDensity: op?.power_density_w_mm2 ?? null,
    maxWmm2: op?.max_w_per_mm2 ?? null,
    area: op?.die_area_mm2 ?? null,
    areaBreakdown: op?.area_breakdown ?? null,
    memBw: op?.memory_bw_gb_s ?? null,
    memCap: op?.memory_cap_gb ?? null,
    memTech: op?.memory_tech ?? null,
    memNote: op?.memory_note ?? null,
    samplerNote: op?.sampler_note ?? null,
    caution: op?.caution ?? null,
    formats: op?.formats ?? null,
    formatNote: op?.format_note ?? null,
    binding: op?.binding_label ?? null,
  };
}

/** Every plotted point as CSV, one row per design and batch. */
export function pointsCsv(series: FrontierSeries[]): string {
  const columns: Array<[string, (p: FrontierPoint) => unknown]> = [
    ["design", (p) => p.chip_name], ["batch", (p) => p.batch], ["feasible", (p) => p.feasible],
    ["tokens_per_s", (p) => p.throughput_tps], ["tokens_per_s_per_user", (p) => p.interactivity_tps], ["step_time_ms", (p) => p.step_time_ms],
    ["energy_j_per_token", (p) => p.energy_j_per_token], ["power_w", (p) => p.system_power_w], ["chips", (p) => p.chips], ["installed_chips", (p) => p.installed_chips], ["installed_power_w", (p) => p.installed_power_w], ["tokens_per_s_per_w", (p) => p.tok_s_per_w],
    ["die_area_mm2", (p) => p.die_area_mm2], ["usd_per_m_tokens", (p) => p.cost_per_m_tok], ["memory_bw_gb_s", (p) => p.memory_bw_gb_s],
    ["formats", (p) => p.formats], ["bottleneck", (p) => p.binding_label], ["memory_note", (p) => p.memory_note], ["sampler_note", (p) => p.sampler_note], ["infeasible_category", (p) => p.infeasible_category], ["refusal", (p) => p.refusal_reason],
  ];
  const cell = (v: unknown) => {
    const s = v == null ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(([name]) => name), ...series.flatMap((s) => s.points.map((p) => columns.map(([, get]) => cell(get(p)))))]
    .map((row) => row.join(",")).join("\n") + "\n";
}

export type SeriesSummary = ReturnType<typeof summarizeSeries>;

/** Power of the chips that run the model. One chip's power stands in only for a one-chip step, never for a larger one. */
export function systemPower(h?: Headline | null): number | null {
  if (h?.system_power_w != null) return h.system_power_w;
  return (h?.chips ?? h?.installed_chips) === 1 ? h?.power_w ?? null : null;
}

/** "1 of 8 chips": how many run the model, which power and energy are for, of the installed ones. */
export function systemLabel(pt: Pick<FrontierPoint, "chips" | "installed_chips"> | null): string {
  const active = pt?.chips ?? 1;
  const installed = pt?.installed_chips ?? active;
  if (installed <= 1) return "1 chip";
  return active < installed ? `${active} of ${installed} chips` : `${installed} chips`;
}
