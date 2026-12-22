import type { FrontierPoint, FrontierSeries, Headline } from "./types";

/**
 * What one design card and table row show. Every workload-dependent number comes from a single evaluated point, the
 * requested `batch` or else the one with the highest throughput, and a value that point lacks stays null: it is never borrowed from another batch.
 * `system` power covers every installed chip, as energy per token does, so energy × throughput = power on every card.
 * Batch-1 interactivity is the one exception and is labelled B1 wherever it is shown.
 */
export function summarizeSeries(s: FrontierSeries, batch: number | null = null) {
  const ok = s.points.filter((pt) => pt.feasible);
  const b1 = ok.find((pt) => pt.batch === 1) ?? null;
  const op = batch != null ? ok.find((pt) => pt.batch === batch) ?? null : ok.reduce<FrontierPoint | null>(
    (best, pt) => (best == null || (pt.throughput_tps ?? -1) > (best.throughput_tps ?? -1) ? pt : best),
    null,
  );
  return {
    op,
    b1,
    feasible: op != null,
    refusal: s.points.find((pt) => !pt.feasible && pt.refusal_reason && (batch == null || pt.batch === batch))?.refusal_reason ?? null,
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

/** Every plotted point as CSV, one row per design and batch. */
export function pointsCsv(series: FrontierSeries[]): string {
  const columns: Array<[string, (p: FrontierPoint) => unknown]> = [
    ["design", (p) => p.chip_name], ["batch", (p) => p.batch], ["feasible", (p) => p.feasible],
    ["tokens_per_s", (p) => p.throughput_tps], ["tokens_per_s_per_user", (p) => p.interactivity_tps], ["step_time_ms", (p) => p.step_time_ms],
    ["energy_j_per_token", (p) => p.energy_j_per_token], ["system_power_w", (p) => p.system_power_w], ["tokens_per_s_per_w", (p) => p.tok_s_per_w],
    ["die_area_mm2", (p) => p.die_area_mm2], ["usd_per_m_tokens", (p) => p.cost_per_m_tok], ["memory_bw_gb_s", (p) => p.memory_bw_gb_s],
    ["bottleneck", (p) => p.binding_label], ["refusal", (p) => p.refusal_reason],
  ];
  const cell = (v: unknown) => {
    const s = v == null ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(([name]) => name), ...series.flatMap((s) => s.points.map((p) => columns.map(([, get]) => cell(get(p)))))]
    .map((row) => row.join(",")).join("\n") + "\n";
}

export type SeriesSummary = ReturnType<typeof summarizeSeries>;

/** Power of the whole installed system. One chip's power stands in only for a one-chip system, never for a larger one. */
export function systemPower(h?: Headline | null): number | null {
  if (h?.system_power_w != null) return h.system_power_w;
  return h?.installed_chips === 1 ? h.power_w ?? null : null;
}

/** "8 chips, 1 active" for the system the power and energy cover. */
export function systemLabel(pt: Pick<FrontierPoint, "chips" | "installed_chips"> | null): string {
  const active = pt?.chips ?? 1;
  const installed = pt?.installed_chips ?? active;
  if (installed <= 1) return "1 chip";
  return active < installed ? `${installed} chips, ${active} active` : `${installed} chips`;
}

export type SortKey = "name" | "throughput" | "interactivity" | "power" | "energy" | "area" | "memBw";

const SORT_FIELD: Record<Exclude<SortKey, "name">, keyof SeriesSummary> = {
  throughput: "throughput", interactivity: "b1Interactivity", power: "systemPower", energy: "energyMj", area: "area", memBw: "memBw",
};

/**
 * Order designs by one column. In either direction designs that cannot run come last, and just above them designs that
 * do not report the value: neither is the best or the worst at anything.
 */
export function sortDesigns<R extends { s: Pick<FrontierSeries, "name">; sum: SeriesSummary }>(rows: R[], key: SortKey, asc: boolean): R[] {
  const dir = asc ? 1 : -1;
  const value = (r: R) => (key === "name" ? null : (r.sum[SORT_FIELD[key]] as number | null));
  return [...rows].sort((a, b) => {
    if (a.sum.feasible !== b.sum.feasible) return a.sum.feasible ? -1 : 1;
    if (key === "name") return a.s.name.localeCompare(b.s.name) * dir;
    const x = value(a), y = value(b);
    if (x == null || y == null) return x === y ? 0 : x == null ? 1 : -1;
    return (x - y) * dir;
  });
}
