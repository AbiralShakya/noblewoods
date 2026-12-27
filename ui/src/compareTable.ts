import { metricById, type MetricDef } from "./canvasPrompt";
import { fmtNum, fmtSmall } from "./config";
import type { SeriesSummary } from "./frontierSummary";
import type { FrontierSeries } from "./types";

/** One number of a design, as the comparison lists, sorts and compares it. */
export interface CompareColumn {
  id: string;
  label: string;
  unit: string;
  title: string;
  /** Pixels, padding included. */
  width: number;
  /** Order in which columns claim the room there is: the highest number gives way first. */
  rank: number;
  value: (sum: SeriesSummary) => number | null;
  format: (v: number) => string;
  /** The better direction. Null for a resource such as die area: more of it is a choice, not a result. */
  better: "high" | "low" | null;
  /** The user added it and can take it away. */
  pinned?: boolean;
}

/** The numbers every comparison lists. All of one row comes from a single evaluated point, so it always adds up. */
export function baseColumns(phase = "decode"): CompareColumn[] {
  const prefill = phase === "prefill";
  return [
    { id: "throughput", label: "Throughput", unit: "tok/s", title: "All requests together", width: 74, rank: 0, value: (s) => s.throughput, format: (v) => fmtNum(v, 1), better: "high" },
    {
      id: "interactivity", label: prefill ? "Per request" : "Per user", unit: "tok/s", width: prefill ? 82 : 62, rank: 2, better: "high",
      title: prefill ? "How fast one prompt is read at this batch" : "What one user sees at this batch",
      value: (s) => s.interactivity, format: (v) => fmtNum(v, 1),
    },
    { id: "energy", label: "Energy", unit: "mJ/tok", title: "Per token, for the chips that run the model", width: 62, rank: 3, value: (s) => s.energyMj, format: (v) => fmtNum(v, 1), better: "low" },
    { id: "power", label: "Power", unit: "W", title: "The chips that run the model", width: 58, rank: 4, value: (s) => s.systemPower, format: (v) => fmtNum(v, 1), better: "low" },
    { id: "area", label: "Die area", unit: "mm²", title: "Compute silicon of one chip", width: 62, rank: 5, value: (s) => s.area, format: (v) => fmtNum(v, 0), better: null },
    { id: "memBw", label: "Bandwidth", unit: "TB/s", title: "Memory bandwidth of one chip: off its compute die, or its SRAM where there is no other", width: 76, rank: 6, value: (s) => (s.memBw != null ? s.memBw / 1000 : null), format: (v) => fmtNum(v, 2), better: null },
    { id: "memCap", label: "Capacity", unit: "GiB", title: "Memory capacity of one chip", width: 64, rank: 7, value: (s) => (s.memCap != null ? (s.memCap * 1e9) / 2 ** 30 : null), format: (v) => fmtNum(v, 1), better: null },
  ];
}

/** Metrics a listed column already states. tok/s/W is 1000 divided by mJ/tok, so plotting it needs no second column. */
const STATED_BY: Record<string, string> = {
  throughput_tps: "throughput", energy_j_per_token: "energy", tok_s_per_w: "energy", power_w: "power", memory_bw_gb_s: "memBw",
};

/** Whether a metric is already one of these columns, in the same unit. */
export function listsMetric(columns: CompareColumn[], id: string): boolean {
  return columns.some((c) => c.id === id || (id !== "tok_s_per_w" && c.id === STATED_BY[id]));
}

function metricColumn(m: MetricDef, phase: string, pinned: boolean): CompareColumn {
  const name = m.label.replace(/ \(.*/, "");
  const label = m.formula || name.length > 12 ? m.shortLabel : name;
  return {
    id: m.id, label, unit: m.formula ? "formula" : m.unit, title: m.label, rank: 1, pinned,
    width: Math.max(66, Math.min(120, Math.round(label.length * 6.2) + 26)),
    value: (s) => (s.op ? m.extract(s.op, phase) : null),
    format: (v) => (v < 0 ? fmtNum(v, 2) : fmtSmall(v, 2)),
    better: m.unit === "%" ? null : m.higherIsBetter ? "high" : "low",
  };
}

/**
 * Every column of the comparison in reading order: results, then the plotted metric and the metrics the user added, then
 * the hardware behind them. A quantity is never listed twice.
 */
export function compareColumns({ phase, plotted, pinned, custom }: {
  phase: string;
  /** The metric on the chart's Y axis, while there is a chart. */
  plotted: string | null;
  pinned: string[];
  custom: MetricDef[];
}): CompareColumn[] {
  const base = baseColumns(phase);
  const extra: CompareColumn[] = [];
  for (const id of pinned) {
    // Asked for in the unit it is already listed in: make sure that column stays, instead of repeating it.
    const stated = id === "tok_s_per_w" ? undefined : base.find((c) => c.id === STATED_BY[id]);
    if (stated) { stated.rank = 1; stated.pinned = true; } else extra.push(metricColumn(metricById(id, custom), phase, true));
  }
  if (plotted && !STATED_BY[plotted] && !pinned.includes(plotted)) extra.push(metricColumn(metricById(plotted, custom), phase, false));
  const at = base.findIndex((c) => c.id === "power");
  return [...base.slice(0, at), ...extra, ...base.slice(at)];
}

/** The columns that fit in `room` pixels, in reading order. The first one always shows. */
export function visibleColumns(columns: CompareColumn[], room: number): CompareColumn[] {
  let left = room;
  const keep = new Set<string>();
  for (const c of [...columns].sort((a, b) => a.rank - b.rank)) {
    if (keep.size && c.width > left) break;
    keep.add(c.id);
    left -= c.width;
  }
  return columns.filter((c) => keep.has(c.id));
}

/** The best value a column shows, or null where being best means nothing. */
export function bestValue(column: CompareColumn, sums: SeriesSummary[]): number | null {
  const vals = column.better ? sums.flatMap((s) => column.value(s) ?? []) : [];
  if (vals.length < 2 || vals.every((v) => v === vals[0])) return null;
  return column.better === "high" ? Math.max(...vals) : Math.min(...vals);
}

/**
 * Order designs by one column. In either direction designs that cannot run come last, and just above them designs that
 * do not report the value: neither is the best or the worst at anything.
 */
export function sortDesigns<R extends { s: Pick<FrontierSeries, "name">; sum: SeriesSummary }>(
  rows: R[], key: string, asc: boolean, columns: CompareColumn[] = baseColumns(),
): R[] {
  const dir = asc ? 1 : -1;
  // A column that is gone (a metric no longer plotted) leaves the default order.
  const column = columns.find((c) => c.id === key) ?? columns[0];
  return [...rows].sort((a, b) => {
    if (a.sum.feasible !== b.sum.feasible) return a.sum.feasible ? -1 : 1;
    if (key === "name") return a.s.name.localeCompare(b.s.name) * dir;
    const x = column.value(a.sum), y = column.value(b.sum);
    if (x == null || y == null) return x === y ? 0 : x == null ? 1 : -1;
    return (x - y) * dir;
  });
}

/** The design that stands for the comparison where only one can: its baseline, else its top row. */
export function leadDesign<R extends { id: string; sum: SeriesSummary | null }>(rows: R[], baselineId: string | null): { id: string; is: "baseline" | "top row" } | null {
  const baseline = rows.find((r) => r.id === baselineId && r.sum?.feasible);
  if (baseline) return { id: baseline.id, is: "baseline" };
  return rows.length ? { id: rows[0].id, is: "top row" } : null;
}

export const HEAD_H = 36, FOOT_H = 40, ACTIONS_W = 30;
/** Three lines of text at least; at most the six a design's description takes. */
const ROW_MIN = 56, ROW_MAX = 150;
const NAME_MIN = 226, NAME_IDEAL = 330;
/** Narrower than this the chart goes above the designs, where both have the full width. */
export const SIDE_BY_SIDE_MIN = 900;
const CHART_MIN = 340;

/** Rows share the height there is. Many designs get compact rows and only then a scroll bar; few get large drawings. */
export function rowHeight(room: number, count: number): number {
  return Math.max(ROW_MIN, Math.min(ROW_MAX, Math.floor(room / Math.max(1, count))));
}

/** Width of the design list. Left alone it takes what its columns need, up to half of the pane, or a little more of a small one. */
export function listWidth(pane: number, chosen: number | null, columns: CompareColumn[]): number {
  if (chosen != null) return Math.round(Math.max(NAME_MIN + columns[0].width + ACTIONS_W, Math.min(pane - CHART_MIN, chosen)));
  const most = Math.max(pane / 2, Math.min(560, pane * 0.55));
  return Math.round(Math.min(most, NAME_IDEAL + columns.reduce((w, c) => w + c.width, ACTIONS_W)));
}

/** Room the numbers have once the design's own cell, drawing and all, is wide enough to read. */
export const columnRoom = (list: number) => list - ACTIONS_W - Math.max(NAME_MIN, Math.round(list * 0.38));

/**
 * A color slot per design that it keeps for as long as it is compared. Slots by position would repaint every design
 * below one that is removed.
 */
export function assignSlots(held: ReadonlyMap<string, number>, ids: string[]): Map<string, number> {
  const next = new Map(ids.flatMap((id) => (held.has(id) ? [[id, held.get(id)!] as const] : [])));
  const used = new Set(next.values());
  for (const id of ids) {
    if (next.has(id)) continue;
    let slot = 0;
    while (used.has(slot)) slot++;
    used.add(slot);
    next.set(id, slot);
  }
  return next;
}
