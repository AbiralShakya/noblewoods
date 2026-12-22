/** What the row-by-row lenses of the comparison draw: which number, on which scale, sorted by what. */
import { baseColumns, type CompareColumn } from "./compareTable";
import type { SeriesSummary } from "./frontierSummary";

export type BarLens = "area" | "power_thermal" | "memory";

export const AREA_PARTS = [
  { key: "compute_mm2", label: "Compute", color: "var(--s1)" },
  { key: "sram_mm2", label: "On-die SRAM", color: "var(--s3)" },
  { key: "other_mm2", label: "Other", color: "var(--rule-strong)" },
] as const;

export const areaParts = (sum: SeriesSummary) => AREA_PARTS.flatMap((a) => {
  const v = sum.areaBreakdown?.[a.key];
  return v ? [{ ...a, v }] : [];
});

export const totalArea = (sum: SeriesSummary) => sum.area ?? (areaParts(sum).reduce((t, a) => t + a.v, 0) || null);

/** Power of one chip. The table's own power column covers the installed system, so the two sort differently. */
const CHIP_POWER = "chipPower";

/** The number a lens draws, as a column to sort by. Its value is exactly what the bar's length and label state. */
export function barColumn(lens: BarLens): CompareColumn {
  const base = (id: string) => baseColumns().find((c) => c.id === id)!;
  if (lens === "area") return { ...base("area"), value: totalArea };
  if (lens === "memory") return { ...base("memBw"), label: "Bandwidth" };
  return { ...base("power"), id: CHIP_POWER, label: "Chip power", title: "Power of one active chip", value: (s) => s.chipPower };
}

/**
 * The sort in effect: always one with a header on screen to show it and to change it. A sort by a column the lens took
 * out of the table becomes a sort by the lens's bars.
 */
export function activeSort(key: string, shown: CompareColumn[], bar: CompareColumn | null): string {
  const k = key === CHIP_POWER && bar?.id !== CHIP_POWER ? "power" : key;
  if (!bar || k === "name" || shown.some((c) => c.id === k)) return k;
  return bar.id;
}

/** How many times the next value a bar must be before it is cut short. */
const OUTLIER = 10;
/** Share of the room that drawn-to-scale bars get beside one that is cut short, so that it stays the longest. */
const BESIDE_CUT = 0.8;

export interface BarScale {
  /** Share of the room a value's bar takes. */
  fraction: (v: number) => number;
  /** Whether the value is off the scale: its bar is cut short, and marked so. */
  isCut: (v: number) => boolean;
  anyCut: boolean;
}

/**
 * One scale for the bars shown. A few values far above all others (a wafer among dies) would shrink the rest to
 * nothing, so they are cut short and the others keep a scale of their own. Two values are always drawn to scale: there
 * is nothing else to compare.
 */
export function barScale(values: number[]): BarScale {
  const v = values.filter((x) => x > 0).sort((a, b) => b - a);
  let cut = 0, widest = OUTLIER;
  for (let n = 1; n < v.length - n; n++) {
    const ratio = v[n - 1] / v[n];
    if (ratio >= widest) { widest = ratio; cut = n; }
  }
  const top = v[cut] ?? 0;
  const isCut = (x: number) => cut > 0 && x > top;
  return { isCut, anyCut: cut > 0, fraction: (x) => (top <= 0 || x <= 0 ? 0 : isCut(x) ? 1 : (x / top) * (cut ? BESIDE_CUT : 1)) };
}

/** The shortest bar, in px: visible, however small the value. */
export const MIN_BAR = 4;
/** Gap between the regions of a bar, in px. Below this width the gaps would take the place of the regions. */
export const regionGap = (barPx: number) => (barPx < 24 ? 0 : 2);
