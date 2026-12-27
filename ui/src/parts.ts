import { isOnDieTier, pickCalloutTiers } from "./archClassifier";
import { fmtBw, fmtCap } from "./config";
import { memoryLevelName } from "./labels";
import type { BindingSegment, EvaluateResponse, MemoryRow } from "./types";

/** What the drawing is about: where the time, energy, heat, area or memory of a design is. */
export type StageLens = "bottleneck" | "energy" | "thermal" | "floorplan" | "memory";

type Rec = Record<string, unknown>;
export const asRec = (v: unknown): Rec => (v && typeof v === "object" && !Array.isArray(v) ? (v as Rec) : {});
export const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/**
 * The part of a drawing that a step-time or energy component belongs to. Null for a component no part of the chip
 * accounts for, such as a kernel launch or a clock crossing: lighting the matrix arrays for those would blame the
 * wrong block.
 */
export function bindingRole(label?: string | null): string | null {
  const l = (label ?? "").toLowerCase();
  if (!l || /kernel|launch|clock|crossing/.test(l)) return null;
  // The engine names memory outside the die by its pins and memory on it by its bandwidth.
  if (/ pin rate$/.test(l)) return "memory";
  if (/ bandwidth$/.test(l) || /sram|cache/.test(l)) return "sram";
  if (/hbm|dram|ddr|memory/.test(l)) return "memory";
  if (/vector|vpu/.test(l)) return "vpu";
  if (/interconnect|link|network|pcie|switch|stitch|bus\b|tsv/.test(l)) return "wire";
  return /matrix|array|mxu|tensor/.test(l) ? "mxu" : null;
}

/**
 * What a part of the step does. The engine describes every interconnect as traffic between chips, but one it names
 * ("logic controller to bank", "hbm2e dq") is a path of its own, often inside a single chip.
 */
export function segmentDetail(s: Pick<BindingSegment, "label" | "detail">): string | undefined {
  const path = /^interconnect \((.+)\)$/i.exec(s.label)?.[1];
  return path && /collective/i.test(s.detail ?? "") ? `Data transfer over the ${path} path` : s.detail;
}

/** Whether a drawn role is part of a named one: die-to-die bridges are links, and compute is arrays and vector units. */
export const isPart = (role: string, of: string | null) =>
  role === of || (of === "wire" && role === "bridge") || (of === "compute" && (role === "mxu" || role === "vpu"));

export const samePart = (a?: string | null, b?: string | null) => a != null && b != null && (isPart(a, b) || isPart(b, a));

/** What is lit: a part of the chip and, when a table row lit it, that row's name and what it says. */
export interface Focus {
  /** Null for a row that belongs to no one part. */
  role: string | null;
  row?: { label: string; note: string };
}

/** A part's share of its total, always to one decimal so that a column of them lines up. A real but tiny part is not 0. */
export const fmtShare = (pct: number, amount: number | null = pct) => (pct < 0.05 && (amount ?? 0) > 0 ? "<0.1%" : `${pct.toFixed(1)}%`);

export interface Region { label: string; role: string | null; mm2: number }

/** How one compute die is divided, largest region first. No regions when the design does not say. */
export function dieArea(result: EvaluateResponse | null): { regions: Region[]; total: number | null; offDieMemory: number | null } {
  const ab = asRec(asRec(asRec(result?.raw_summary).snapshot).area_breakdown);
  const named: Array<[string, string | null, unknown]> = [
    ["Compute (matrix + vector)", "compute", ab.compute_mm2],
    ["On-die SRAM", "sram", ab.sram_mm2],
    ["Controllers, other and unused", null, ab.other_mm2],
  ];
  return {
    regions: named.map(([label, role, v]) => ({ label, role, mm2: asNum(v) ?? -1 })).filter((r) => r.mm2 >= 0).sort((a, b) => b.mm2 - a.mm2),
    total: asNum(ab.total_die_mm2) ?? result?.headline?.die_area_mm2 ?? null,
    offDieMemory: asNum(ab.off_die_memory_mm2),
  };
}

/** A memory level: its row, and the block it is in. A cache bonded under the compute dies is SRAM, not one of the DRAM stacks. */
export const tierFocus = (r: MemoryRow): Focus => ({
  role: !isOnDieTier(r) && r.technology !== "sram" ? "memory" : /regist|mxu|array/i.test(r.tier) ? "mxu" : "sram",
  row: { label: memoryLevelName(r.tier), note: `${fmtCap(r.capacity_gb)} · ${fmtBw(r.bandwidth_gb_s)}` },
});

/** What a tab is about until something is pointed at: the largest part, or the largest memory. Null where nothing is ranked. */
export function lensTop(lens: StageLens, result: EvaluateResponse | null): Focus | null {
  if (lens === "bottleneck") {
    const c = [...(result?.binding_chain ?? [])].sort((a, b) => b.share_pct - a.share_pct)[0];
    return c ? { role: bindingRole(c.label), row: { label: c.label, note: `${fmtShare(c.share_pct, c.time_ms)} of step` } } : null;
  }
  if (lens === "energy") {
    const r = [...(result?.energy_breakdown ?? [])].sort((a, b) => b.mj_per_token - a.mj_per_token)[0];
    return r ? { role: bindingRole(r.label), row: { label: r.label, note: r.share_pct != null ? `${fmtShare(r.share_pct)} of energy` : "Largest share of energy" } } : null;
  }
  if (lens === "floorplan") {
    const { regions: [r], total } = dieArea(result);
    return r ? { role: r.role, row: { label: r.label, note: total ? `${fmtShare((r.mm2 / total) * 100)} of die` : `${r.mm2.toFixed(0)} mm²` } } : null;
  }
  if (lens === "memory") {
    const { offDie, onDie } = pickCalloutTiers(result?.memory_table);
    const r = offDie ?? onDie;
    return r ? tierFocus(r) : null;
  }
  return null;
}
