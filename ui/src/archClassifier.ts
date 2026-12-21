import type { EvaluateResponse, MemoryRow } from "./types";

export type ArchClass =
  | "hbm25d"
  | "chiplets"
  | "dram3d"
  | "pcie_ddr5"
  | "lpddr_board"
  | "gddr_board"
  | "sram_die"
  | "wafer"
  | "rack"
  | "custom_floorplan";

export type FabricTopo = "torus2d" | "ring" | "nvswitch";

export interface FloorplanBlock {
  id: string;
  base_id: string;
  role: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  height_mm: number;
}

export interface FloorplanGeometry {
  dies: Array<{
    name: string;
    width_mm: number;
    height_mm: number;
    blocks: FloorplanBlock[];
  }>;
}

export interface ArchDetection {
  arch: ArchClass;
  topo: FabricTopo;
  stackCount: number;
  chips: number;
  floorplan: FloorplanGeometry | null;
  blockTemps: Record<string, number>;
  peakTemp: number;
  ambientTemp: number;
  limitTemp: number;
  archLabel: string;
}

interface MemoryAnalysis {
  hasHbm: boolean;
  hbmTech: string;
  hasGddr: boolean;
  gddrTech: string;
  hasBondedDram: boolean;
  hasSram3d: boolean;
  hasOffDie: boolean;
  hasLpddr: boolean;
  hasDdr5: boolean;
  hasPcie: boolean;
}

function analyzeMemory(memRows: Array<Record<string, unknown>>): MemoryAnalysis {
  let hasHbm = false;
  let hbmTech = "";
  let hasGddr = false;
  let gddrTech = "";
  let hasBondedDram = false;
  let hasSram3d = false;
  let hasOffDie = false;
  let hasLpddr = false;
  let hasDdr5 = false;
  let hasPcie = false;

  for (const m of memRows) {
    const tech = String(m.technology ?? "").toLowerCase();
    const attach = String(m.attachment ?? m.delivery ?? "").toLowerCase();
    const isOnDie = attach.includes("on_die") || (tech === "sram" && !attach.includes("stacked"));

    if (tech.includes("hbm") && !isOnDie) {
      hasHbm = true;
      hasOffDie = true;
      if (!hbmTech) hbmTech = tech;
    }
    if (tech.includes("gddr") && !isOnDie) {
      hasGddr = true;
      hasOffDie = true;
      gddrTech = tech;
    }
    if (
      tech === "bonded_dram" ||
      tech === "direct_dram" ||
      attach === "hybrid_sedram" ||
      attach === "direct_dram"
    ) {
      hasBondedDram = true;
      hasOffDie = true;
    }
    if (tech === "sram" && attach.includes("stacked_3d")) {
      hasSram3d = true;
    }
    if (tech.includes("lpddr")) {
      hasLpddr = true;
      hasOffDie = true;
    }
    if (!tech.includes("lpddr") && (tech.includes("ddr5") || tech.includes("ddr4") || tech.includes("rdimm"))) {
      hasDdr5 = true;
      hasOffDie = true;
    }
    if (attach.includes("pcie")) {
      hasPcie = true;
      hasOffDie = true;
    }
    if (!isOnDie && tech !== "sram") {
      hasOffDie = true;
    }
  }

  return { hasHbm, hbmTech, hasGddr, gddrTech, hasBondedDram, hasSram3d, hasOffDie, hasLpddr, hasDdr5, hasPcie };
}

function formatHbmLabel(hbmTech: string, hasSram3d: boolean): string {
  const upper = hbmTech.replace(/_/g, " ").toUpperCase().replace(/\d+HIGH/, "").trim();
  const tech = upper || "HBM";
  const label = `2.5D INTERPOSER · ${tech} STACKS`;
  return hasSram3d ? `${label} + 3D SRAM CACHE` : label;
}

export function detectArch(result: EvaluateResponse | null): ArchDetection {
  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const dies = (raw.dies as Array<Record<string, unknown>> | undefined) ?? [];
  const memory = (raw.memory as Record<string, Record<string, unknown>> | undefined) ?? {};
  const thermal = (raw.thermal as Record<string, unknown> | undefined) ?? {};
  const chips = Number(raw.chips ?? 1) || 1;
  const floorplan = (raw.floorplan_geometry as FloorplanGeometry | null | undefined) ?? null;
  const blockTemps = (thermal.block_temperature_c as Record<string, number> | undefined) ?? {};
  const peakTemp = Number(thermal.peak_temp_c ?? result?.headline?.peak_temp_c ?? 55);
  const ambientTemp = Number(thermal.ambient_c ?? 25);
  const limitTemp = Number(thermal.limit_c ?? 85);

  const netTopoRaw = String(raw.network_topology ?? "").toLowerCase();
  const topo: FabricTopo = netTopoRaw.includes("ring")
    ? "ring"
    : netTopoRaw.includes("switch") || netTopoRaw.includes("fat") || netTopoRaw.includes("all")
      ? "nvswitch"
      : "torus2d";

  const memRows = Object.values(memory);
  const yamlText = (result?.resolved_yaml ?? "").toLowerCase();

  let stackCount = 2;
  for (const m of memRows) {
    const att = String(m.attachment ?? m.delivery ?? "").toLowerCase();
    const tech = String(m.technology ?? "").toLowerCase();
    if (!att.includes("on_die") && tech !== "sram") {
      const inst = Number(m.instances ?? 0);
      if (inst > 0) stackCount = Math.min(8, inst);
    }
  }

  const mem = analyzeMemory(memRows);
  const base = { topo, stackCount, chips, floorplan: null as FloorplanGeometry | null, blockTemps, peakTemp, ambientTemp, limitTemp };

  if (floorplan && floorplan.dies && floorplan.dies.length > 0 && floorplan.dies[0].blocks.length > 0) {
    return { ...base, arch: "custom_floorplan", floorplan, archLabel: "CUSTOM FLOORPLAN" };
  }
  if (yamlText.includes("wafer") || yamlText.includes("wse") || Number(result?.headline?.die_area_mm2 ?? 0) > 5000) {
    return { ...base, arch: "wafer", archLabel: "300MM WAFER · STITCHED SRAM" };
  }
  if (mem.hasBondedDram) {
    return { ...base, arch: "dram3d", archLabel: "3D HYBRID BOND · STACKED DRAM" };
  }
  if (mem.hasDdr5 || mem.hasPcie) {
    return { ...base, arch: "pcie_ddr5", archLabel: "PCIE GEN5 ×16 · HOST DDR5 RDIMM" };
  }
  if (mem.hasLpddr || yamlText.includes("fabric_edge")) {
    return { ...base, arch: "lpddr_board", archLabel: "EDGE PCB · LPDDR5X BGA" };
  }
  if (mem.hasGddr) {
    const gddrLabel = mem.gddrTech.toUpperCase() || "GDDR6";
    return { ...base, arch: "gddr_board", archLabel: `DISCRETE PCB · ${gddrLabel}` };
  }
  if ((netTopoRaw || chips >= 8) && mem.hasOffDie) {
    return { ...base, arch: "rack", archLabel: `${chips}× NODE TRAY` };
  }

  const logicDieCount = dies.reduce((acc: number, d: Record<string, unknown>) => acc + (String(d.role ?? "logic") === "logic" ? Number(d.count ?? 1) : 0), 0);
  if (logicDieCount >= 2 || yamlText.includes("chiplet") || yamlText.includes("ucie") || yamlText.includes("emib")) {
    const chipletLabel = mem.hasHbm
      ? `MULTI-CHIPLET · ${formatHbmLabel(mem.hbmTech, mem.hasSram3d).replace("2.5D INTERPOSER · ", "")}`
      : "MULTI-CHIPLET · UCIE BRIDGES";
    return { ...base, stackCount: Math.max(4, stackCount), arch: "chiplets", archLabel: chipletLabel };
  }
  if (!mem.hasOffDie) {
    return { ...base, arch: "sram_die", archLabel: "ON-DIE SRAM · MESH" };
  }
  return { ...base, arch: "hbm25d", archLabel: formatHbmLabel(mem.hbmTech, mem.hasSram3d) };
}

export function archClassFromName(id: string, name: string): ArchClass {
  const s = `${id} ${name}`.toLowerCase();
  if (s.includes("wafer") || s.includes("wse")) return "wafer";
  if (s.includes("direct") || s.includes("bonded")) return "dram3d";
  if (s.includes("sram_mesh") || s.includes("sram mesh")) return "sram_die";
  if (s.includes("tenstorrent") || s.includes("wormhole") || s.includes("blackhole") || s.includes("gddr")) return "gddr_board";
  if (s.includes("ddr5") || s.includes("ddr4") || s.includes("pcie")) return "pcie_ddr5";
  if (s.includes("lpddr") || s.includes("edge")) return "lpddr_board";
  if (s.includes("chiplet") || s.includes("mi300") || s.includes("b200")) return "chiplets";
  if (s.includes("rack") || s.includes("pod") || s.includes("tray")) return "rack";
  if (s.includes("hbm")) return "hbm25d";
  if (s.includes("gaudi")) return "hbm25d";
  return "hbm25d";
}

/** Tier names that are on the compute die even when the table carries no placement (SRAM, caches, LDS, registers). */
const ON_DIE_TIER_NAME = /sram|local|regist|^reg|vgpr|sgpr|smem|^lds$|^l[0-3]($|_)|scratchpad|shared/;

function tierLocation(row: MemoryRow): string | null {
  return typeof row.location === "string" && row.location ? row.location.toLowerCase() : null;
}

/**
 * The memory tiers the 3D callouts describe: the largest tier off the compute die (the HBM / DRAM stacks) and the
 * largest on-die SRAM tier. Uses each tier's stated placement (`location`) and falls back to the tier name only
 * when no placement is reported, so on-die tiers such as AMD's LDS are never labeled on the HBM stacks.
 */
export function pickCalloutTiers(rows: MemoryRow[] | null | undefined): { offDie?: MemoryRow; onDie?: MemoryRow } {
  const usable = (rows ?? []).filter(
    (r) => r && typeof r.tier === "string" && r.tier.toLowerCase() !== "unavailable" && r.class !== "registers",
  );
  const isOnDie = (r: MemoryRow) => {
    const loc = tierLocation(r);
    return loc != null ? loc === "on_die" : ON_DIE_TIER_NAME.test(r.tier.toLowerCase());
  };
  const byCapacity = (a: MemoryRow, b: MemoryRow) => (b.capacity_gb ?? 0) - (a.capacity_gb ?? 0);
  const offDie = usable.filter((r) => !isOnDie(r)).sort(byCapacity)[0];
  const onDie = usable.find((r) => r.tier.toLowerCase().includes("sram")) ?? usable.filter(isOnDie).sort(byCapacity)[0];
  return { offDie, onDie };
}
