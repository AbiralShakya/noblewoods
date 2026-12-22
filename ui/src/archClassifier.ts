import { parse } from "yaml";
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

/** How the chips are wired together. `nvswitch` is any switched fabric. */
export type FabricTopo = "torus2d" | "torus3d" | "mesh2d" | "ring" | "nvswitch" | "full_mesh";

export interface FloorplanBlock {
  id: string;
  base_id: string;
  role: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  height_mm: number;
}

export interface FloorplanDie {
  name: string;
  width_mm: number;
  height_mm: number;
  blocks: FloorplanBlock[];
}

export interface FloorplanGeometry {
  dies: FloorplanDie[];
}

/** Solved temperatures, by floorplan block and by the kind of part. A part nobody solved has no entry. */
export interface SolvedTemps {
  byBlock: Record<string, number>;
  byRole: Partial<Record<"mxu" | "sram" | "vpu" | "logic" | "memory", number>>;
}

export interface PackageGeometry {
  /** Compute dies in one package. */
  computeDies: number;
  /** Base or I/O dies the compute dies are stacked on. */
  ioDies?: number;
  /** Memory stacks beside the compute dies; absent where the vendor does not publish it. */
  hbmStacks?: number;
  topology: string;
}

/**
 * What the hardware presets state about each package. The evaluate response does not carry these facts, so they are
 * repeated here; renderFidelity.test.ts checks every row against the preset files.
 */
export const PRESET_GEOMETRY: Record<string, PackageGeometry> = {
  amd_mi300x: { computeDies: 8, ioDies: 4, hbmStacks: 8, topology: "fully_connected" },
  nvidia_b200: { computeDies: 2, hbmStacks: 8, topology: "switch" },
  nvidia_h100_sxm: { computeDies: 1, hbmStacks: 5, topology: "switch" },
  nvidia_a100_sxm4_80gb: { computeDies: 1, hbmStacks: 5, topology: "switch" },
  intel_gaudi3: { computeDies: 2, hbmStacks: 8, topology: "fully_connected" },
  aws_trainium2: { computeDies: 1, hbmStacks: 4, topology: "torus2d" },
  google_tpu_v4: { computeDies: 1, hbmStacks: 4, topology: "torus3d" },
  google_tpu_v5e: { computeDies: 1, topology: "torus2d" },
  google_tpu_v5p: { computeDies: 1, hbmStacks: 6, topology: "torus3d" },
  google_tpu_v6e: { computeDies: 1, hbmStacks: 2, topology: "torus2d" },
  groq_tsp: { computeDies: 1, topology: "fully_connected" },
  cerebras_wse3: { computeDies: 1, topology: "switch" },
  tenstorrent_blackhole_p150: { computeDies: 1, topology: "mesh2d" },
  tenstorrent_wormhole_n150: { computeDies: 1, topology: "mesh2d" },
  fabric_hbm: { computeDies: 1, hbmStacks: 2, topology: "ring" },
  fabric_hbm_hybrid_cache: { computeDies: 1, hbmStacks: 2, topology: "ring" },
  fabric_hbm_in_package: { computeDies: 1, hbmStacks: 2, topology: "ring" },
  fabric_speculative: { computeDies: 1, hbmStacks: 2, topology: "ring" },
  fabric_direct_dram: { computeDies: 1, topology: "ring" },
  fabric_edge: { computeDies: 1, topology: "ring" },
  fabric_sram_mesh: { computeDies: 1, topology: "torus2d" },
  fabric_wafer_sram: { computeDies: 1, topology: "ring" },
};

/**
 * SRAM that a design runs its models from although it has memory off the die. The comparison is sent the off-die level
 * only. renderFidelity.test.ts checks every row against the preset files.
 */
export const ON_DIE_MAIN_MEMORY: Record<string, { capacity_gb: number; bandwidth_gb_s: number }> = {
  cerebras_wse3: { capacity_gb: 44.2368, bandwidth_gb_s: 21e6 },
};

/** Most memory stacks drawn around one package. */
export const MAX_STACKS = 16;
/** Most compute dies drawn in one package. */
const MAX_COMPUTE_DIES = 16;

export interface ArchDetection {
  /** The package. Whether the tray is drawn instead is the reader's choice, never part of the detection. */
  arch: ArchClass;
  /** The hardware preset the design builds on, or "". */
  hwId: string;
  topo: FabricTopo;
  stackCount: number;
  computeDies: number;
  ioDies: number;
  chips: number;
  floorplan: FloorplanGeometry | null;
  temps: SolvedTemps;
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

/** A memory technology as engineers write it: "hbm3_12high" is HBM3 12-high, "lpddr5_6400_x16" is LPDDR5-6400. */
export function memoryName(tech: string): string {
  return tech.toLowerCase()
    .replace(/_(declared|jedec|subchannel|x\d+|\d+gi?b)(?![a-z0-9])/g, "")
    .replace(/(ddr\d\w?)_(\d{4,})/, "$1-$2")
    .replace(/_(\d+)high/, " $1-high")
    .replace(/_/g, " ")
    .replace(/[a-z]*(?:hbm|ddr|ram)(?![a-z])/g, (name) => name.toUpperCase())
    .replace(/(DDR\d)x/, "$1X");
}

function formatHbmLabel(hbmTech: string, hasSram3d: boolean): string {
  const upper = hbmTech.replace(/_/g, " ").toUpperCase().replace(/\d+HIGH|DECLARED/, "").trim();
  const tech = upper || "HBM";
  const label = `2.5D INTERPOSER · ${tech} STACKS`;
  return hasSram3d ? `${label} + 3D SRAM CACHE` : label;
}

type Rec = Record<string, unknown>;
const asRec = (v: unknown): Rec => (v && typeof v === "object" && !Array.isArray(v) ? (v as Rec) : {});

export function toFabricTopo(raw: unknown): FabricTopo | null {
  const t = String(raw ?? "").toLowerCase();
  if (!t) return null;
  if (t.includes("ring")) return "ring";
  if (t.includes("fully") || t.includes("full_mesh") || t.includes("all")) return "full_mesh";
  if (t.includes("switch") || t.includes("fat") || t.includes("clos")) return "nvswitch";
  if (t.includes("mesh")) return "mesh2d";
  if (t.includes("3d")) return "torus3d";
  return t.includes("torus") ? "torus2d" : null;
}

/** The preset a resolved configuration names, and what it says itself about the package and the links. */
function statedHardware(yaml: string): { hwId: string; topology: unknown; stacks: unknown } {
  let hw: unknown;
  try {
    hw = asRec(parse(yaml)).hardware;
  } catch {
    hw = undefined;
  }
  if (typeof hw === "string") return { hwId: hw, topology: undefined, stacks: undefined };
  const h = asRec(hw);
  const sys = asRec(h.system);
  return {
    hwId: typeof h.extends === "string" ? h.extends : "",
    topology: asRec(sys.interconnect).topology ?? asRec(sys.between).topology ?? asRec(h.network).topology,
    stacks: asRec(asRec(h.meta).installed_hbm).stack_count,
  };
}

const positive = (v: unknown): number | undefined => {
  const n = Number(v ?? 0);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : undefined;
};

const isStackedOnDie = (attachment: unknown) => /hybrid|stacked|bond|direct/.test(String(attachment ?? "").toLowerCase());

/** The floorplanned die the stage draws: the logic die, where the design has more than one. */
export function drawnDie(floorplan: FloorplanGeometry | null, dies: Rec[] = []): FloorplanDie | null {
  const logic = dies.find((d) => String(d.role ?? "logic") === "logic")?.name;
  return floorplan?.dies?.find((d) => d.name === logic) ?? floorplan?.dies?.[0] ?? null;
}

const NAMED_ROLE: Array<[RegExp, keyof SolvedTemps["byRole"]]> = [
  [/sram|cache|local|scratch|^l[0-3]\b|\blds\b|smem|vmem/, "sram"],
  [/hbm|dram|ddr|memory/, "memory"],
  [/vpu|vector|sfu|simd/, "vpu"],
  [/mxu|array|matrix|tensor|compute/, "mxu"],
  [/logic|die|host/, "logic"],
];

/**
 * Attach solved temperatures to the parts the stage draws. Temperatures arrive under the names of the floorplan's
 * blocks, or under the solver's own numbering (`block0`, `block1`, …), which walks the logic die first: the plan's
 * blocks in plan order or, without a plan, a strip per compute unit. Later numbers are filler silicon and memory dies
 * that the response does not identify, so they color nothing. Memory bonded onto a floorplanned die splits its blocks
 * and shifts the numbering, so numbers are not matched there.
 */
export function solveTemps(raw: Rec, die: FloorplanDie | null): SolvedTemps {
  const thermal = asRec(raw.thermal);
  const out: SolvedTemps = { byBlock: {}, byRole: {} };
  // A held junction is an input, not a solution.
  if (typeof thermal.fixed_junction_c === "number") return out;
  const reported = Object.entries(asRec(thermal.block_temperature_c))
    .filter((e): e is [string, number] => typeof e[1] === "number" && Number.isFinite(e[1]));
  const temps = Object.fromEntries(reported);
  const hotter = (role: keyof SolvedTemps["byRole"], t: number) => {
    out.byRole[role] = Math.max(out.byRole[role] ?? -Infinity, t);
  };

  if (die) {
    const named = die.blocks.some((b) => b.id in temps || b.base_id in temps);
    const shifted = Object.values(asRec(raw.memory)).some((m) => isStackedOnDie(asRec(m).attachment));
    die.blocks.forEach((b, i) => {
      const t = named ? temps[b.id] ?? temps[b.base_id] : shifted ? undefined : temps[`block${i}`];
      if (t == null) return;
      out.byBlock[b.id] = t;
      if (b.role === "mxu" || b.role === "sram" || b.role === "vpu" || b.role === "logic") hotter(b.role, t);
    });
  } else if (temps.block0 != null) {
    hotter("mxu", temps.block0);
  }

  const planned = new Set(die?.blocks.flatMap((b) => [b.id, b.base_id]) ?? []);
  const stacks = Array.isArray(thermal.layer_temperatures_c) ? thermal.layer_temperatures_c.map(asRec) : [];
  const dies = stacks.filter((l) => l.kind === "die" && typeof l.peak_c === "number").map((l): [string, number] => [String(l.name), l.peak_c as number]);
  for (const [name, t] of [...reported, ...dies]) {
    if (planned.has(name) || /^block\d+$/.test(name)) continue;
    const role = NAMED_ROLE.find(([re]) => re.test(name.toLowerCase()))?.[1];
    if (role) hotter(role, t);
  }
  return out;
}

const dieCount = (dies: Rec[], io: boolean) => dies.reduce((n, d) => n + ((String(d.role ?? "logic") === "logic") !== io ? Number(d.count ?? 1) || 0 : 0), 0);

/** Compute dies in one package, as the evaluator lists them or the preset states them. Die area is their total. */
export function computeDieCount(result: EvaluateResponse | null): number {
  const dies = (asRec(result?.raw_summary).dies as Rec[] | undefined) ?? [];
  return Math.max(1, dieCount(dies, false) || PRESET_GEOMETRY[statedHardware(result?.resolved_yaml ?? "").hwId]?.computeDies || 1);
}

export function detectArch(result: EvaluateResponse | null): ArchDetection {
  const raw = asRec(result?.raw_summary);
  const dies = (raw.dies as Rec[] | undefined) ?? [];
  const memory = (raw.memory as Record<string, Rec> | undefined) ?? {};
  const thermal = asRec(raw.thermal);
  const chips = Number(raw.chips ?? 1) || 1;
  const plan = (raw.floorplan_geometry as FloorplanGeometry | null | undefined) ?? null;
  const die = drawnDie(plan, dies);
  const floorplan = die && die.blocks.length > 0 ? { dies: [die] } : null;

  const memRows = Object.values(memory);
  const yamlText = (result?.resolved_yaml ?? "").toLowerCase();
  const stated = statedHardware(result?.resolved_yaml ?? "");
  const preset = PRESET_GEOMETRY[stated.hwId];
  const topo = toFabricTopo(raw.network_topology) ?? toFabricTopo(stated.topology) ?? toFabricTopo(preset?.topology) ?? "torus2d";

  const instances = memRows
    .filter((m) => String(m.technology ?? "").toLowerCase() !== "sram" && !String(m.attachment ?? m.delivery ?? "").toLowerCase().includes("on_die"))
    .map((m) => positive(m.instances))
    .filter((n) => n != null)
    .pop();
  const stackCount = Math.min(MAX_STACKS, instances ?? positive(stated.stacks) ?? preset?.hbmStacks ?? 2);

  const computeDies = Math.min(MAX_COMPUTE_DIES, computeDieCount(result));
  const ioDies = Math.min(MAX_COMPUTE_DIES, dies.length ? dieCount(dies, true) : preset?.ioDies ?? 0);

  const mem = analyzeMemory(memRows);
  const base = {
    hwId: stated.hwId, topo, stackCount, computeDies, ioDies, chips, floorplan: null as FloorplanGeometry | null,
    temps: solveTemps(raw, floorplan ? die : null),
    ambientTemp: Number(thermal.ambient_c ?? 25), limitTemp: Number(thermal.limit_c ?? 85),
  };

  if (floorplan) {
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

  if (computeDies >= 2 || yamlText.includes("chiplet") || yamlText.includes("ucie") || yamlText.includes("emib")) {
    const chipletLabel = mem.hasHbm
      ? `${computeDies >= 2 ? `${computeDies} COMPUTE DIES` : "MULTI-CHIPLET"} · ${stackCount}× ${formatHbmLabel(mem.hbmTech, mem.hasSram3d).replace("2.5D INTERPOSER · ", "")}`
      : "MULTI-CHIPLET · UCIE BRIDGES";
    // A design described as chiplets without a die count is drawn as the smallest one.
    return { ...base, computeDies: Math.max(2, computeDies), stackCount: mem.hasHbm ? stackCount : 0, arch: "chiplets", archLabel: chipletLabel };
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
  if (s.includes("sram_mesh") || s.includes("sram mesh") || s.includes("groq")) return "sram_die";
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

/** Whether a memory level is on the compute die, by its stated placement or else by its name. */
export function isOnDieTier(row: MemoryRow): boolean {
  const loc = tierLocation(row);
  return loc != null ? loc === "on_die" : ON_DIE_TIER_NAME.test(row.tier.toLowerCase());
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
  const byCapacity = (a: MemoryRow, b: MemoryRow) => (b.capacity_gb ?? 0) - (a.capacity_gb ?? 0);
  const offDie = usable.filter((r) => !isOnDieTier(r)).sort(byCapacity)[0];
  const onDie = usable.find((r) => r.tier.toLowerCase().includes("sram")) ?? usable.filter(isOnDieTier).sort(byCapacity)[0];
  return { offDie, onDie };
}
