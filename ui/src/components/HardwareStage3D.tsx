import { useEffect, useMemo, useRef, useState } from "react";
import type { BindingSegment, EvaluateResponse, MemoryRow } from "../types";

export type StageLens = "bottleneck" | "energy" | "thermal" | "floorplan" | "memory";
type LayerFilter = "all" | "sub" | "logic" | "mem";
type ArchClass = "hbm25d" | "chiplets" | "dram3d" | "pcie_ddr5" | "lpddr_board" | "wafer" | "rack" | "custom_floorplan";
type FabricTopo = "torus2d" | "ring" | "nvswitch";

interface FloorplanBlock {
  id: string;
  base_id: string;
  role: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  height_mm: number;
}

interface FloorplanGeometry {
  dies: Array<{
    name: string;
    width_mm: number;
    height_mm: number;
    blocks: FloorplanBlock[];
  }>;
}

interface Prim {
  kind: "box" | "disc";
  role: string;
  tier: number;
  x: number;
  y: number;
  z: number;
  w?: number;
  d?: number;
  h: number;
  r?: number;
  sides?: number;
  notch?: boolean;
  heat: number;
  pattern?: string;
  revealOnExplode?: boolean;
  label?: string;
  tempC?: number;
}

interface Wire {
  role: string;
  tier: number;
  tierEnd?: number;
  pts: Array<[number, number, number]>;
  revealOnExplode?: boolean;
  pulse?: boolean;
  dashed?: boolean;
}

interface Callout {
  role: string;
  anchor: [number, number, number];
  tier: number;
  dx: number;
  dy: number;
  label: string;
  sub: string;
  hot: boolean;
}

interface HardwareStage3DProps {
  lens: StageLens;
  result: EvaluateResponse | null;
  selectedRole?: string | null;
  onHoverRole?: (role: string | null) => void;
}

const BAYER4 = [
  [0 / 16, 8 / 16, 2 / 16, 10 / 16],
  [12 / 16, 4 / 16, 14 / 16, 6 / 16],
  [3 / 16, 11 / 16, 1 / 16, 9 / 16],
  [15 / 16, 7 / 16, 13 / 16, 5 / 16],
];

const LENS_VIEWS: Record<StageLens, { yaw: number; pitch: number; zoom: number; explode: number }> = {
  bottleneck: { yaw: -0.66, pitch: 0.54, zoom: 1.0, explode: 0.0 },
  energy: { yaw: -0.84, pitch: 0.48, zoom: 0.96, explode: 0.52 },
  thermal: { yaw: -0.52, pitch: 0.68, zoom: 1.0, explode: 0.18 },
  floorplan: { yaw: 0.0, pitch: 1.54, zoom: 1.08, explode: 0.0 },
  memory: { yaw: -0.34, pitch: 0.34, zoom: 1.02, explode: 0.42 },
};

function makeSerpentine(x0: number, y0: number, x1: number, y1: number, z: number, zigs = 3, amp = 0.07): Array<[number, number, number]> {
  const pts: Array<[number, number, number]> = [[x0, y0, z]];
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  for (let i = 1; i <= zigs; i++) {
    const t = i / (zigs + 1);
    const s = (i % 2 === 0 ? 1 : -1) * amp;
    pts.push([x0 + dx * t + nx * s, y0 + dy * t + ny * s, z]);
  }
  pts.push([x1, y1, z]);
  return pts;
}

function makeArc(p0: [number, number, number], p1: [number, number, number], archZ: number, outX = 0, outY = 0, steps = 8): Array<[number, number, number]> {
  const pts: Array<[number, number, number]> = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const bell = Math.sin(Math.PI * t);
    pts.push([
      p0[0] + (p1[0] - p0[0]) * t + outX * bell,
      p0[1] + (p1[1] - p0[1]) * t + outY * bell,
      p0[2] + (p1[2] - p0[2]) * t + archZ * bell,
    ]);
  }
  return pts;
}

function mapSegmentToRole(seg?: BindingSegment): string {
  if (!seg) return "mxu";
  const lbl = `${seg.id} ${seg.label} ${seg.category ?? ""}`.toLowerCase();
  if (lbl.includes("sram") || lbl.includes("cache") || lbl.includes("local")) return "sram";
  if (lbl.includes("hbm") || lbl.includes("dram") || lbl.includes("ddr") || lbl.includes("lpddr") || lbl.includes("memory")) return "memory";
  if (lbl.includes("vector") || lbl.includes("vpu")) return "vpu";
  if (lbl.includes("link") || lbl.includes("interconnect") || lbl.includes("network") || lbl.includes("pcie") || lbl.includes("switch") || lbl.includes("stitch") || lbl.includes("bus") || lbl.includes("tsv")) return "wire";
  return "mxu";
}

function detectArch(result: EvaluateResponse | null): {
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
} {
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
  const memText = memRows.map((m) => `${m.technology ?? ""} ${m.attachment ?? ""} ${m.delivery ?? ""}`).join(" ").toLowerCase();
  const yamlText = (result?.resolved_yaml ?? "").toLowerCase();
  const stackStr = String(thermal.stack ?? "").toLowerCase();

  let stackCount = 2;
  for (const m of memRows) {
    const att = String(m.attachment ?? m.delivery ?? "").toLowerCase();
    const tech = String(m.technology ?? "").toLowerCase();
    if (!att.includes("on_die") && tech !== "sram") {
      const inst = Number(m.instances ?? 0);
      if (inst > 0) stackCount = Math.min(8, inst);
    }
  }

  if (floorplan && floorplan.dies && floorplan.dies.length > 0 && floorplan.dies[0].blocks.length > 0) {
    return { arch: "custom_floorplan", topo, stackCount, chips, floorplan, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "CUSTOM FLOORPLAN" };
  }
  if (yamlText.includes("wafer") || memText.includes("wafer") || yamlText.includes("wse") || Number(result?.headline?.die_area_mm2 ?? 0) > 5000) {
    return { arch: "wafer", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "300MM WAFER · STITCHED SRAM" };
  }
  if (memText.includes("direct") || memText.includes("3d") || memText.includes("hybrid") || stackStr.includes("3d") || yamlText.includes("direct_dram")) {
    return { arch: "dram3d", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "3D HYBRID BOND · STACKED DRAM" };
  }
  if (memText.includes("ddr5") || memText.includes("ddr4") || memText.includes("rdimm") || memText.includes("pcie")) {
    return { arch: "pcie_ddr5", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "PCIE GEN5 ×16 · HOST DDR5 RDIMM" };
  }
  if (memText.includes("lpddr") || yamlText.includes("fabric_edge")) {
    return { arch: "lpddr_board", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "EDGE PCB · LPDDR5X BGA" };
  }
  if (netTopoRaw || chips >= 8) {
    return { arch: "rack", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: `${chips}× NODE TRAY` };
  }
  const logicDieCount = dies.reduce((acc, d) => acc + (String(d.role ?? "logic") === "logic" ? Number(d.count ?? 1) : 0), 0);
  if (logicDieCount >= 2 || yamlText.includes("chiplet") || yamlText.includes("ucie") || yamlText.includes("emib")) {
    return { arch: "chiplets", topo, stackCount: Math.max(4, stackCount), chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "MULTI-CHIPLET · UCIE BRIDGES" };
  }
  return { arch: "hbm25d", topo, stackCount, chips, floorplan: null, blockTemps, peakTemp, ambientTemp, limitTemp, archLabel: "2.5D COWOS · HBM3 STACKS" };
}

function normHeat(tempC: number | undefined, ambientC: number, limitC: number, fallback: number): number {
  if (tempC == null || !Number.isFinite(tempC)) return fallback;
  return Math.max(0.08, Math.min(0.98, (tempC - ambientC) / Math.max(10, limitC - ambientC)));
}

function compileHardware(
  archId: ArchClass,
  topoId: FabricTopo,
  stackCount: number,
  floorplan: FloorplanGeometry | null,
  blockTemps: Record<string, number>,
  ambientTemp: number,
  limitTemp: number,
) {
  const prims: Prim[] = [];
  const wires: Wire[] = [];
  const guides: Array<[number, number, number, number]> = [];

  const addBox = (o: Omit<Prim, "kind">) => prims.push({ kind: "box", ...o });
  const addDisc = (o: Omit<Prim, "kind">) => prims.push({ kind: "disc", ...o });
  const addWire = (o: Wire) => wires.push({ pulse: true, ...o });

  if (archId === "custom_floorplan" && floorplan && floorplan.dies[0]) {
    const die = floorplan.dies[0];
    const scale = 2.4 / Math.max(die.width_mm, die.height_mm, 1);
    const dieW = die.width_mm * scale;
    const dieD = die.height_mm * scale;

    // BGA balls (reveal on explode)
    for (let r = -3; r <= 3; r++) {
      for (let c = -4; c <= 4; c++) {
        if ((r + c) % 2 !== 0) continue;
        addDisc({ role: "substrate", tier: -1, x: c * 0.48, y: r * 0.42, z: -0.56, r: 0.075, h: 0.08, sides: 8, revealOnExplode: true, heat: 0.12 });
      }
    }
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.44, w: Math.max(4.6, dieW + 2.2), d: Math.max(3.1, dieD + 0.9), h: 0.18, pattern: "pcb", heat: 0.16 });
    addBox({ role: "substrate", tier: 1.0, x: 0, y: 0, z: -0.22, w: Math.max(4.2, dieW + 1.8), d: Math.max(2.6, dieD + 0.5), h: 0.14, pattern: "interposer", heat: 0.25 });
    addBox({ role: "logic", tier: 2.2, x: 0, y: 0, z: -0.06, w: dieW, d: dieD, h: 0.16, heat: 0.55 });

    for (const blk of die.blocks) {
      const cx = (blk.x_mm + blk.width_mm / 2 - die.width_mm / 2) * scale;
      const cy = (blk.y_mm + blk.height_mm / 2 - die.height_mm / 2) * scale;
      const bw = Math.max(0.08, blk.width_mm * scale * 0.94);
      const bd = Math.max(0.08, blk.height_mm * scale * 0.94);
      const tempC = blockTemps[blk.id] ?? blockTemps[blk.base_id];
      const pat = blk.role === "mxu" ? "mxu" : blk.role === "sram" ? "sram" : blk.role === "vpu" ? "vpu" : undefined;
      addBox({
        role: blk.role,
        tier: 2.2,
        x: cx,
        y: cy,
        z: 0.10,
        w: bw,
        d: bd,
        h: 0.11,
        pattern: pat,
        label: blk.id,
        tempC,
        heat: normHeat(tempC, ambientTemp, limitTemp, blk.role === "mxu" ? 0.82 : blk.role === "sram" ? 0.52 : 0.60),
      });
    }

    // Flanking HBM stacks + interposer-anchored RDL traces + vertical micro-bump drop lines on explode
    const hbmX = dieW / 2 + 0.56;
    for (const side of [-1, 1]) {
      addBox({ role: "memory", tier: 2.2, pattern: "phy", x: side * hbmX, y: 0, z: -0.06, w: 0.78, d: Math.min(dieD * 0.88, 1.8), h: 0.10, heat: 0.42 });
      for (let k = 0; k < 4; k++) {
        addBox({
          role: "memory", tier: 2.8 + k * 0.6, pattern: "hbm",
          x: side * hbmX, y: 0, z: 0.06 + k * 0.18,
          w: 0.74, d: Math.min(dieD * 0.84, 1.72), h: 0.14, heat: 0.38 + k * 0.05,
        });
      }
      for (const wy of [-0.45, 0.0, 0.45]) {
        const xDie = side * (dieW / 2);
        const xHbm = side * (hbmX - 0.37);
        // Planar RDL trace anchored firmly to interposer (tier 1.0)
        addWire({ role: "wire", tier: 1.0, pts: [[xDie, wy, -0.08], [xHbm, wy, -0.08]] });
        // Vertical micro-bump drop lines on explode connecting interposer pads to die/HBM base (tier 1.0 -> 2.2)
        addWire({ role: "wire", tier: 1.0, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[xDie, wy, -0.08], [xDie, wy, -0.06]] });
        addWire({ role: "wire", tier: 1.0, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[xHbm, wy, -0.08], [xHbm, wy, -0.06]] });
      }
    }
    guides.push([-2.1, -1.3, -0.44, 0.85], [2.1, -1.3, -0.44, 0.85], [2.1, 1.3, -0.44, 0.85], [-2.1, 1.3, -0.44, 0.85]);
  }

  else if (archId === "hbm25d") {
    for (let r = -3; r <= 3; r++) {
      for (let c = -5; c <= 5; c++) {
        if ((r + c) % 2 !== 0) continue;
        addDisc({ role: "substrate", tier: -1, x: c * 0.42, y: r * 0.42, z: -0.56, r: 0.08, h: 0.08, sides: 8, revealOnExplode: true, heat: 0.12 });
      }
    }
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.44, w: 5.0, d: 3.3, h: 0.18, pattern: "pcb", heat: 0.16 });
    for (const sy of [-1.42, 1.42]) {
      for (const sx of [-2.0, -1.3, -0.6, 0.6, 1.3, 2.0]) {
        addBox({ role: "substrate", tier: 0, x: sx, y: sy, z: -0.26, w: 0.16, d: 0.09, h: 0.08, heat: 0.18 });
      }
    }
    addBox({ role: "substrate", tier: 1.0, x: 0, y: 0, z: -0.22, w: 4.5, d: 2.65, h: 0.14, pattern: "interposer", heat: 0.28 });

    // Logic die + sub-blocks all rigidly at tier 2.2
    addBox({ role: "logic", tier: 2.2, x: 0, y: 0, z: -0.06, w: 2.42, d: 2.32, h: 0.16, heat: 0.62 });
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 4; c++) {
        addBox({
          role: "mxu", tier: 2.2, pattern: "mxu",
          x: -0.69 + c * 0.46, y: -0.48 + r * 0.56, z: 0.10,
          w: 0.39, d: 0.46, h: 0.11,
          heat: 0.90 - Math.abs(c - 1.5) * 0.10 - r * 0.06,
        });
      }
    }
    addBox({ role: "sram", tier: 2.2, pattern: "sram", x: 0, y: 0.78, z: 0.10, w: 2.04, d: 0.44, h: 0.10, heat: 0.54 });
    for (const sx of [-1.05, 1.05]) {
      addBox({ role: "vpu", tier: 2.2, pattern: "vpu", x: sx, y: -0.16, z: 0.10, w: 0.17, d: 1.18, h: 0.11, heat: 0.66 });
      addBox({ role: "wire", tier: 2.2, pattern: "phy", x: sx * 1.14, y: -0.05, z: 0.02, w: 0.11, d: 1.52, h: 0.09, heat: 0.45 });
    }

    const perSide = Math.max(1, Math.min(3, Math.ceil(stackCount / 2)));
    for (const side of [-1, 1]) {
      for (let sIdx = 0; sIdx < perSide; sIdx++) {
        const sy = perSide === 1 ? 0 : (-0.65 + (sIdx * 1.3) / (perSide - 1));
        const sd = perSide === 1 ? 1.68 : (1.55 / perSide);
        addBox({ role: "memory", tier: 2.2, pattern: "phy", x: side * 1.74, y: sy, z: -0.06, w: 0.84, d: sd + 0.06, h: 0.10, heat: 0.42 });
        for (let k = 0; k < 4; k++) {
          addBox({
            role: "memory", tier: 2.8 + k * 0.6, pattern: "hbm",
            x: side * 1.74, y: sy, z: 0.06 + k * 0.19,
            w: 0.80, d: sd, h: 0.15, heat: 0.40 + k * 0.05,
          });
        }
        // Planar RDL traces anchored ON the silicon interposer (tier 1.0)
        for (const oy of [-0.18, 0.18]) {
          const wy = sy + oy;
          addWire({ role: "wire", tier: 1.0, pts: [[side * 1.21, wy, -0.08], [side * 1.33, wy, -0.08]] });
          // Vertical micro-bump connections on explode (interposer 1.0 -> logic/HBM base 2.2)
          addWire({ role: "wire", tier: 1.0, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.21, wy, -0.08], [side * 1.21, wy, -0.06]] });
          addWire({ role: "wire", tier: 1.0, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.33, wy, -0.08], [side * 1.33, wy, -0.06]] });
        }
        // Vertical TSV spine inside HBM stack when exploded
        addWire({
          role: "memory", tier: 2.2, tierEnd: 4.6, revealOnExplode: true, pulse: false, dashed: true,
          pts: [[side * 1.74, sy, 0.04], [side * 1.74, sy, 0.72]],
        });
      }
    }
    guides.push([-2.2, -1.3, -0.44, 0.9], [2.2, -1.3, -0.44, 0.9], [2.2, 1.3, -0.44, 0.9], [-2.2, 1.3, -0.44, 0.9]);
  }

  else if (archId === "chiplets") {
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.44, w: 5.2, d: 3.6, h: 0.20, pattern: "pcb", heat: 0.22 });
    // 4× Embedded UCIe / EMIB silicon bridge dies (tier 1.1)
    addBox({ role: "bridge", tier: 1.1, pattern: "phy", x: 0.0, y: -0.62, z: -0.22, w: 0.56, d: 0.34, h: 0.12, heat: 0.68 });
    addBox({ role: "bridge", tier: 1.1, pattern: "phy", x: 0.0, y: 0.62, z: -0.22, w: 0.56, d: 0.34, h: 0.12, heat: 0.68 });
    addBox({ role: "bridge", tier: 1.1, pattern: "phy", x: -0.74, y: 0.0, z: -0.22, w: 0.34, d: 0.52, h: 0.12, heat: 0.68 });
    addBox({ role: "bridge", tier: 1.1, pattern: "phy", x: 0.74, y: 0.0, z: -0.22, w: 0.34, d: 0.52, h: 0.12, heat: 0.68 });

    // 4× Compute chiplets (tier 2.2)
    for (const cx of [-0.74, 0.74]) {
      for (const cy of [-0.62, 0.62]) {
        addBox({ role: "logic", tier: 2.2, x: cx, y: cy, z: -0.06, w: 1.18, d: 0.98, h: 0.15, heat: 0.72 });
        addBox({ role: "mxu", tier: 2.2, pattern: "mxu", x: cx, y: cy - (cy < 0 ? -0.10 : 0.10), z: 0.09, w: 0.96, d: 0.52, h: 0.11, heat: 0.86 });
        addBox({ role: "sram", tier: 2.2, pattern: "sram", x: cx, y: cy + (cy < 0 ? -0.32 : 0.32), z: 0.09, w: 0.96, d: 0.22, h: 0.10, heat: 0.54 });
      }
    }
    // Bridge links anchored ON the bridge plane (tier 1.1) + vertical drop pins on explode
    for (const wy of [-0.70, -0.54, 0.54, 0.70]) {
      addWire({ role: "bridge", tier: 1.1, pts: [[-0.22, wy, -0.10], [0.22, wy, -0.10]] });
      addWire({ role: "bridge", tier: 1.1, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[-0.22, wy, -0.10], [-0.22, wy, -0.06]] });
      addWire({ role: "bridge", tier: 1.1, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[0.22, wy, -0.10], [0.22, wy, -0.06]] });
    }
    for (const wx of [-0.82, -0.66, 0.66, 0.82]) {
      addWire({ role: "bridge", tier: 1.1, pts: [[wx, -0.18, -0.10], [wx, 0.18, -0.10]] });
    }
    // 8× HBM3e stacks
    for (const side of [-1, 1]) {
      for (const hy of [-1.05, -0.35, 0.35, 1.05]) {
        for (let k = 0; k < 3; k++) {
          addBox({
            role: "memory", tier: 2.6 + k * 0.6, pattern: "hbm",
            x: side * 1.92, y: hy, z: -0.04 + k * 0.20,
            w: 0.74, d: 0.56, h: 0.16, heat: 0.48 + k * 0.04,
          });
        }
        // Anchored on substrate routing plane (tier 0)
        addWire({ role: "wire", tier: 0, pts: [[side * 1.34, hy, -0.24], [side * 1.54, hy, -0.24]] });
      }
    }
    guides.push([-2.4, -1.6, -0.44, 0.8], [2.4, -1.6, -0.44, 0.8], [2.4, 1.6, -0.44, 0.8], [-2.4, 1.6, -0.44, 0.8]);
  }

  else if (archId === "dram3d") {
    for (let r = -3; r <= 3; r++) {
      for (let c = -3; c <= 3; c++) {
        if ((r + c) % 2 !== 0) continue;
        addDisc({ role: "substrate", tier: -1, x: c * 0.46, y: r * 0.44, z: -0.56, r: 0.08, h: 0.08, sides: 8, revealOnExplode: true, heat: 0.14 });
      }
    }
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.42, w: 3.7, d: 3.3, h: 0.20, pattern: "pcb", heat: 0.34 });

    // Base logic die + blocks all at tier 1.8
    addBox({ role: "logic", tier: 1.8, x: 0, y: 0, z: -0.10, w: 2.68, d: 2.46, h: 0.18, heat: 0.92 });
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 4; c++) {
        addBox({
          role: "mxu", tier: 1.8, pattern: "mxu",
          x: -0.78 + c * 0.52, y: -0.52 + r * 0.56, z: 0.08,
          w: 0.43, d: 0.45, h: 0.11, heat: 0.94,
        });
      }
    }
    addBox({ role: "sram", tier: 1.8, pattern: "sram", x: 0, y: 0.84, z: 0.08, w: 2.22, d: 0.44, h: 0.10, heat: 0.78 });
    for (const sx of [-1.14, 1.14]) {
      addBox({ role: "vpu", tier: 1.8, pattern: "vpu", x: sx, y: -0.16, z: 0.08, w: 0.16, d: 1.20, h: 0.10, heat: 0.82 });
    }

    // Cu-Cu Hybrid-Bond TSV pillar forest (tier 2.9)
    for (const tx of [-0.95, -0.32, 0.32, 0.95]) {
      for (const ty of [-0.65, 0.0, 0.65]) {
        const edge = Math.abs(tx) > 0.8 || Math.abs(ty) > 0.5;
        addDisc({ role: "wire", tier: 2.8, x: tx, y: ty, z: 0.22, r: 0.055, h: 0.26, sides: 8, revealOnExplode: !edge, heat: 0.72 });
      }
    }
    // Vertical TSV buses stretching cleanly from logic die (1.8) to top DRAM tier (6.25)
    for (const [vx, vy] of [[-0.95, -0.65], [0.95, -0.65], [-0.95, 0.65], [0.95, 0.65]]) {
      addWire({ role: "wire", tier: 1.8, tierEnd: 6.25, pts: [[vx, vy, 0.18], [vx, vy, 1.18]] });
    }
    for (let k = 0; k < 4; k++) {
      addBox({
        role: "memory", tier: 3.85 + k * 0.8, pattern: "dram3d",
        x: 0, y: 0, z: 0.50 + k * 0.22,
        w: 2.52, d: 2.30, h: 0.15, heat: 0.84 - k * 0.10,
      });
    }
    guides.push([-1.5, -1.35, -0.42, 1.38], [1.5, -1.35, -0.42, 1.38], [1.5, 1.35, -0.42, 1.38], [-1.5, 1.35, -0.42, 1.38]);
  }

  else if (archId === "pcie_ddr5") {
    addBox({ role: "substrate", tier: 0, x: -1.15, y: 0, z: -0.36, w: 2.55, d: 3.1, h: 0.16, pattern: "pcb", heat: 0.22 });
    addBox({ role: "substrate", tier: 0, x: 1.30, y: 0, z: -0.26, w: 2.15, d: 2.55, h: 0.14, pattern: "pcb", heat: 0.28 });
    addBox({ role: "wire", tier: 0.8, pattern: "pcie_slot", x: 0.14, y: 0, z: -0.14, w: 0.24, d: 1.72, h: 0.22, heat: 0.62 });
    addBox({ role: "logic", tier: 1.4, pattern: "mxu", x: -0.78, y: 0, z: -0.16, w: 0.92, d: 0.98, h: 0.18, heat: 0.58 });

    for (let i = 0; i < 4; i++) {
      const dx = -2.14 + i * 0.24;
      addBox({ role: "substrate", tier: 0, x: dx, y: 0, z: -0.18, w: 0.12, d: 2.18, h: 0.10, heat: 0.25 });
      addBox({ role: "memory", tier: 1.6, pattern: "dimm", x: dx, y: 0, z: -0.08, w: 0.09, d: 2.08, h: 0.88, heat: 0.52 });
      // Motherboard DDR5 channel traces anchored firmly to motherboard PCB (tier 0)
      addWire({ role: "memory", tier: 0, pts: [[dx, -0.35 + i * 0.24, -0.19], [-1.24, -0.35 + i * 0.24, -0.19]] });
    }
    // PCIe Gen5 x16 traces anchored firmly to PCB plane (tier 0)
    for (const wy of [-0.42, -0.14, 0.14, 0.42]) {
      addWire({ role: "wire", tier: 0, pts: [[-0.30, wy, -0.18], [0.14, wy, -0.12], [0.68, wy, -0.12]] });
    }
    // Accelerator die on PCIe card (tier 1.4)
    addBox({ role: "logic", tier: 1.4, x: 1.28, y: 0, z: -0.08, w: 1.48, d: 1.62, h: 0.16, heat: 0.66 });
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        addBox({ role: "mxu", tier: 1.4, pattern: "mxu", x: 0.98 + c * 0.58, y: -0.44 + r * 0.48, z: 0.08, w: 0.48, d: 0.40, h: 0.12, heat: 0.72 });
      }
    }
    addBox({ role: "sram", tier: 1.4, pattern: "sram", x: 1.28, y: 0.54, z: 0.08, w: 1.18, d: 0.34, h: 0.11, heat: 0.54 });
    guides.push([-2.3, -1.4, -0.36, 0.85], [2.3, -1.4, -0.36, 0.85], [2.3, 1.4, -0.36, 0.85], [-2.3, 1.4, -0.36, 0.85]);
  }

  else if (archId === "lpddr_board") {
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.34, w: 4.5, d: 3.1, h: 0.16, pattern: "pcb", heat: 0.24 });
    addBox({ role: "wire", tier: 0, pattern: "pcie_slot", x: 0.0, y: 1.60, z: -0.32, w: 1.9, d: 0.18, h: 0.12, heat: 0.26 });
    for (const vx of [-1.2, -0.6, 0.0, 0.6, 1.2]) {
      addBox({ role: "substrate", tier: 0.6, x: vx, y: -1.24, z: -0.18, w: 0.28, d: 0.26, h: 0.22, heat: 0.44 });
    }
    addBox({ role: "substrate", tier: 1.1, x: 0, y: 0, z: -0.16, w: 1.68, d: 1.56, h: 0.12, heat: 0.45 });
    addBox({ role: "logic", tier: 2.0, x: 0, y: 0, z: -0.02, w: 1.38, d: 1.28, h: 0.14, heat: 0.66 });
    addBox({ role: "mxu", tier: 2.0, pattern: "mxu", x: 0, y: -0.18, z: 0.12, w: 1.12, d: 0.68, h: 0.11, heat: 0.72 });
    addBox({ role: "sram", tier: 2.0, pattern: "sram", x: 0, y: 0.42, z: 0.12, w: 1.12, d: 0.30, h: 0.10, heat: 0.54 });

    for (const [lx, ly] of [[-1.58, -0.52], [-1.58, 0.52], [1.58, -0.52], [1.58, 0.52]]) {
      addBox({ role: "memory", tier: 1.2, pattern: "dram3d", x: lx, y: ly, z: -0.16, w: 0.68, d: 0.78, h: 0.16, heat: 0.56 });
      const side = lx < 0 ? -1 : 1;
      for (const oy of [-0.14, 0.14]) {
        // Serpentine traces anchored firmly ON the PCB (tier 0)
        addWire({ role: "wire", tier: 0, pts: makeSerpentine(side * 0.86, ly + oy, side * 1.22, ly + oy, -0.17, 3, 0.07) });
      }
    }
    guides.push([-2.1, -1.4, -0.34, 0.6], [2.1, -1.4, -0.34, 0.6], [2.1, 1.4, -0.34, 0.6], [-2.1, 1.4, -0.34, 0.6]);
  }

  else if (archId === "wafer") {
    // Under-wafer cooling manifold rails (not a duplicate slab)
    for (const my of [-1.2, -0.4, 0.4, 1.2]) {
      addBox({ role: "substrate", tier: -1.1, x: 0, y: my, z: -0.54, w: 3.4, d: 0.18, h: 0.14, revealOnExplode: true, heat: 0.22 });
    }
    addDisc({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.34, r: 2.32, h: 0.18, sides: 32, notch: true, pattern: "wafer", heat: 0.38 });

    // 4×4 Stitched reticles all at tier 1.6, with scribe stitch wires at exact tier 1.6!
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const rx = -1.08 + c * 0.72;
        const ry = -1.08 + r * 0.72;
        const dist = Math.hypot(r - 1.5, c - 1.5);
        const h = Math.max(0.38, 0.94 - dist * 0.20);
        addBox({ role: "logic", tier: 1.6, x: rx, y: ry, z: -0.14, w: 0.62, d: 0.62, h: 0.11, heat: h * 0.85 });
        addBox({ role: "mxu", tier: 1.6, pattern: "mxu", x: rx - 0.13, y: ry, z: -0.02, w: 0.26, d: 0.52, h: 0.09, heat: h });
        addBox({ role: "sram", tier: 1.6, pattern: "sram", x: rx + 0.14, y: ry, z: -0.02, w: 0.26, d: 0.52, h: 0.09, heat: h * 0.78 });
      }
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 3; c++) {
        const x0 = -1.08 + c * 0.72 + 0.31;
        const x1 = -1.08 + (c + 1) * 0.72 - 0.31;
        const y = -1.08 + r * 0.72;
        addWire({ role: "wire", tier: 1.6, pts: [[x0, y, 0.02], [x1, y, 0.02]] });
      }
    }
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 4; c++) {
        const x = -1.08 + c * 0.72;
        const y0 = -1.08 + r * 0.72 + 0.31;
        const y1 = -1.08 + (r + 1) * 0.72 - 0.31;
        addWire({ role: "wire", tier: 1.6, pts: [[x, y0, 0.02], [x, y1, 0.02]] });
      }
    }
    guides.push([-1.5, -1.5, -0.54, 0.4], [1.5, -1.5, -0.54, 0.4], [1.5, 1.5, -0.54, 0.4], [-1.5, 1.5, -0.54, 0.4]);
  }

  else if (archId === "rack") {
    // Slim liquid-cooling manifold rails (NO duplicate substrate slab!)
    for (const my of [-0.92, 0.92]) {
      addBox({ role: "substrate", tier: -1.0, x: 0, y: my, z: -0.54, w: 4.6, d: 0.22, h: 0.14, revealOnExplode: true, heat: 0.24 });
    }
    // Single Server Tray / Backplane PCB (tier 0) + Front-panel OSFP optical cages (tier 0)
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.38, w: 5.2, d: 3.5, h: 0.18, pattern: "pcb", heat: 0.32 });
    for (const ox of [-1.8, -1.2, -0.6, 0.6, 1.2, 1.8]) {
      addBox({ role: "wire", tier: 0, pattern: "phy", x: ox, y: 1.66, z: -0.20, w: 0.32, d: 0.22, h: 0.18, heat: 0.42 });
    }

    // 8× SXM Nodes all rigidly at tier 1.6 (with HBM stacks fanning slightly above at tier 2.3)
    const xs = [-1.68, -0.56, 0.56, 1.68];
    const ys = [-0.92, 0.92];
    const nodes: Array<{ r: number; c: number; x: number; y: number }> = [];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 4; c++) {
        const gx = xs[c];
        const gy = ys[r];
        nodes.push({ r, c, x: gx, y: gy });
        addBox({ role: "logic", tier: 1.6, x: gx, y: gy, z: -0.18, w: 0.86, d: 0.78, h: 0.12, heat: 0.64 });
        addBox({ role: "mxu", tier: 1.6, pattern: "mxu", x: gx, y: gy - 0.10, z: -0.04, w: 0.68, d: 0.38, h: 0.12, heat: 0.84 - Math.abs(c - 1.5) * 0.05 });
        addBox({ role: "sram", tier: 1.6, pattern: "sram", x: gx, y: gy + 0.22, z: -0.04, w: 0.68, d: 0.18, h: 0.10, heat: 0.60 });
        for (const side of [-1, 1]) {
          addBox({ role: "memory", tier: 2.3, pattern: "hbm", x: gx + side * 0.38, y: gy - 0.04, z: -0.04, w: 0.12, d: 0.58, h: 0.20, heat: 0.56 });
        }
      }
    }

    // Fabric topology links anchored cleanly to tier 1.6 (nodes) or tier 0 (backplane traces)!
    if (topoId === "nvswitch") {
      for (const sx of [-0.62, 0.62]) {
        addBox({ role: "wire", tier: 1.6, pattern: "switch", x: sx, y: 0, z: -0.14, w: 0.76, d: 0.64, h: 0.18, heat: 0.72 });
      }
      addWire({ role: "wire", tier: 1.6, pts: [[-0.24, 0, -0.04], [0.24, 0, -0.04]] });
      for (const n of nodes) {
        const swX = n.x < 0 ? -0.62 : 0.62;
        const midY = n.y * 0.42;
        addWire({ role: "wire", tier: 0, pts: [[n.x, n.y * 0.58, -0.19], [n.x, midY, -0.19], [swX, midY, -0.19], [swX, n.y > 0 ? 0.32 : -0.32, -0.19]] });
        addWire({ role: "wire", tier: 0, tierEnd: 1.6, revealOnExplode: true, pulse: false, dashed: true, pts: [[n.x, n.y * 0.58, -0.19], [n.x, n.y * 0.58, -0.18]] });
      }
    } else if (topoId === "torus2d") {
      // Anchored directly to node tier (1.6) so torus links move WITH the nodes on Explode!
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 3; c++) {
          addWire({ role: "wire", tier: 1.6, pts: [[xs[c] + 0.43, ys[r], -0.04], [xs[c + 1] - 0.43, ys[r], -0.04]] });
        }
        const outY = r === 0 ? -0.58 : 0.58;
        addWire({ role: "wire", tier: 1.6, pts: makeArc([xs[0], ys[r], 0.04], [xs[3], ys[r], 0.04], 0.56, 0, outY, 10) });
      }
      for (let c = 0; c < 4; c++) {
        addWire({ role: "wire", tier: 1.6, pts: [[xs[c], ys[0] + 0.40, -0.04], [xs[c], ys[1] - 0.40, -0.04]] });
        addWire({ role: "wire", tier: 1.6, pts: makeArc([xs[c], ys[0], 0.02], [xs[c], ys[1], 0.02], 0.34, 0, 0, 8) });
      }
    } else if (topoId === "ring") {
      const ringOrder: Array<[number, number]> = [
        [xs[0], ys[0]], [xs[1], ys[0]], [xs[2], ys[0]], [xs[3], ys[0]],
        [xs[3], ys[1]], [xs[2], ys[1]], [xs[1], ys[1]], [xs[0], ys[1]],
      ];
      for (let i = 0; i < ringOrder.length; i++) {
        const a = ringOrder[i];
        const b = ringOrder[(i + 1) % ringOrder.length];
        addWire({ role: "wire", tier: 1.6, pts: [[a[0], a[1], 0.02], [b[0], b[1], 0.02]] });
      }
    }
    guides.push([-2.4, -1.5, -0.54, 0.4], [2.4, -1.5, -0.54, 0.4], [2.4, 1.5, -0.54, 0.4], [-2.4, 1.5, -0.54, 0.4]);
  }

  return { prims, wires, guides };
}

function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb) || gb <= 0) return "";
  if (gb >= 1) return `${gb >= 10 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
  const mb = gb * 1024;
  if (mb >= 1) return `${mb >= 10 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
  return `${Math.round(mb * 1024)} KB`;
}

function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps) || gbps <= 0) return "";
  return gbps >= 1000 ? `${(gbps / 1000).toFixed(1)} TB/s` : `${Math.round(gbps)} GB/s`;
}

function shortCalloutLabel(raw: string): string {
  const clean = raw.replace(/\s*\([^)]*\)\s*/g, " ").replace(/\s+/g, " ").trim();
  return (clean || raw).toUpperCase();
}

function buildCallouts(arch: ArchClass, topo: FabricTopo, result: EvaluateResponse | null, hotRole: string): Callout[] {
  const topSeg = result?.binding_chain?.[0];
  const topLabel = topSeg ? shortCalloutLabel(topSeg.label) : "MATRIX ARRAYS";
  const topSub = topSeg ? `${topSeg.share_pct.toFixed(1)}% of step` : "Primary limit";
  const peakC = result?.headline?.peak_temp_c;
  const memRows: MemoryRow[] = result?.memory_table ?? [];
  const offDie = memRows.find((r) => {
    const t = r.tier.toLowerCase();
    return !t.includes("sram") && !t.includes("local") && !t.includes("register") && !t.includes("reg") && !t.includes("l1") && !t.includes("l2") && !t.includes("smem");
  });
  const sramRow = memRows.find((r) => r.tier.toLowerCase() === "sram" || r.tier.toLowerCase().includes("sram"));

  const capStr = fmtCap(offDie?.capacity_gb);
  const bwStr = fmtBw(offDie?.bandwidth_gb_s);
  const memSub = [capStr, bwStr].filter(Boolean).join(" · ") || "Off-die memory";
  const sramCap = fmtCap(sramRow?.capacity_gb);
  const sramBw = fmtBw(sramRow?.bandwidth_gb_s);
  const sramSub = [sramCap, sramBw].filter(Boolean).join(" · ") || "On-die SRAM";

  if (arch === "wafer") {
    return [
      { role: "wire", anchor: [0, -0.44, 0.14], tier: 1.6, dx: 92, dy: -58, label: "SCRIBE STITCH", sub: hotRole === "wire" ? topSub : "2D reticle mesh", hot: hotRole === "wire" },
      { role: "sram", anchor: [-1.08, 0.36, 0.14], tier: 1.6, dx: -96, dy: 42, label: "WAFER SRAM", sub: sramSub, hot: hotRole === "sram" },
      { role: "mxu", anchor: [0.36, 0.36, 0.14], tier: 1.6, dx: 90, dy: 40, label: topLabel, sub: peakC ? `${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
    ];
  }
  if (arch === "rack") {
    const fLbl = topo === "torus2d" ? "2D TORUS FABRIC" : topo === "ring" ? "RING FABRIC" : "NVSWITCH FABRIC";
    return [
      { role: "wire", anchor: [0, 0, 0.24], tier: 1.6, dx: 88, dy: -62, label: fLbl, sub: hotRole === "wire" ? topSub : "Scale-up links", hot: hotRole === "wire" },
      { role: "mxu", anchor: [-1.68, -0.92, 0.24], tier: 1.6, dx: -96, dy: -42, label: topLabel, sub: peakC ? `${topSub} · ${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
      { role: "memory", anchor: [1.68, 0.92, 0.30], tier: 2.3, dx: 88, dy: 42, label: "HBM POOLS", sub: memSub, hot: hotRole === "memory" },
      { role: "sram", anchor: [-0.56, 0.92, 0.24], tier: 1.6, dx: -90, dy: 44, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
    ];
  }
  if (arch === "dram3d") {
    return [
      { role: "mxu", anchor: [-0.62, 0, 0.24], tier: 1.8, dx: -98, dy: 14, label: topLabel, sub: peakC ? `${topSub} · ${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
      { role: "memory", anchor: [0, 0, 1.32], tier: 6.25, dx: 92, dy: -52, label: "3D STACKED DRAM", sub: memSub, hot: hotRole === "memory" },
      { role: "wire", anchor: [0.95, 0.65, 0.56], tier: 3.0, dx: 92, dy: 34, label: "CU-CU TSV ARRAY", sub: "Vertical bus", hot: hotRole === "wire" },
      { role: "sram", anchor: [0, 0.84, 0.24], tier: 1.8, dx: -90, dy: 50, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
    ];
  }
  if (arch === "pcie_ddr5") {
    return [
      { role: "wire", anchor: [0.14, 0, 0.10], tier: 0.8, dx: 84, dy: -60, label: "PCIE GEN5 ×16", sub: hotRole === "wire" ? topSub : "Host link", hot: hotRole === "wire" },
      { role: "memory", anchor: [-1.78, -0.10, 0.76], tier: 1.6, dx: -96, dy: -44, label: "HOST DDR5 RDIMM", sub: memSub, hot: hotRole === "memory" },
      { role: "mxu", anchor: [1.28, -0.14, 0.26], tier: 1.4, dx: 88, dy: -16, label: topLabel, sub: peakC ? `${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
      { role: "sram", anchor: [1.28, 0.54, 0.26], tier: 1.4, dx: 88, dy: 42, label: "ACCEL SRAM", sub: sramSub, hot: hotRole === "sram" },
    ];
  }
  return [
    { role: "mxu", anchor: [0, -0.12, 0.26], tier: 2.2, dx: 18, dy: -62, label: topLabel, sub: peakC ? `${topSub} · ${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
    { role: "memory", anchor: [-1.74, 0, 0.86], tier: 4.6, dx: -100, dy: -40, label: offDie?.tier?.toUpperCase() || "HBM3 STACKS", sub: memSub, hot: hotRole === "memory" },
    { role: "sram", anchor: [0, 0.78, 0.26], tier: 2.2, dx: 86, dy: 42, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
    { role: "vpu", anchor: [1.05, -0.12, 0.26], tier: 2.2, dx: 88, dy: -16, label: "VECTOR UNIT", sub: "Vector / SFU", hot: hotRole === "vpu" },
    { role: "wire", anchor: [-1.26, 0, -0.06], tier: 1.0, dx: -92, dy: 52, label: "INTERPOSER RDL", sub: "Package bus", hot: hotRole === "wire" },
  ];
}

export function HardwareStage3D({ lens, result, selectedRole, onHoverRole }: HardwareStage3DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const paneRef = useRef<HTMLDivElement | null>(null);

  const detected = useMemo(() => detectArch(result), [result]);
  const [topoOverride, setTopoOverride] = useState<FabricTopo | null>(null);
  const [scope, setScope] = useState<"package" | "rack">("package");
  const activeTopo = topoOverride ?? detected.topo;
  const activeArch: ArchClass = (detected.chips > 1 && scope === "rack") ? "rack" : detected.arch;

  const [layer, setLayer] = useState<LayerFilter>("all");
  const [exploded, setExploded] = useState(false);
  const [showAllLabels, setShowAllLabels] = useState(false);
  const [localHover, setLocalHover] = useState<string | null>(null);

  const hoverRole = selectedRole || localHover;
  const hotRole = useMemo(() => mapSegmentToRole(result?.binding_chain?.[0]), [result]);

  const compiled = useMemo(
    () => compileHardware(activeArch, activeTopo, detected.stackCount, detected.floorplan, detected.blockTemps, detected.ambientTemp, detected.limitTemp),
    [activeArch, activeTopo, detected.stackCount, detected.floorplan, detected.blockTemps, detected.ambientTemp, detected.limitTemp],
  );

  const callouts = useMemo(() => buildCallouts(activeArch, activeTopo, result, hotRole), [activeArch, activeTopo, result, hotRole]);

  // Persistent mutable camera & interaction state
  const stateRef = useRef({
    cam: { ...LENS_VIEWS[lens] },
    target: { ...LENS_VIEWS[lens] },
    dragging: false,
    lastX: 0,
    lastY: 0,
    t: 0,
    hitPolys: [] as Array<{ role: string; pts: Array<{ sx: number; sy: number }> }>,
  });

  // Glide camera smoothly whenever lens or exploded toggles
  useEffect(() => {
    const v = LENS_VIEWS[lens];
    stateRef.current.target = { yaw: v.yaw, pitch: v.pitch, zoom: v.zoom, explode: exploded ? 1.0 : v.explode };
  }, [lens, exploded]);

  // Render loop
  useEffect(() => {
    const canvas = canvasRef.current;
    const svg = svgRef.current;
    if (!canvas || !svg) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const PX_SCALE = 2;
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      canvas.width = Math.max(260, Math.floor(r.width / PX_SCALE));
      canvas.height = Math.max(180, Math.floor(r.height / PX_SCALE));
    };
    resize();
    window.addEventListener("resize", resize);

    const project = (x: number, y: number, z: number, W: number, H: number) => {
      const { yaw, pitch, zoom } = stateRef.current.cam;
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const rx = x * cy - y * sy;
      const ry = x * sy + y * cy;
      const ry2 = ry * sp - z * cp;
      const rz2 = ry * cp + z * sp;
      const s = Math.min(W, H) * 0.165 * zoom;
      return { sx: Math.round(W * 0.5 + rx * s), sy: Math.round(H * 0.54 + ry2 * s), depth: rz2 };
    };

    const drawLinePx = (x0: number, y0: number, x1: number, y1: number, color: string, dashed = false) => {
      let dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
      const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx - dy, step = 0;
      ctx.fillStyle = color;
      while (true) {
        if (!dashed || (step % 4 < 2)) ctx.fillRect(x0, y0, 1, 1);
        if (x0 === x1 && y0 === y1) break;
        const e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x0 += sx; }
        if (e2 < dx) { err += dx; y0 += sy; }
        step++;
      }
    };

    const fillPolyDither = (pts: Array<{ sx: number; sy: number }>, density: number, fgHex: string, bgHex: string) => {
      const xs = pts.map((p) => p.sx), ys = pts.map((p) => p.sy);
      const minX = Math.max(0, Math.min(...xs)), maxX = Math.min(canvas.width - 1, Math.max(...xs));
      const minY = Math.max(0, Math.min(...ys)), maxY = Math.min(canvas.height - 1, Math.max(...ys));
      ctx.fillStyle = bgHex;
      ctx.beginPath();
      ctx.moveTo(pts[0].sx, pts[0].sy);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
      ctx.closePath();
      ctx.fill();
      if (density <= 0.02) return;
      ctx.fillStyle = fgHex;
      const n = pts.length;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          if (density <= BAYER4[y & 3][x & 3]) continue;
          let inside = false;
          for (let i = 0, j = n - 1; i < n; j = i++) {
            const xi = pts[i].sx, yi = pts[i].sy, xj = pts[j].sx, yj = pts[j].sy;
            if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-6) + xi)) inside = !inside;
          }
          if (inside) ctx.fillRect(x, y, 1, 1);
        }
      }
    };

    const matchesLayer = (role: string) => {
      if (layer === "all") return true;
      if (layer === "sub") return role === "substrate" || role === "bridge";
      if (layer === "logic") return role === "logic" || role === "mxu" || role === "vpu" || role === "bridge";
      if (layer === "mem") return role === "memory" || role === "sram";
      return true;
    };

    const styleForPrim = (p: Prim) => {
      const pulse = 0.5 + 0.5 * Math.sin(stateRef.current.t * 3.8);
      if (hoverRole) {
        const match = p.role === hoverRole;
        return {
          topBg: match ? "#FBECE5" : "#FAF7F2",
          topFg: "#C2532A",
          density: match ? 0.44 : 0.02,
          sideBg: match ? "#F3D9CC" : "#F3EDE4",
          stroke: match ? "#C2532A" : "#BDB2A6",
        };
      }
      if (lens === "thermal") {
        const h = p.heat;
        return {
          topBg: h > 0.72 ? "#FBE6DC" : "#FAF5EE",
          topFg: h > 0.74 ? "#C2532A" : "#DC7D48",
          density: h * 0.80,
          sideBg: "#EFE6DA",
          stroke: h > 0.72 ? "#C2532A" : "#5C5248",
        };
      }
      if (lens === "energy") {
        const hot = p.role === hotRole || p.role === "mxu";
        return {
          topBg: hot ? "#FDF1EB" : "#FFFFFF",
          topFg: "#C2532A",
          density: hot ? 0.46 + pulse * 0.22 : (p.role === "memory" || p.role === "sram") ? 0.20 : 0.04,
          sideBg: "#F3EDE4",
          stroke: hot ? "#C2532A" : "#5C5248",
        };
      }
      if (lens === "memory") {
        const isOff = p.role === "memory";
        const isSram = p.role === "sram";
        return {
          topBg: isOff ? "#FBECE5" : isSram ? "#FDF5EA" : "#FAF7F2",
          topFg: isOff ? "#C2532A" : "#D48445",
          density: isOff ? 0.44 : isSram ? 0.32 : 0.03,
          sideBg: isOff ? "#F4DDD0" : isSram ? "#F5E7D6" : "#F2ECE3",
          stroke: (isOff || isSram) ? "#C2532A" : "#968A7E",
        };
      }
      if (lens === "floorplan") {
        const hi = p.role === "mxu" || p.role === "sram" || p.role === "memory";
        return {
          topBg: p.role === "mxu" ? "#FDF3EE" : p.role === "sram" ? "#F4EDE3" : p.role === "memory" ? "#FBECE5" : "#FFFFFF",
          topFg: "#C2532A",
          density: p.role === "mxu" ? 0.16 : p.role === "memory" ? 0.12 : 0.03,
          sideBg: "#EFE8DE",
          stroke: hi ? "#1F1A17" : "#6D6257",
        };
      }
      const isBound = p.role === hotRole;
      return {
        topBg: isBound ? "#FDF1EB" : p.role === "substrate" ? "#F5EFE6" : p.role === "sram" ? "#F8F3EC" : "#FFFFFF",
        topFg: "#C2532A",
        density: isBound ? 0.34 + pulse * 0.22 : p.role === "memory" ? 0.10 : 0.03,
        sideBg: p.role === "memory" ? "#F4E8DF" : "#EFE8DE",
        stroke: isBound ? "#C2532A" : "#1F1A17",
      };
    };

    const drawPattern = (p: Prim, ez: number, W: number, H: number, strokeCol: string) => {
      const pat = p.pattern;
      if (!pat) return;
      const line = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, col = strokeCol, dashed = false) => {
        const a = project(ax, ay, az, W, H), b = project(bx, by, bz, W, H);
        drawLinePx(a.sx, a.sy, b.sx, b.sy, col, dashed);
      };
      const zTop = ez + p.h;
      const hw = (p.w ?? 0) / 2, hd = (p.d ?? 0) / 2;
      const subtle = strokeCol === "#C2532A" ? "#D57A54" : "#A99C8E";

      if (pat === "mxu") {
        for (let i = 1; i <= 3; i++) {
          const fx = p.x - hw + ((p.w ?? 0) * i) / 4;
          const fy = p.y - hd + ((p.d ?? 0) * i) / 4;
          line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, subtle);
          line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, subtle);
        }
      } else if (pat === "sram") {
        const cols = Math.max(4, Math.round((p.w ?? 0.5) * 5));
        for (let i = 1; i < cols; i++) {
          const fx = p.x - hw + ((p.w ?? 0) * i) / cols;
          line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, subtle);
        }
        line(p.x - hw, p.y, zTop, p.x + hw, p.y, zTop, strokeCol);
      } else if (pat === "vpu") {
        for (let i = 1; i <= 5; i++) {
          const fy = p.y - hd + ((p.d ?? 0) * i) / 6;
          line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, subtle);
        }
      } else if (pat === "hbm" || pat === "dram3d") {
        line(p.x, p.y - hd, zTop, p.x, p.y + hd, zTop, strokeCol);
        line(p.x - hw, p.y, zTop, p.x + hw, p.y, zTop, subtle);
      } else if (pat === "dimm") {
        for (let i = 1; i < 6; i++) {
          const fy = p.y - hd + ((p.d ?? 0) * i) / 6;
          line(p.x + hw, fy, ez + p.h * 0.22, p.x + hw, fy, ez + p.h * 0.88, subtle);
        }
        line(p.x + hw, p.y - hd, ez + p.h * 0.20, p.x + hw, p.y + hd, ez + p.h * 0.20, "#C2532A");
      } else if (pat === "pcie_slot") {
        for (let i = 1; i < 10; i++) {
          if ((p.d ?? 0) > (p.w ?? 0)) {
            const fy = p.y - hd + ((p.d ?? 0) * i) / 10;
            line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, "#C2532A");
          } else {
            const fx = p.x - hw + ((p.w ?? 0) * i) / 10;
            line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, "#C2532A");
          }
        }
      } else if (pat === "switch") {
        line(p.x - hw * 0.8, p.y - hd * 0.8, zTop, p.x + hw * 0.8, p.y + hd * 0.8, zTop, strokeCol);
        line(p.x + hw * 0.8, p.y - hd * 0.8, zTop, p.x - hw * 0.8, p.y + hd * 0.8, zTop, strokeCol);
      } else if (pat === "wafer" && p.r) {
        for (const v of [-1.44, -0.72, 0.0, 0.72, 1.44]) {
          const span = Math.sqrt(Math.max(0, p.r * p.r - v * v)) * 0.94;
          line(v, -span, zTop, v, span, zTop, subtle);
          line(-span, v, zTop, span, v, zTop, subtle);
        }
      }
    };

    let rafId = 0;
    const render = () => {
      const st = stateRef.current;
      st.t += 0.016;
      const k = 0.14;
      st.cam.yaw += (st.target.yaw - st.cam.yaw) * k;
      st.cam.pitch += (st.target.pitch - st.cam.pitch) * k;
      st.cam.zoom += (st.target.zoom - st.cam.zoom) * k;
      st.cam.explode += (st.target.explode - st.cam.explode) * k;

      const W = canvas.width, H = canvas.height;
      ctx.fillStyle = "#FCFBF9";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#E8DFD3";
      for (let y = 8; y < H; y += 12) for (let x = 8; x < W; x += 12) ctx.fillRect(x, y, 1, 1);

      const ex = st.cam.explode;
      const exStep = ex * 0.24;

      if (ex > 0.12 && layer === "all") {
        for (const [gx, gy, z0, z1] of compiled.guides) {
          const a = project(gx, gy, z0 - exStep, W, H);
          const b = project(gx, gy, z1 + exStep * 4.8, W, H);
          drawLinePx(a.sx, a.sy, b.sx, b.sy, "#DDD3C5", true);
        }
      }

      const visible = compiled.prims.filter((p) => !(p.revealOnExplode && ex < 0.18) && matchesLayer(p.role));
      const sorted = visible.map((p) => {
        const ez = p.z + p.tier * exStep;
        const center = project(p.x, p.y, ez + p.h * 0.5, W, H);
        return { p, ez, depth: center.depth, zKey: Math.round((ez + p.h * 0.3) * 80) };
      }).sort((a, b) => (a.zKey - b.zKey) || (a.depth - b.depth));

      st.hitPolys = [];
      for (const { p, ez } of sorted) {
        const ps = styleForPrim(p);
        if (p.kind === "disc" && p.r) {
          const n = p.sides ?? 24;
          const bot = [], top = [];
          for (let i = 0; i < n; i++) {
            const ang = (i / n) * Math.PI * 2;
            let rad = p.r;
            if (p.notch && Math.sin(ang) > 0.92) rad = p.r * 0.93;
            const vx = p.x + Math.cos(ang) * rad, vy = p.y + Math.sin(ang) * rad;
            bot.push(project(vx, vy, ez, W, H));
            top.push(project(vx, vy, ez + p.h, W, H));
          }
          const sides = [];
          for (let i = 0; i < n; i++) {
            const j = (i + 1) % n;
            const pts = [bot[i], bot[j], top[j], top[i]];
            const area = (pts[1].sx - pts[0].sx) * (pts[2].sy - pts[0].sy) - (pts[1].sy - pts[0].sy) * (pts[2].sx - pts[0].sx);
            if (area > 0) sides.push({ pts, depth: (pts[0].depth + pts[1].depth + pts[2].depth + pts[3].depth) / 4 });
          }
          sides.sort((a, b) => a.depth - b.depth);
          for (const s of sides) {
            fillPolyDither(s.pts, Math.min(0.18, ps.density * 0.4), ps.topFg, ps.sideBg);
            drawLinePx(s.pts[0].sx, s.pts[0].sy, s.pts[1].sx, s.pts[1].sy, ps.stroke);
            drawLinePx(s.pts[2].sx, s.pts[2].sy, s.pts[3].sx, s.pts[3].sy, ps.stroke);
          }
          fillPolyDither(top, ps.density, ps.topFg, ps.topBg);
          for (let i = 0; i < n; i++) drawLinePx(top[i].sx, top[i].sy, top[(i + 1) % n].sx, top[(i + 1) % n].sy, ps.stroke);
          drawPattern(p, ez, W, H, ps.stroke);
          st.hitPolys.push({ role: p.role, pts: top });
        } else {
          const hw = (p.w ?? 0.5) / 2, hd = (p.d ?? 0.5) / 2;
          const c = [
            project(p.x - hw, p.y - hd, ez, W, H),
            project(p.x + hw, p.y - hd, ez, W, H),
            project(p.x + hw, p.y + hd, ez, W, H),
            project(p.x - hw, p.y + hd, ez, W, H),
            project(p.x - hw, p.y - hd, ez + p.h, W, H),
            project(p.x + hw, p.y - hd, ez + p.h, W, H),
            project(p.x + hw, p.y + hd, ez + p.h, W, H),
            project(p.x - hw, p.y + hd, ez + p.h, W, H),
          ];
          const sideFaces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]].map((idx) => {
            const pts = idx.map((i) => c[i]);
            const depth = pts.reduce((a, pt) => a + pt.depth, 0) / 4;
            const area = (pts[1].sx - pts[0].sx) * (pts[2].sy - pts[0].sy) - (pts[1].sy - pts[0].sy) * (pts[2].sx - pts[0].sx);
            return { pts, depth, area };
          }).filter((f) => f.area > 0).sort((a, b) => a.depth - b.depth);

          for (const f of sideFaces) {
            fillPolyDither(f.pts, Math.min(0.22, ps.density * 0.48), ps.topFg, ps.sideBg);
            for (let i = 0; i < 4; i++) drawLinePx(f.pts[i].sx, f.pts[i].sy, f.pts[(i + 1) & 3].sx, f.pts[(i + 1) & 3].sy, ps.stroke);
          }
          const topPts = [4, 5, 6, 7].map((i) => c[i]);
          fillPolyDither(topPts, ps.density, ps.topFg, ps.topBg);
          for (let i = 0; i < 4; i++) drawLinePx(topPts[i].sx, topPts[i].sy, topPts[(i + 1) & 3].sx, topPts[(i + 1) & 3].sy, ps.stroke);
          drawPattern(p, ez, W, H, ps.stroke);
          st.hitPolys.push({ role: p.role, pts: topPts });
        }
      }

      // Draw wires
      for (const w of compiled.wires) {
        if (w.revealOnExplode && ex < 0.18) continue;
        if (layer !== "all") {
          if (layer === "mem" && w.role !== "memory" && w.role !== "wire") continue;
          if (layer === "sub" && w.role !== "bridge") continue;
          if (layer === "logic" && w.role !== "bridge" && w.role !== "wire") continue;
        }
        const pts = w.pts.map((pt, idx) => {
          const t = w.pts.length > 1 ? idx / (w.pts.length - 1) : 0;
          const tier = w.tierEnd != null ? w.tier + (w.tierEnd - w.tier) * t : w.tier;
          return project(pt[0], pt[1], pt[2] + tier * exStep, W, H);
        });
        const wireFocus = hoverRole === w.role || (hoverRole === "wire" && (w.role === "wire" || w.role === "bridge"));
        const wireDim = Boolean(hoverRole && !wireFocus);
        const wCol = wireDim ? "#D5C9B9" : (w.dashed ? "#B4836E" : "#C2532A");
        for (let i = 0; i < pts.length - 1; i++) {
          drawLinePx(pts[i].sx, pts[i].sy, pts[i + 1].sx, pts[i + 1].sy, wCol, Boolean(w.dashed || (!wireFocus && w.pts.length === 2)));
        }
        if (w.pulse && !wireDim && pts.length >= 2) {
          const segs = pts.length - 1;
          const u = ((st.t * (wireFocus ? 1.2 : 0.75)) % 1) * segs;
          const si = Math.min(segs - 1, Math.floor(u));
          const f = u - si;
          const px = Math.round(pts[si].sx + (pts[si + 1].sx - pts[si].sx) * f);
          const py = Math.round(pts[si].sy + (pts[si + 1].sy - pts[si].sy) * f);
          ctx.fillStyle = wCol;
          ctx.fillRect(px - (wireFocus ? 2 : 1), py - (wireFocus ? 2 : 1), wireFocus ? 5 : 3, wireFocus ? 5 : 3);
        }
      }

      // Draw SVG focus callouts
      const rect = canvas.getBoundingClientRect();
      const sxScale = rect.width / W, syScale = rect.height / H;
      const shown = showAllLabels
        ? callouts
        : hoverRole
          ? callouts.filter((c) => c.role === hoverRole)
          : callouts.filter((c) => c.hot).slice(0, 1);

      let html = "";
      for (const c of shown) {
        if (!matchesLayer(c.role) && c.role !== "wire") continue;
        const p = project(c.anchor[0], c.anchor[1], c.anchor[2] + c.tier * exStep, W, H);
        const x1 = p.sx * sxScale, y1 = p.sy * syScale;
        const isHot = hoverRole ? c.role === hoverRole : c.hot;
        const stroke = isHot ? "#C2532A" : "#1F1A17";
        const boxW = Math.min(rect.width - 20, Math.max(c.label.length, c.sub.length) * 6.3 + 20);
        const boxH = 34;
        const rawX2 = x1 + c.dx;
        const rawBx = rawX2 < x1 ? rawX2 - boxW : rawX2;
        const bx = Math.max(10, Math.min(rect.width - boxW - 10, rawBx));
        const by = Math.max(44, Math.min(rect.height - 48 - boxH, y1 + c.dy - boxH / 2));
        const x2 = bx + boxW / 2 < x1 ? bx + boxW : bx;
        const y2 = by + boxH / 2;
        html += `<g>
          <polyline points="${x1.toFixed(1)},${y1.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}" fill="none" stroke="${stroke}" stroke-width="1.2" stroke-dasharray="3 2" />
          <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="3.1" fill="${stroke}" stroke="#FFFFFF" stroke-width="1.2" />
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${boxW.toFixed(1)}" height="${boxH}" rx="6" fill="#FFFFFF" stroke="${stroke}" stroke-width="1.3" />
          <text x="${(bx + 8).toFixed(1)}" y="${(by + 14).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="${stroke}">${c.label}</text>
          <text x="${(bx + 8).toFixed(1)}" y="${(by + 26).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="9" fill="#5C5248">${c.sub}</text>
        </g>`;
      }
      svg.innerHTML = html;

      rafId = requestAnimationFrame(render);
    };
    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, [compiled, callouts, lens, layer, hoverRole, hotRole, showAllLabels]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    stateRef.current.dragging = true;
    stateRef.current.lastX = e.clientX;
    stateRef.current.lastY = e.clientY;
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = stateRef.current;
    if (st.dragging) {
      const dx = e.clientX - st.lastX, dy = e.clientY - st.lastY;
      st.lastX = e.clientX; st.lastY = e.clientY;
      st.target.yaw += dx * 0.01;
      st.target.pitch = Math.max(0.12, Math.min(1.55, st.target.pitch + dy * 0.01));
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas || (e.target as HTMLElement).closest("button")) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
    let picked: string | null = null;
    for (let i = st.hitPolys.length - 1; i >= 0; i--) {
      const { role, pts } = st.hitPolys[i];
      let inside = false;
      for (let a = 0, b = pts.length - 1; a < pts.length; b = a++) {
        const xi = pts[a].sx, yi = pts[a].sy, xj = pts[b].sx, yj = pts[b].sy;
        if (((yi > my) !== (yj > my)) && (mx < (xj - xi) * (my - yi) / ((yj - yi) || 1e-6) + xi)) inside = !inside;
      }
      if (inside) { picked = role; break; }
    }
    setLocalHover(picked);
    onHoverRole?.(picked);
  };

  const handlePointerUp = () => { stateRef.current.dragging = false; };
  const handlePointerLeave = () => {
    stateRef.current.dragging = false;
    setLocalHover(null);
    onHoverRole?.(null);
  };

  const headline = result?.headline;
  const specSummary = [
    headline?.die_area_mm2 ? `${Math.round(headline.die_area_mm2)} mm²` : null,
    headline?.power_w ? `${headline.power_w.toFixed(1)} W` : null,
    headline?.peak_temp_c ? `${headline.peak_temp_c.toFixed(1)} °C` : null,
  ].filter(Boolean).join(" · ");

  const topBound = result?.binding_chain?.[0];

  return (
    <div className="overflow-hidden rounded-2xl border-[1.5px] border-ink bg-surface shadow-[3px_3px_0_#E4DACB]">
      <div
        ref={paneRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerLeave}
        className="relative h-[340px] w-full cursor-grab select-none overflow-hidden bg-[#FCFBF9] active:cursor-grabbing"
      >
        <canvas ref={canvasRef} className="block h-full w-full" style={{ imageRendering: "pixelated" }} />
        <svg ref={svgRef} className="pointer-events-none absolute inset-0 h-full w-full overflow-visible" />

        {/* Top HUD */}
        <div className="pointer-events-none absolute top-3 right-3 left-3 flex flex-wrap items-center justify-between gap-2">
          <div className="rounded-lg border border-ink bg-white/95 px-2.5 py-1 font-mono text-[10.5px] font-semibold tracking-wide text-ink shadow-[2px_2px_0_#E4DACB]">
            {activeArch === "rack" ? `${detected.chips}× NODE TRAY` : detected.archLabel}
            {activeArch === "rack" ? ` · ${activeTopo === "torus2d" ? "2D TORUS" : activeTopo === "ring" ? "RING" : "NVSWITCH"}` : ""}
          </div>
          {topBound && (
            <div className="rounded-lg border border-ink bg-white/95 px-2.5 py-1 font-mono text-[10.5px] text-ink-muted shadow-[2px_2px_0_#E4DACB]">
              BOUND // <strong className="text-ink">{topBound.label.toUpperCase()} {topBound.share_pct.toFixed(1)}%</strong>
            </div>
          )}
        </div>

        {/* Bottom controls */}
        <div className="pointer-events-none absolute right-3 bottom-3 left-3 flex flex-wrap items-center justify-between gap-2">
          <div className="pointer-events-auto inline-flex gap-0.5 rounded-lg border border-ink bg-white/95 p-0.5 shadow-[2px_2px_0_#E4DACB]">
            {(["all", "sub", "logic", "mem"] as LayerFilter[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setLayer(id)}
                className={`rounded-md px-2 py-1 font-mono text-[10px] font-semibold uppercase tracking-wide transition ${
                  layer === id ? "bg-rust text-[#FAF7F2]" : "text-ink-muted hover:text-ink"
                }`}
              >
                {id}
              </button>
            ))}
          </div>

          <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
            {detected.chips > 1 && (
              <div className="inline-flex gap-0.5 rounded-lg border border-ink bg-white/95 p-0.5 shadow-[2px_2px_0_#E4DACB]">
                {(["package", "rack"] as const).map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    onClick={() => setScope(sc)}
                    className={`rounded-md px-2 py-1 font-mono text-[10px] font-semibold uppercase transition ${
                      scope === sc ? "bg-rust text-[#FAF7F2]" : "text-ink-muted hover:text-ink"
                    }`}
                  >
                    {sc === "package" ? "Package" : `${detected.chips}× Tray`}
                  </button>
                ))}
              </div>
            )}
            {activeArch === "rack" && (
              <div className="inline-flex gap-0.5 rounded-lg border border-ink bg-white/95 p-0.5 shadow-[2px_2px_0_#E4DACB]">
                {(["torus2d", "ring", "nvswitch"] as FabricTopo[]).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTopoOverride(t)}
                    className={`rounded-md px-2 py-1 font-mono text-[10px] font-semibold uppercase transition ${
                      activeTopo === t ? "bg-rust text-[#FAF7F2]" : "text-ink-muted hover:text-ink"
                    }`}
                  >
                    {t === "torus2d" ? "2D Torus" : t === "ring" ? "Ring" : "NVSwitch"}
                  </button>
                ))}
              </div>
            )}
            <button
              type="button"
              onClick={() => setExploded((v) => !v)}
              className={`rounded-lg border border-ink px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-wide shadow-[2px_2px_0_#E4DACB] transition ${
                exploded ? "bg-rust text-[#FAF7F2]" : "bg-white/95 text-ink hover:text-rust"
              }`}
            >
              Explode
            </button>
            <button
              type="button"
              onClick={() => setShowAllLabels((v) => !v)}
              className={`rounded-lg border border-ink px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-wide shadow-[2px_2px_0_#E4DACB] transition ${
                showAllLabels ? "bg-rust text-[#FAF7F2]" : "bg-white/95 text-ink hover:text-rust"
              }`}
            >
              {showAllLabels ? "Labels: All" : "Labels: Focus"}
            </button>
            {specSummary && (
              <div className="hidden rounded-lg border border-ink bg-white/95 px-2.5 py-1 font-mono text-[10px] text-ink-muted shadow-[2px_2px_0_#E4DACB] sm:block">
                {specSummary}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export function archClassFromName(id: string, name: string): ArchClass {
  const s = `${id} ${name}`.toLowerCase();
  if (s.includes("wafer") || s.includes("wse")) return "wafer";
  if (s.includes("hbm")) return "hbm25d";
  if (s.includes("direct") || s.includes("3d") || s.includes("bonded")) return "dram3d";
  if (s.includes("ddr5") || s.includes("ddr4") || s.includes("pcie")) return "pcie_ddr5";
  if (s.includes("lpddr") || s.includes("edge")) return "lpddr_board";
  if (s.includes("chiplet") || s.includes("mi300") || s.includes("gaudi") || s.includes("b200")) return "chiplets";
  if (s.includes("rack") || s.includes("pod") || s.includes("tray")) return "rack";
  return "hbm25d";
}

export function MiniHardware3D({
  chipId,
  chipName,
  accent = false,
  lens = "bottleneck",
  exploded = false,
  tall = false,
}: {
  chipId: string;
  chipName: string;
  accent?: boolean;
  lens?: StageLens;
  exploded?: boolean;
  tall?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const arch = useMemo(() => archClassFromName(chipId, chipName), [chipId, chipName]);
  const compiled = useMemo(
    () => compileHardware(arch, "torus2d", 2, null, {}, 25, 85),
    [arch],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const W = tall ? 260 : 180;
    const H = tall ? 180 : 104;
    canvas.width = W;
    canvas.height = H;

    ctx.fillStyle = accent ? "#FDF6F2" : "#FCFBF9";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#EAE0D4";
    for (let y = 6; y < H; y += 10) for (let x = 6; x < W; x += 10) ctx.fillRect(x, y, 1, 1);

    const view = LENS_VIEWS[lens];
    const yaw = view.yaw;
    const pitch = view.pitch;
    const exStep = (exploded ? 0.95 : view.explode * 0.65) * 0.22;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const project = (x: number, y: number, z: number) => {
      const rx = x * cy - y * sy;
      const ry = x * sy + y * cy;
      const ry2 = ry * sp - z * cp;
      const rz2 = ry * cp + z * sp;
      const s = Math.min(W, H) * (arch === "wafer" ? 0.195 : 0.24);
      return { sx: Math.round(W * 0.5 + rx * s), sy: Math.round(H * 0.54 + ry2 * s), depth: rz2 };
    };

    const drawLine = (x0: number, y0: number, x1: number, y1: number, col: string) => {
      let dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
      const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx - dy;
      ctx.fillStyle = col;
      while (true) {
        ctx.fillRect(x0, y0, 1, 1);
        if (x0 === x1 && y0 === y1) break;
        const e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x0 += sx; }
        if (e2 < dx) { err += dx; y0 += sy; }
      }
    };

    const fillPoly = (pts: Array<{ sx: number; sy: number }>, bg: string, dither: boolean) => {
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.moveTo(pts[0].sx, pts[0].sy);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
      ctx.closePath();
      ctx.fill();
      if (!dither) return;
      const xs = pts.map((p) => p.sx), ys = pts.map((p) => p.sy);
      const minX = Math.max(0, Math.min(...xs)), maxX = Math.min(W - 1, Math.max(...xs));
      const minY = Math.max(0, Math.min(...ys)), maxY = Math.min(H - 1, Math.max(...ys));
      ctx.fillStyle = "#C2532A";
      const n = pts.length;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          if (0.36 <= BAYER4[y & 3][x & 3]) continue;
          let inside = false;
          for (let i = 0, j = n - 1; i < n; j = i++) {
            const xi = pts[i].sx, yi = pts[i].sy, xj = pts[j].sx, yj = pts[j].sy;
            if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-6) + xi)) inside = !inside;
          }
          if (inside) ctx.fillRect(x, y, 1, 1);
        }
      }
    };

    const visible = compiled.prims.filter((p) => !(p.revealOnExplode && !exploded));
    const sorted = visible.map((p) => {
      const ez = p.z + p.tier * exStep;
      const center = project(p.x, p.y, ez + p.h * 0.5);
      return { p, ez, depth: center.depth, zKey: Math.round((ez + p.h * 0.3) * 80) };
    }).sort((a, b) => (a.zKey - b.zKey) || (a.depth - b.depth));

    for (const { p, ez } of sorted) {
      const hi = lens === "memory" ? (p.role === "memory" || p.role === "sram") : lens === "thermal" ? (p.heat > 0.65) : (p.role === "mxu" || (arch === "wafer" && p.role === "sram") || (arch === "dram3d" && p.role === "memory"));
      const stroke = hi && accent ? "#C2532A" : "#1F1A17";
      const topBg = hi ? "#FBECE5" : p.role === "substrate" ? "#F4EDE3" : "#FFFFFF";
      const sideBg = p.role === "memory" ? "#F3E5DB" : "#EFE8DE";

      if (p.kind === "disc" && p.r) {
        const n = 20;
        const bot = [], top = [];
        for (let i = 0; i < n; i++) {
          const ang = (i / n) * Math.PI * 2;
          let rad = p.r;
          if (p.notch && Math.sin(ang) > 0.92) rad = p.r * 0.93;
          bot.push(project(p.x + Math.cos(ang) * rad, p.y + Math.sin(ang) * rad, ez));
          top.push(project(p.x + Math.cos(ang) * rad, p.y + Math.sin(ang) * rad, ez + p.h));
        }
        for (let i = 0; i < n; i++) {
          const j = (i + 1) % n;
          const pts = [bot[i], bot[j], top[j], top[i]];
          const area = (pts[1].sx - pts[0].sx) * (pts[2].sy - pts[0].sy) - (pts[1].sy - pts[0].sy) * (pts[2].sx - pts[0].sx);
          if (area > 0) {
            fillPoly(pts, sideBg, false);
            drawLine(pts[0].sx, pts[0].sy, pts[1].sx, pts[1].sy, stroke);
          }
        }
        fillPoly(top, topBg, hi);
        for (let i = 0; i < n; i++) drawLine(top[i].sx, top[i].sy, top[(i + 1) % n].sx, top[(i + 1) % n].sy, stroke);
      } else {
        const hw = (p.w ?? 0.5) / 2, hd = (p.d ?? 0.5) / 2;
        const c = [
          project(p.x - hw, p.y - hd, ez),
          project(p.x + hw, p.y - hd, ez),
          project(p.x + hw, p.y + hd, ez),
          project(p.x - hw, p.y + hd, ez),
          project(p.x - hw, p.y - hd, ez + p.h),
          project(p.x + hw, p.y - hd, ez + p.h),
          project(p.x + hw, p.y + hd, ez + p.h),
          project(p.x - hw, p.y + hd, ez + p.h),
        ];
        const faces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
          .map((idx) => idx.map((i) => c[i]))
          .filter((pts) => (pts[1].sx - pts[0].sx) * (pts[2].sy - pts[0].sy) - (pts[1].sy - pts[0].sy) * (pts[2].sx - pts[0].sx) > 0);
        for (const pts of faces) {
          fillPoly(pts, sideBg, false);
          for (let i = 0; i < 4; i++) drawLine(pts[i].sx, pts[i].sy, pts[(i + 1) & 3].sx, pts[(i + 1) & 3].sy, stroke);
        }
        const topPts = [4, 5, 6, 7].map((i) => c[i]);
        fillPoly(topPts, topBg, hi);
        for (let i = 0; i < 4; i++) drawLine(topPts[i].sx, topPts[i].sy, topPts[(i + 1) & 3].sx, topPts[(i + 1) & 3].sy, stroke);
      }
    }
  }, [compiled, arch, accent, lens, exploded, tall]);

  return (
    <canvas
      ref={canvasRef}
      className={tall ? "h-[200px] w-full rounded-xl border-[1.5px] border-ink bg-[#FCFBF9]" : "h-[104px] w-full rounded-lg border border-border-strong bg-[#FCFBF9]"}
      style={{ imageRendering: "pixelated" }}
    />
  );
}
