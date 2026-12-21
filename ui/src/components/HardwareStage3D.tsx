import { useEffect, useMemo, useRef, useState } from "react";
import type { BindingSegment, EvaluateResponse, MemoryRow } from "../types";
import { detectArch, archClassFromName, pickCalloutTiers, type ArchClass, type FabricTopo, type FloorplanGeometry } from "../archClassifier";

export type StageLens = "bottleneck" | "energy" | "thermal" | "floorplan" | "memory";
type LayerFilter = "all" | "sub" | "logic" | "mem";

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

export interface HardwareStage3DProps {
  lens: StageLens;
  result: EvaluateResponse | null;
  selectedRole?: string | null;
  onHoverRole?: (role: string | null) => void;
}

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


function normHeat(tempC: number | undefined, ambientC: number, limitC: number, fallback: number): number {
  if (tempC == null || !Number.isFinite(tempC)) return fallback;
  return Math.max(0.08, Math.min(0.98, (tempC - ambientC) / Math.max(10, limitC - ambientC)));
}

/** Maximum number of accelerator nodes drawn in the tray view; larger systems show a representative slice. */
const RACK_MAX_RENDERED = 8;

interface RackGrid {
  rows: number;
  cols: number;
  xs: number[];
  ys: number[];
  nodes: Array<{ r: number; c: number; x: number; y: number }>;
  rendered: number;
  total: number;
}

/** Node grid for the tray view: ≤2 chips → 1×2, ≤4 → 2×2, otherwise 2×4 (capped at 8 rendered nodes). */
function rackGrid(chips: number): RackGrid {
  const total = Math.max(1, Math.floor(Number.isFinite(chips) ? chips : 1));
  const rendered = Math.min(total, RACK_MAX_RENDERED);
  const [rows, cols] = total <= 2 ? [1, 2] : total <= 4 ? [2, 2] : [2, 4];
  const pitchX = cols >= 4 ? 1.12 : 1.68;
  const xs = Array.from({ length: cols }, (_, c) => (c - (cols - 1) / 2) * pitchX);
  const ys = rows === 1 ? [0] : [-0.92, 0.92];
  const nodes: RackGrid["nodes"] = [];
  for (let r = 0; r < rows && nodes.length < rendered; r++) {
    for (let c = 0; c < cols && nodes.length < rendered; c++) {
      nodes.push({ r, c, x: xs[c], y: ys[r] });
    }
  }
  return { rows, cols, xs, ys, nodes, rendered: nodes.length, total };
}

/** HUD caption for the tray view, honest about representative slices of large systems. */
function rackCaption(chips: number): string {
  const g = rackGrid(chips);
  return g.rendered < g.total ? `${g.rendered} OF ${g.total}× NODE TRAY` : `${g.total}× NODE TRAY`;
}

/** Callout label for the off-die memory tier, derived from its technology/tier name. */
function offDieMemLabel(row: MemoryRow | undefined): string | null {
  if (!row || String(row.tier ?? "").toLowerCase() === "unavailable") return null;
  const tech = typeof row.technology === "string" ? row.technology : "";
  const key = `${tech} ${row.tier ?? ""}`.toLowerCase();
  if (/hbm\s*_?3e/.test(key)) return "HBM3E";
  if (/hbm\s*_?3/.test(key)) return "HBM3";
  if (/hbm\s*_?2e/.test(key)) return "HBM2E";
  if (/hbm\s*_?2/.test(key)) return "HBM2";
  if (/hbm/.test(key)) return "HBM";
  if (/lpddr/.test(key)) return "LPDDR";
  if (/gddr\s*_?7/.test(key)) return "GDDR7";
  if (/gddr/.test(key)) return "GDDR6";
  if (/ddr\s*_?5/.test(key)) return "DDR5";
  if (/bond|dram/.test(key)) return "DIRECT-BONDED DRAM";
  const raw = (tech || row.tier || "").trim();
  return raw ? shortCalloutLabel(raw.replace(/_/g, " ")) : "OFF-DIE MEMORY";
}

function compileHardware(
  archId: ArchClass,
  topoId: FabricTopo,
  stackCount: number,
  floorplan: FloorplanGeometry | null,
  blockTemps: Record<string, number>,
  ambientTemp: number,
  limitTemp: number,
  chips: number = RACK_MAX_RENDERED,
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
      addWire({ role: "bridge", tier: 1.1, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[wx, -0.18, -0.10], [wx, -0.18, -0.06]] });
      addWire({ role: "bridge", tier: 1.1, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[wx, 0.18, -0.10], [wx, 0.18, -0.06]] });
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
        // Anchored on substrate routing plane (tier 0) + vertical drop pins on explode
        addWire({ role: "wire", tier: 0, pts: [[side * 1.34, hy, -0.24], [side * 1.54, hy, -0.24]] });
        addWire({ role: "wire", tier: 0, tierEnd: 2.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.34, hy, -0.24], [side * 1.34, hy, -0.06]] });
        addWire({ role: "wire", tier: 0, tierEnd: 2.6, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.54, hy, -0.24], [side * 1.54, hy, -0.04]] });
        addWire({ role: "memory", tier: 2.6, tierEnd: 3.8, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.92, hy, 0.04], [side * 1.92, hy, 0.44]] });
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
      // Motherboard DDR5 channel traces anchored firmly to motherboard PCB (tier 0) + vertical pins on explode
      const dy = -0.35 + i * 0.24;
      addWire({ role: "memory", tier: 0, pts: [[dx, dy, -0.19], [-1.24, dy, -0.19]] });
      addWire({ role: "memory", tier: 0, tierEnd: 1.6, revealOnExplode: true, pulse: false, dashed: true, pts: [[dx, dy, -0.19], [dx, dy, -0.08]] });
      addWire({ role: "memory", tier: 0, tierEnd: 1.4, revealOnExplode: true, pulse: false, dashed: true, pts: [[-1.24, dy, -0.19], [-1.24, dy, -0.16]] });
    }
    // PCIe Gen5 x16 traces anchored firmly to PCB plane (tier 0) + vertical pins on explode
    for (const wy of [-0.42, -0.14, 0.14, 0.42]) {
      addWire({ role: "wire", tier: 0, pts: [[-0.30, wy, -0.18], [0.14, wy, -0.12], [0.68, wy, -0.12]] });
      addWire({ role: "wire", tier: 0, tierEnd: 1.4, revealOnExplode: true, pulse: false, dashed: true, pts: [[-0.30, wy, -0.18], [-0.30, wy, -0.16]] });
      addWire({ role: "wire", tier: 0, tierEnd: 0.8, revealOnExplode: true, pulse: false, dashed: true, pts: [[0.14, wy, -0.12], [0.14, wy, -0.14]] });
      addWire({ role: "wire", tier: 0, tierEnd: 1.4, revealOnExplode: true, pulse: false, dashed: true, pts: [[0.68, wy, -0.12], [0.68, wy, -0.08]] });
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
        // Serpentine traces anchored firmly ON the PCB (tier 0) + vertical drop pins on explode
        const wy = ly + oy;
        addWire({ role: "wire", tier: 0, pts: makeSerpentine(side * 0.86, wy, side * 1.22, wy, -0.17, 3, 0.07) });
        addWire({ role: "wire", tier: 0, tierEnd: 1.1, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 0.86, wy, -0.17], [side * 0.86, wy, -0.16]] });
        addWire({ role: "wire", tier: 0, tierEnd: 1.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.22, wy, -0.17], [side * 1.22, wy, -0.16]] });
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

    // N× accelerator nodes rigidly at tier 1.6 (with HBM stacks fanning slightly above at tier 2.3).
    // Grid follows the real chip count (1×2, 2×2, 2×4); larger systems render a representative 2×4 slice.
    const grid = rackGrid(chips);
    const { xs, ys } = grid;
    const nodes = grid.nodes;
    const has = (r: number, c: number) => nodes.some((n) => n.r === r && n.c === c);
    const midC = (grid.cols - 1) / 2;
    for (const n of nodes) {
      const gx = n.x;
      const gy = n.y;
      addBox({ role: "logic", tier: 1.6, x: gx, y: gy, z: -0.18, w: 0.86, d: 0.78, h: 0.12, heat: 0.64 });
      addBox({ role: "mxu", tier: 1.6, pattern: "mxu", x: gx, y: gy - 0.10, z: -0.04, w: 0.68, d: 0.38, h: 0.12, heat: 0.84 - Math.abs(n.c - midC) * 0.05 });
      addBox({ role: "sram", tier: 1.6, pattern: "sram", x: gx, y: gy + 0.22, z: -0.04, w: 0.68, d: 0.18, h: 0.10, heat: 0.60 });
      for (const side of [-1, 1]) {
        addBox({ role: "memory", tier: 2.3, pattern: "hbm", x: gx + side * 0.38, y: gy - 0.04, z: -0.04, w: 0.12, d: 0.58, h: 0.20, heat: 0.56 });
      }
    }

    // Fabric topology links anchored cleanly to tier 1.6 (nodes) or tier 0 (backplane traces)!
    if (topoId === "nvswitch") {
      // Two switch planes sit between columns on a 4-wide grid; a single central switch otherwise.
      const switchXs = grid.cols >= 4 ? [-0.62, 0.62] : [0];
      for (const sx of switchXs) {
        addBox({ role: "wire", tier: 1.6, pattern: "switch", x: sx, y: 0, z: -0.14, w: 0.76, d: 0.64, h: 0.18, heat: 0.72 });
      }
      if (switchXs.length > 1) {
        addWire({ role: "wire", tier: 1.6, pts: [[-0.24, 0, -0.04], [0.24, 0, -0.04]] });
      }
      for (const n of nodes) {
        const sign = n.x < 0 ? -1 : 1;
        if (grid.rows === 1) {
          // Nodes flank the switch on the same row: straight backplane trace into the switch edge.
          addWire({ role: "wire", tier: 0, pts: [[n.x - sign * 0.43, 0, -0.19], [sign * 0.38, 0, -0.19]] });
          addWire({ role: "wire", tier: 0, tierEnd: 1.6, revealOnExplode: true, pulse: false, dashed: true, pts: [[n.x - sign * 0.43, 0, -0.19], [n.x - sign * 0.43, 0, -0.18]] });
          continue;
        }
        const swX = switchXs.length > 1 ? sign * 0.62 : sign * 0.2;
        const midY = n.y * 0.42;
        addWire({ role: "wire", tier: 0, pts: [[n.x, n.y * 0.58, -0.19], [n.x, midY, -0.19], [swX, midY, -0.19], [swX, n.y > 0 ? 0.32 : -0.32, -0.19]] });
        addWire({ role: "wire", tier: 0, tierEnd: 1.6, revealOnExplode: true, pulse: false, dashed: true, pts: [[n.x, n.y * 0.58, -0.19], [n.x, n.y * 0.58, -0.18]] });
      }
    } else if (topoId === "torus2d") {
      // Anchored directly to node tier (1.6) so torus links move WITH the nodes on Explode!
      for (let r = 0; r < grid.rows; r++) {
        let lastC = -1;
        for (let c = 0; c < grid.cols; c++) {
          if (has(r, c)) lastC = c;
          if (c + 1 < grid.cols && has(r, c) && has(r, c + 1)) {
            addWire({ role: "wire", tier: 1.6, pts: [[xs[c] + 0.43, ys[r], -0.04], [xs[c + 1] - 0.43, ys[r], -0.04]] });
          }
        }
        // Wrap-around link only when it connects distinct non-adjacent nodes.
        if (lastC >= 2 && has(r, 0)) {
          const outY = grid.rows === 1 ? -0.58 : r === 0 ? -0.58 : 0.58;
          addWire({ role: "wire", tier: 1.6, pts: makeArc([xs[0], ys[r], 0.04], [xs[lastC], ys[r], 0.04], 0.56, 0, outY, 10) });
        }
      }
      if (grid.rows === 2) {
        for (let c = 0; c < grid.cols; c++) {
          if (!has(0, c) || !has(1, c)) continue;
          addWire({ role: "wire", tier: 1.6, pts: [[xs[c], ys[0] + 0.40, -0.04], [xs[c], ys[1] - 0.40, -0.04]] });
          addWire({ role: "wire", tier: 1.6, pts: makeArc([xs[c], ys[0], 0.02], [xs[c], ys[1], 0.02], 0.34, 0, 0, 8) });
        }
      }
    } else if (topoId === "ring") {
      // Snake order: row 0 left→right, row 1 right→left, restricted to rendered nodes.
      const ringOrder: Array<[number, number]> = [];
      for (let r = 0; r < grid.rows; r++) {
        for (let k = 0; k < grid.cols; k++) {
          const c = r % 2 === 0 ? k : grid.cols - 1 - k;
          if (has(r, c)) ringOrder.push([xs[c], ys[r]]);
        }
      }
      const linkCount = ringOrder.length > 2 ? ringOrder.length : ringOrder.length - 1;
      for (let i = 0; i < linkCount; i++) {
        const a = ringOrder[i];
        const b = ringOrder[(i + 1) % ringOrder.length];
        addWire({ role: "wire", tier: 1.6, pts: [[a[0], a[1], 0.02], [b[0], b[1], 0.02]] });
      }
    }
    guides.push([-2.4, -1.5, -0.54, 0.4], [2.4, -1.5, -0.54, 0.4], [2.4, 1.5, -0.54, 0.4], [-2.4, 1.5, -0.54, 0.4]);
  }

  else if (archId === "gddr_board") {
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.34, w: 4.8, d: 3.1, h: 0.16, pattern: "pcb", heat: 0.22 });
    addBox({ role: "substrate", tier: 1.1, x: 0, y: 0, z: -0.16, w: 1.68, d: 1.56, h: 0.12, heat: 0.40 });
    addBox({ role: "logic", tier: 2.0, x: 0, y: 0, z: -0.02, w: 1.38, d: 1.28, h: 0.14, heat: 0.62 });
    addBox({ role: "mxu", tier: 2.0, pattern: "mxu", x: 0, y: -0.18, z: 0.12, w: 1.12, d: 0.68, h: 0.11, heat: 0.72 });
    addBox({ role: "sram", tier: 2.0, pattern: "sram", x: 0, y: 0.42, z: 0.12, w: 1.12, d: 0.30, h: 0.10, heat: 0.52 });

    const perSide = Math.max(1, Math.min(3, Math.ceil(stackCount / 2)));
    for (const side of [-1, 1]) {
      for (let sIdx = 0; sIdx < perSide; sIdx++) {
        const sy = perSide === 1 ? 0 : (-0.65 + (sIdx * 1.3) / (perSide - 1));
        const sd = perSide === 1 ? 1.26 : (1.1 / perSide);
        addBox({ role: "memory", tier: 1.2, pattern: "dram3d", x: side * 1.72, y: sy, z: -0.14, w: 0.58, d: sd, h: 0.18, heat: 0.52 });
        for (const oy of [-0.14, 0.14]) {
          const wy = sy + oy;
          addWire({ role: "wire", tier: 0, pts: makeSerpentine(side * 0.86, wy, side * 1.40, wy, -0.17, 3, 0.07) });
          addWire({ role: "wire", tier: 0, tierEnd: 1.1, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 0.86, wy, -0.17], [side * 0.86, wy, -0.16]] });
          addWire({ role: "wire", tier: 0, tierEnd: 1.2, revealOnExplode: true, pulse: false, dashed: true, pts: [[side * 1.40, wy, -0.17], [side * 1.40, wy, -0.14]] });
        }
      }
    }
    guides.push([-2.1, -1.4, -0.34, 0.6], [2.1, -1.4, -0.34, 0.6], [2.1, 1.4, -0.34, 0.6], [-2.1, 1.4, -0.34, 0.6]);
  }

  else if (archId === "sram_die") {
    for (let r = -2; r <= 2; r++) {
      for (let c = -3; c <= 3; c++) {
        if ((r + c) % 2 !== 0) continue;
        addDisc({ role: "substrate", tier: -1, x: c * 0.44, y: r * 0.44, z: -0.52, r: 0.07, h: 0.07, sides: 8, revealOnExplode: true, heat: 0.12 });
      }
    }
    addBox({ role: "substrate", tier: 0, x: 0, y: 0, z: -0.40, w: 3.6, d: 2.4, h: 0.16, pattern: "pcb", heat: 0.18 });
    addBox({ role: "logic", tier: 1.6, x: 0, y: 0, z: -0.10, w: 2.6, d: 1.9, h: 0.16, heat: 0.56 });
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 4; c++) {
        addBox({
          role: "mxu", tier: 1.6, pattern: "mxu",
          x: -0.72 + c * 0.48, y: -0.28 + r * 0.56, z: 0.06,
          w: 0.40, d: 0.46, h: 0.11, heat: 0.78 - Math.abs(c - 1.5) * 0.08,
        });
      }
    }
    addBox({ role: "sram", tier: 1.6, pattern: "sram", x: 0, y: 0.62, z: 0.06, w: 2.2, d: 0.44, h: 0.10, heat: 0.50 });
    for (const sx of [-1.08, 1.08]) {
      addBox({ role: "vpu", tier: 1.6, pattern: "vpu", x: sx, y: -0.08, z: 0.06, w: 0.16, d: 1.08, h: 0.10, heat: 0.60 });
    }
    for (let c = 0; c < 3; c++) {
      const x0 = -0.72 + c * 0.48 + 0.20;
      const x1 = -0.72 + (c + 1) * 0.48 - 0.20;
      addWire({ role: "wire", tier: 1.6, pts: [[x0, 0, 0.12], [x1, 0, 0.12]] });
    }
    guides.push([-1.4, -1.0, -0.40, 0.5], [1.4, -1.0, -0.40, 0.5], [1.4, 1.0, -0.40, 0.5], [-1.4, 1.0, -0.40, 0.5]);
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

function buildCallouts(arch: ArchClass, topo: FabricTopo, result: EvaluateResponse | null, hotRole: string, chips: number = RACK_MAX_RENDERED): Callout[] {
  const topSeg = result?.binding_chain?.[0];
  const topLabel = topSeg ? shortCalloutLabel(topSeg.label) : "MATRIX ARRAYS";
  const topSub = topSeg ? `${topSeg.share_pct.toFixed(1)}% of step` : "Primary limit";
  const peakC = result?.headline?.peak_temp_c;
  // Placement-aware: an on-die tier (e.g. MI300X LDS) must never be labeled on the HBM stacks.
  const { offDie, onDie: sramRow } = pickCalloutTiers(result?.memory_table);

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
    const { nodes, rows, cols } = rackGrid(chips);
    const first = nodes[0];
    const last = nodes[nodes.length - 1];
    const sramNode = nodes[rows > 1 ? Math.min(nodes.length - 1, cols + Math.min(1, cols - 1)) : 0];
    const memLabel = offDieMemLabel(offDie);
    const out: Callout[] = [
      { role: "wire", anchor: [0, 0, 0.24], tier: 1.6, dx: 88, dy: -62, label: fLbl, sub: hotRole === "wire" ? topSub : "Scale-up links", hot: hotRole === "wire" },
      { role: "mxu", anchor: [first.x, first.y, 0.24], tier: 1.6, dx: -96, dy: -42, label: topLabel, sub: peakC ? `${topSub} · ${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
    ];
    if (memLabel) {
      out.push({ role: "memory", anchor: [last.x, last.y, 0.30], tier: 2.3, dx: 88, dy: 42, label: memLabel, sub: memSub, hot: hotRole === "memory" });
    }
    out.push({ role: "sram", anchor: [sramNode.x, sramNode.y, 0.24], tier: 1.6, dx: -90, dy: 44, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" });
    return out;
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
  if (arch === "gddr_board") {
    return [
      { role: "mxu", anchor: [0, -0.18, 0.24], tier: 2.0, dx: 18, dy: -60, label: topLabel, sub: peakC ? `${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
      { role: "memory", anchor: [-1.72, 0, 0.08], tier: 1.2, dx: -96, dy: -38, label: offDie?.tier?.toUpperCase() || "GDDR6", sub: memSub, hot: hotRole === "memory" },
      { role: "sram", anchor: [0, 0.42, 0.24], tier: 2.0, dx: 86, dy: 40, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
      { role: "wire", anchor: [-0.86, 0, -0.17], tier: 0, dx: -88, dy: 48, label: "PCB TRACES", sub: "Board bus", hot: hotRole === "wire" },
    ];
  }
  if (arch === "sram_die") {
    return [
      { role: "mxu", anchor: [0, -0.12, 0.18], tier: 1.6, dx: 18, dy: -60, label: topLabel, sub: peakC ? `${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
      { role: "sram", anchor: [0, 0.62, 0.18], tier: 1.6, dx: 86, dy: 40, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
      { role: "vpu", anchor: [1.08, -0.08, 0.18], tier: 1.6, dx: 86, dy: -16, label: "VECTOR UNIT", sub: "Vector / SFU", hot: hotRole === "vpu" },
      { role: "wire", anchor: [0, 0, 0.12], tier: 1.6, dx: -88, dy: 48, label: "ON-DIE MESH", sub: "NoC links", hot: hotRole === "wire" },
    ];
  }
  const memLabel = offDieMemLabel(offDie) || "HBM STACKS";
  return [
    { role: "mxu", anchor: [0, -0.12, 0.26], tier: 2.2, dx: 18, dy: -62, label: topLabel, sub: peakC ? `${topSub} · ${peakC.toFixed(1)} °C` : topSub, hot: hotRole === "mxu" },
    { role: "memory", anchor: [-1.74, 0, 0.86], tier: 4.6, dx: -100, dy: -40, label: memLabel, sub: memSub, hot: hotRole === "memory" },
    { role: "sram", anchor: [0, 0.78, 0.26], tier: 2.2, dx: 86, dy: 42, label: "ON-DIE SRAM", sub: sramSub, hot: hotRole === "sram" },
    { role: "vpu", anchor: [1.05, -0.12, 0.26], tier: 2.2, dx: 88, dy: -16, label: "VECTOR UNIT", sub: "Vector / SFU", hot: hotRole === "vpu" },
    { role: "wire", anchor: [-1.26, 0, -0.06], tier: 1.0, dx: -92, dy: 52, label: "INTERPOSER RDL", sub: "Package bus", hot: hotRole === "wire" },
  ];
}

/* ------------------------------------------------------------------------------------------------
 * Theme — crisp engineering-CAD palette (light / dark), tracked live from <html data-theme>.
 * ---------------------------------------------------------------------------------------------- */

type ThemeMode = "light" | "dark";

interface Shade {
  top: string;
  left: string;
  right: string;
}

interface Palette {
  bg: string;
  bgAccent: string;
  grid: string;
  guide: string;
  edge: string;
  edgeStrong: string;
  edgeMuted: string;
  accent: string;
  wire: string;
  wireAlt: string;
  wireDim: string;
  pattern: string;
  stripe: string;
  card: string;
  cardBorder: string;
  cardText: string;
  cardSub: string;
  roles: Record<string, Shade>;
  hot: Shade;
  muted: Shade;
}

const PALETTES: Record<ThemeMode, Palette> = {
  light: {
    bg: "#ffffff",
    bgAccent: "#f8fafd",
    grid: "#e3e6ea",
    guide: "#c4cad3",
    edge: "#64748b",
    edgeStrong: "#475569",
    edgeMuted: "#cbd2da",
    accent: "#1a73e8",
    wire: "#1a73e8",
    wireAlt: "#565c66",
    wireDim: "#d5dae0",
    pattern: "#64748b",
    stripe: "#1a73e8",
    card: "#ffffff",
    cardBorder: "#d5dae0",
    cardText: "#111827",
    cardSub: "#565c66",
    roles: {
      substrate: { top: "#f1f3f5", left: "#e3e6ea", right: "#d5dae0" },
      logic: { top: "#e8edf2", left: "#d5dde6", right: "#c2cdd8" },
      mxu: { top: "#dce8fc", left: "#b8d0f8", right: "#93b7f2" },
      sram: { top: "#ddf3ee", left: "#b5e4da", right: "#8fd2c4" },
      vpu: { top: "#e8e6fb", left: "#cfc9f6", right: "#b5acef" },
      memory: { top: "#e2e8f0", left: "#cbd5e1", right: "#94a3b8" },
      bridge: { top: "#e8e6fb", left: "#cfc9f6", right: "#b5acef" },
      wire: { top: "#eef2f7", left: "#d5dde6", right: "#b8c4d2" },
    },
    hot: { top: "#e8f0fe", left: "#c6dafc", right: "#8ab4f8" },
    muted: { top: "#f7f8fa", left: "#eef0f3", right: "#e4e7eb" },
  },
  dark: {
    bg: "#16181b",
    bgAccent: "#1a1d21",
    grid: "#2c3037",
    guide: "#3a3f47",
    edge: "#64748b",
    edgeStrong: "#94a3b8",
    edgeMuted: "#343a43",
    accent: "#8ab4f8",
    wire: "#8ab4f8",
    wireAlt: "#9aa3ae",
    wireDim: "#30353d",
    pattern: "#64748b",
    stripe: "#8ab4f8",
    card: "#1d2024",
    cardBorder: "#3a3f47",
    cardText: "#e6e8eb",
    cardSub: "#9aa3ae",
    roles: {
      substrate: { top: "#242830", left: "#1e2228", right: "#1a1d22" },
      logic: { top: "#2d333d", left: "#262b33", right: "#21252c" },
      mxu: { top: "#25334a", left: "#1f2b3f", right: "#1a2435" },
      sram: { top: "#223833", left: "#1c2f2b", right: "#182724" },
      vpu: { top: "#2c2a46", left: "#25233b", right: "#1f1d31" },
      memory: { top: "#2b323e", left: "#242a35", right: "#1e232c" },
      bridge: { top: "#2c2a46", left: "#25233b", right: "#1f1d31" },
      wire: { top: "#2a2f38", left: "#23272e", right: "#1e2127" },
    },
    hot: { top: "#1f3354", left: "#1a2b47", right: "#15233a" },
    muted: { top: "#1d2026", left: "#1a1c21", right: "#17191d" },
  },
};

const THERMAL_STOPS: Array<[number, string]> = [
  [0.0, "#3b82f6"],
  [0.4, "#10b981"],
  [0.7, "#f59e0b"],
  [1.0, "#dc2626"],
];

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function mixHex(a: string, b: string, t: number): string {
  const A = hexRgb(a);
  const B = hexRgb(b);
  const k = clamp01(t);
  return `#${A.map((v, i) => Math.round(v + (B[i] - v) * k).toString(16).padStart(2, "0")).join("")}`;
}

function thermalColor(h: number): string {
  const x = clamp01(h);
  for (let i = 1; i < THERMAL_STOPS.length; i++) {
    const [tb, cb] = THERMAL_STOPS[i];
    if (x <= tb) {
      const [ta, ca] = THERMAL_STOPS[i - 1];
      return mixHex(ca, cb, (x - ta) / (tb - ta));
    }
  }
  return THERMAL_STOPS[THERMAL_STOPS.length - 1][1];
}

function thermalShade(h: number, pal: Palette): Shade {
  const c = thermalColor(h);
  return { top: mixHex(c, pal.bg, 0.42), left: mixHex(c, pal.bg, 0.12), right: mixHex(c, "#000000", 0.14) };
}

const THERMAL_GRADIENT_CSS = `linear-gradient(90deg, ${THERMAL_STOPS.map(([t, c]) => `${c} ${Math.round(t * 100)}%`).join(", ")})`;

function readTheme(): ThemeMode {
  if (typeof document === "undefined") return "light";
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

/** Tracks `<html data-theme>` so toggling dark mode redraws the canvases immediately. */
function useThemeMode(): ThemeMode {
  const [mode, setMode] = useState<ThemeMode>(readTheme);
  useEffect(() => {
    const el = document.documentElement;
    const obs = new MutationObserver(() => setMode(readTheme()));
    obs.observe(el, { attributes: true, attributeFilter: ["data-theme"] });
    setMode(readTheme());
    return () => obs.disconnect();
  }, []);
  return mode;
}

function escapeXml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/* ------------------------------------------------------------------------------------------------
 * Smooth vector primitives (anti-aliased, devicePixelRatio-scaled canvas).
 * ---------------------------------------------------------------------------------------------- */

interface SP {
  sx: number;
  sy: number;
  depth: number;
}

type Proj = (x: number, y: number, z: number) => SP;

interface PrimStyle {
  shade: Shade;
  edge: string;
  lw: number;
  pat: string;
  stripe: string;
  alpha: number;
}

function tracePoly(ctx: CanvasRenderingContext2D, pts: Array<{ sx: number; sy: number }>) {
  ctx.beginPath();
  ctx.moveTo(pts[0].sx, pts[0].sy);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
  ctx.closePath();
}

function faceArea(pts: SP[]): number {
  return (pts[1].sx - pts[0].sx) * (pts[2].sy - pts[0].sy) - (pts[1].sy - pts[0].sy) * (pts[2].sx - pts[0].sx);
}

function strokeSeg(ctx: CanvasRenderingContext2D, a: SP, b: SP, col: string, lw: number, dash: number[] = []) {
  ctx.strokeStyle = col;
  ctx.lineWidth = lw;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(a.sx, a.sy);
  ctx.lineTo(b.sx, b.sy);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawTopPattern(ctx: CanvasRenderingContext2D, p: Prim, ez: number, project: Proj, s: PrimStyle) {
  const pat = p.pattern;
  if (!pat) return;
  const zTop = ez + p.h;
  const hw = (p.w ?? 0) / 2;
  const hd = (p.d ?? 0) / 2;
  const fine = 0.6;
  const line = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, col: string, lw = fine) => {
    strokeSeg(ctx, project(ax, ay, az), project(bx, by, bz), col, lw);
  };
  ctx.save();
  ctx.globalAlpha = s.alpha * 0.85;
  ctx.lineCap = "round";
  if (pat === "mxu") {
    for (let i = 1; i <= 3; i++) {
      const fx = p.x - hw + ((p.w ?? 0) * i) / 4;
      const fy = p.y - hd + ((p.d ?? 0) * i) / 4;
      line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, s.pat);
      line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, s.pat);
    }
  } else if (pat === "sram") {
    const cols = Math.max(4, Math.round((p.w ?? 0.5) * 5));
    for (let i = 1; i < cols; i++) {
      const fx = p.x - hw + ((p.w ?? 0) * i) / cols;
      line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, s.pat);
    }
    line(p.x - hw, p.y, zTop, p.x + hw, p.y, zTop, s.edge, 0.9);
  } else if (pat === "vpu") {
    for (let i = 1; i <= 5; i++) {
      const fy = p.y - hd + ((p.d ?? 0) * i) / 6;
      line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, s.pat);
    }
  } else if (pat === "hbm" || pat === "dram3d") {
    line(p.x, p.y - hd, zTop, p.x, p.y + hd, zTop, s.stripe, 0.8);
    line(p.x - hw, p.y, zTop, p.x + hw, p.y, zTop, s.pat);
  } else if (pat === "dimm") {
    for (let i = 1; i < 6; i++) {
      const fy = p.y - hd + ((p.d ?? 0) * i) / 6;
      line(p.x + hw, fy, ez + p.h * 0.22, p.x + hw, fy, ez + p.h * 0.88, s.pat);
    }
    line(p.x + hw, p.y - hd, ez + p.h * 0.2, p.x + hw, p.y + hd, ez + p.h * 0.2, s.stripe, 0.9);
  } else if (pat === "pcie_slot") {
    for (let i = 1; i < 10; i++) {
      if ((p.d ?? 0) > (p.w ?? 0)) {
        const fy = p.y - hd + ((p.d ?? 0) * i) / 10;
        line(p.x - hw, fy, zTop, p.x + hw, fy, zTop, s.stripe);
      } else {
        const fx = p.x - hw + ((p.w ?? 0) * i) / 10;
        line(fx, p.y - hd, zTop, fx, p.y + hd, zTop, s.stripe);
      }
    }
  } else if (pat === "switch") {
    line(p.x - hw * 0.8, p.y - hd * 0.8, zTop, p.x + hw * 0.8, p.y + hd * 0.8, zTop, s.edge, 0.9);
    line(p.x + hw * 0.8, p.y - hd * 0.8, zTop, p.x - hw * 0.8, p.y + hd * 0.8, zTop, s.edge, 0.9);
  } else if (pat === "wafer" && p.r) {
    for (const v of [-1.44, -0.72, 0.0, 0.72, 1.44]) {
      const span = Math.sqrt(Math.max(0, p.r * p.r - v * v)) * 0.94;
      line(v, -span, zTop, v, span, zTop, s.pat);
      line(-span, v, zTop, span, v, zTop, s.pat);
    }
  }
  ctx.restore();
}

/** Draws one solid primitive (box or cylinder) with shaded faces and hairline edges; returns its top polygon. */
function drawPrim(ctx: CanvasRenderingContext2D, p: Prim, ez: number, project: Proj, s: PrimStyle): SP[] {
  ctx.save();
  ctx.globalAlpha = s.alpha;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  let top: SP[];

  if (p.kind === "disc" && p.r) {
    const n = (p.sides ?? 24) >= 24 ? 72 : 20;
    const bot: SP[] = [];
    top = [];
    for (let i = 0; i < n; i++) {
      const ang = (i / n) * Math.PI * 2;
      let rad = p.r;
      if (p.notch && Math.sin(ang) > 0.92) rad = p.r * 0.93;
      const vx = p.x + Math.cos(ang) * rad;
      const vy = p.y + Math.sin(ang) * rad;
      bot.push(project(vx, vy, ez));
      top.push(project(vx, vy, ez + p.h));
    }
    const c = project(p.x, p.y, ez + p.h);
    const rx = Math.max(1, ...top.map((q) => Math.abs(q.sx - c.sx)));
    const vis: boolean[] = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const pts = [bot[i], bot[j], top[j], top[i]];
      vis.push(faceArea(pts) > 0);
      if (!vis[i]) continue;
      const t = clamp01(((pts[0].sx + pts[1].sx) / 2 - c.sx) / (2 * rx) + 0.5);
      const col = mixHex(s.shade.left, s.shade.right, t);
      tracePoly(ctx, pts);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }
    // Silhouette: lower rim + outer verticals
    ctx.strokeStyle = s.edge;
    ctx.lineWidth = s.lw;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      if (!vis[i]) continue;
      const j = (i + 1) % n;
      ctx.moveTo(bot[i].sx, bot[i].sy);
      ctx.lineTo(bot[j].sx, bot[j].sy);
      if (!vis[(i - 1 + n) % n]) {
        ctx.moveTo(bot[i].sx, bot[i].sy);
        ctx.lineTo(top[i].sx, top[i].sy);
      }
      if (!vis[j]) {
        ctx.moveTo(bot[j].sx, bot[j].sy);
        ctx.lineTo(top[j].sx, top[j].sy);
      }
    }
    ctx.stroke();
    tracePoly(ctx, top);
    ctx.fillStyle = s.shade.top;
    ctx.fill();
    ctx.stroke();
  } else {
    const hw = (p.w ?? 0.5) / 2;
    const hd = (p.d ?? 0.5) / 2;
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
    top = [4, 5, 6, 7].map((i) => c[i]);
    const tcx = top.reduce((a, q) => a + q.sx, 0) / 4;
    const faces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
      .map((idx) => idx.map((i) => c[i]))
      .filter((pts) => faceArea(pts) > 0)
      .map((pts) => ({ pts, depth: pts.reduce((a, q) => a + q.depth, 0) / 4 }))
      .sort((a, b) => a.depth - b.depth);
    ctx.strokeStyle = s.edge;
    ctx.lineWidth = s.lw;
    for (const f of faces) {
      const fcx = f.pts.reduce((a, q) => a + q.sx, 0) / 4;
      tracePoly(ctx, f.pts);
      ctx.fillStyle = fcx <= tcx ? s.shade.left : s.shade.right;
      ctx.fill();
      ctx.stroke();
    }
    // Stack-layer striations on HBM / DRAM side walls
    if (p.pattern === "hbm" || p.pattern === "dram3d") {
      ctx.save();
      ctx.globalAlpha = s.alpha * 0.55;
      for (const f of faces) {
        const [b0, b1, t1, t0] = f.pts;
        for (const k of [0.34, 0.67]) {
          const a = { sx: b0.sx + (t0.sx - b0.sx) * k, sy: b0.sy + (t0.sy - b0.sy) * k, depth: 0 };
          const b = { sx: b1.sx + (t1.sx - b1.sx) * k, sy: b1.sy + (t1.sy - b1.sy) * k, depth: 0 };
          strokeSeg(ctx, a, b, s.stripe, 0.6);
        }
      }
      ctx.restore();
    }
    ctx.strokeStyle = s.edge;
    ctx.lineWidth = s.lw;
    tracePoly(ctx, top);
    ctx.fillStyle = s.shade.top;
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();
  drawTopPattern(ctx, p, ez, project, s);
  return top;
}

function drawDotGrid(ctx: CanvasRenderingContext2D, W: number, H: number, pitch: number, col: string) {
  ctx.fillStyle = col;
  const off = pitch / 2;
  for (let y = off; y < H; y += pitch) for (let x = off; x < W; x += pitch) ctx.fillRect(x - 0.5, y - 0.5, 1, 1);
}

/* ------------------------------------------------------------------------------------------------
 * Chrome class helpers — 1px hairline trace-viewer controls.
 * ---------------------------------------------------------------------------------------------- */

const UI_CHIP =
  "rounded border border-[var(--rule,#d5dae0)] bg-[var(--shell,#ffffff)] px-2 py-[3px] font-mono text-[11px] leading-4 text-[var(--ink,#111827)]";
const UI_SEG = "inline-flex gap-px rounded border border-[var(--rule,#d5dae0)] bg-[var(--shell,#ffffff)] p-px";

function segBtnClass(active: boolean): string {
  return `rounded-[3px] px-2 py-[2px] font-mono text-[11px] leading-4 uppercase tracking-wide transition-colors ${
    active
      ? "bg-[var(--ink,#111827)] text-[var(--bg,#ffffff)]"
      : "text-[var(--ink-2,#565c66)] hover:bg-[var(--accent-soft,#e8f0fe)] hover:text-[var(--ink,#111827)]"
  }`;
}

function toggleBtnClass(active: boolean): string {
  return `rounded border px-2 py-[3px] font-mono text-[11px] leading-4 uppercase tracking-wide transition-colors ${
    active
      ? "border-[var(--accent,#1a73e8)] bg-[var(--accent-soft,#e8f0fe)] text-[var(--accent,#1a73e8)]"
      : "border-[var(--rule,#d5dae0)] bg-[var(--shell,#ffffff)] text-[var(--ink-2,#565c66)] hover:border-[var(--rule-strong,#94a3b8)] hover:text-[var(--ink,#111827)]"
  }`;
}

/* ------------------------------------------------------------------------------------------------
 * HardwareStage3D
 * ---------------------------------------------------------------------------------------------- */

export function HardwareStage3D({ lens, result, selectedRole, onHoverRole }: HardwareStage3DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const paneRef = useRef<HTMLDivElement | null>(null);
  const mode = useThemeMode();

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
    () => compileHardware(activeArch, activeTopo, detected.stackCount, detected.floorplan, detected.blockTemps, detected.ambientTemp, detected.limitTemp, detected.chips),
    [activeArch, activeTopo, detected.stackCount, detected.floorplan, detected.blockTemps, detected.ambientTemp, detected.limitTemp, detected.chips],
  );

  const callouts = useMemo(
    () => buildCallouts(activeArch, activeTopo, result, hotRole, detected.chips),
    [activeArch, activeTopo, result, hotRole, detected.chips],
  );

  // Persistent mutable camera, lens-transition, & interaction state
  const stateRef = useRef({
    cam: { ...LENS_VIEWS[lens] },
    target: { ...LENS_VIEWS[lens] },
    lens,
    prevLens: lens,
    lensBlend: 1,
    dragging: false,
    lastX: 0,
    lastY: 0,
    t: 0,
    hitPolys: [] as Array<{ role: string; pts: Array<{ sx: number; sy: number }> }>,
  });

  // Glide camera & cross-fade colors smoothly whenever lens or exploded toggles
  useEffect(() => {
    const st = stateRef.current;
    const v = LENS_VIEWS[lens];
    st.target = { yaw: v.yaw, pitch: v.pitch, zoom: v.zoom, explode: exploded ? 1.0 : v.explode };
    if (st.lens !== lens) {
      st.prevLens = st.lens;
      st.lens = lens;
      st.lensBlend = 0;
    }
  }, [lens, exploded]);

  // Render loop
  useEffect(() => {
    const canvas = canvasRef.current;
    const svg = svgRef.current;
    if (!canvas || !svg) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;
    const pal = PALETTES[mode];

    // Backing store is sized in device pixels; all drawing happens in CSS pixels via setTransform(dpr).
    let W = 1;
    let H = 1;
    let dpr = 1;
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      dpr = Math.max(1, window.devicePixelRatio || 1);
      W = Math.max(1, r.width);
      H = Math.max(1, r.height);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    };
    resize();
    window.addEventListener("resize", resize);
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    ro?.observe(canvas);

    const project: Proj = (x, y, z) => {
      const { yaw, pitch, zoom } = stateRef.current.cam;
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const rx = x * cy - y * sy;
      const ry = x * sy + y * cy;
      const ry2 = ry * sp - z * cp;
      const rz2 = ry * cp + z * sp;
      const s = Math.min(W, H) * 0.165 * zoom;
      return { sx: W * 0.5 + rx * s, sy: H * 0.54 + ry2 * s, depth: rz2 };
    };

    const matchesLayer = (role: string) => {
      if (layer === "all") return true;
      if (layer === "sub") return role === "substrate" || role === "bridge";
      if (layer === "logic") return role === "logic" || role === "mxu" || role === "vpu" || role === "bridge";
      if (layer === "mem") return role === "memory" || role === "sram";
      return true;
    };

    const styleForLens = (p: Prim, targetLens: StageLens): PrimStyle => {
      const pulse = 0.5 + 0.5 * Math.sin(stateRef.current.t * 3.8);
      const hotShade: Shade = { ...pal.hot, top: mixHex(pal.hot.top, pal.accent, 0.06 + pulse * 0.12) };
      const normal: PrimStyle = { shade: pal.roles[p.role] ?? pal.roles.logic, edge: pal.edge, lw: 1, pat: pal.pattern, stripe: pal.stripe, alpha: 1 };
      const muted: PrimStyle = { shade: pal.muted, edge: pal.edgeMuted, lw: 1, pat: pal.edgeMuted, stripe: pal.edgeMuted, alpha: 1 };
      const hot: PrimStyle = { shade: hotShade, edge: pal.accent, lw: 1.25, pat: pal.accent, stripe: pal.accent, alpha: 1 };

      if (hoverRole) {
        return p.role === hoverRole ? hot : { ...normal, edge: pal.edgeMuted, alpha: 0.38 };
      }
      if (targetLens === "thermal") {
        const ink = mixHex(thermalColor(p.heat), "#000000", 0.3);
        const hotSpot = p.heat > 0.72;
        return { shade: thermalShade(p.heat, pal), edge: hotSpot ? pal.edgeStrong : pal.edge, lw: hotSpot ? 1.2 : 1, pat: ink, stripe: ink, alpha: 1 };
      }
      if (targetLens === "energy") {
        if (p.role === hotRole || p.role === "mxu") return hot;
        return p.role === "memory" || p.role === "sram" ? normal : muted;
      }
      if (targetLens === "memory") {
        return p.role === "memory" || p.role === "sram" ? { ...normal, edge: pal.edgeStrong } : muted;
      }
      if (targetLens === "floorplan") {
        const hi = p.role === "mxu" || p.role === "sram" || p.role === "memory";
        return { ...normal, edge: hi ? pal.edgeStrong : pal.edge };
      }
      return p.role === hotRole ? hot : normal;
    };

    const styleForPrim = (p: Prim): PrimStyle => {
      const st = stateRef.current;
      const cur = styleForLens(p, st.lens);
      if (st.lensBlend >= 0.999 || st.prevLens === st.lens) return cur;
      const prev = styleForLens(p, st.prevLens);
      const t = 1 - Math.pow(1 - st.lensBlend, 3); // cubic ease-out
      return {
        shade: {
          top: mixHex(prev.shade.top, cur.shade.top, t),
          left: mixHex(prev.shade.left, cur.shade.left, t),
          right: mixHex(prev.shade.right, cur.shade.right, t),
        },
        edge: mixHex(prev.edge, cur.edge, t),
        lw: prev.lw + (cur.lw - prev.lw) * t,
        pat: mixHex(prev.pat, cur.pat, t),
        stripe: mixHex(prev.stripe, cur.stripe, t),
        alpha: prev.alpha + (cur.alpha - prev.alpha) * t,
      };
    };

    let rafId = 0;
    const render = () => {
      const st = stateRef.current;
      st.t += 0.016;
      if (st.lensBlend < 1) st.lensBlend = Math.min(1, st.lensBlend + 0.055);
      const k = 0.14;
      st.cam.yaw += (st.target.yaw - st.cam.yaw) * k;
      st.cam.pitch += (st.target.pitch - st.cam.pitch) * k;
      st.cam.zoom += (st.target.zoom - st.cam.zoom) * k;
      st.cam.explode += (st.target.explode - st.cam.explode) * k;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, W, H);
      drawDotGrid(ctx, W, H, 16, pal.grid);

      const ex = st.cam.explode;
      const exStep = ex * 0.24;

      if (ex > 0.12 && layer === "all") {
        for (const [gx, gy, z0, z1] of compiled.guides) {
          strokeSeg(ctx, project(gx, gy, z0 - exStep), project(gx, gy, z1 + exStep * 4.8), pal.guide, 1, [3, 3]);
        }
      }

      const visible = compiled.prims.filter((p) => !(p.revealOnExplode && ex < 0.18) && matchesLayer(p.role));
      const sorted = visible.map((p) => {
        const ez = p.z + p.tier * exStep;
        const center = project(p.x, p.y, ez + p.h * 0.5);
        return { p, ez, depth: center.depth, zKey: Math.round((ez + p.h * 0.3) * 80) };
      }).sort((a, b) => (a.zKey - b.zKey) || (a.depth - b.depth));

      st.hitPolys = [];
      for (const { p, ez } of sorted) {
        const top = drawPrim(ctx, p, ez, project, styleForPrim(p));
        st.hitPolys.push({ role: p.role, pts: top });
      }

      // Interconnect wires — smooth anti-aliased polylines
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (const w of compiled.wires) {
        if (w.revealOnExplode && ex < 0.04) continue;
        if (layer !== "all") {
          if (layer === "mem" && w.role !== "memory" && w.role !== "wire") continue;
          if (layer === "sub" && w.role !== "bridge") continue;
          if (layer === "logic" && w.role !== "bridge" && w.role !== "wire") continue;
        }
        const pts = w.pts.map((pt, idx) => {
          const t = w.pts.length > 1 ? idx / (w.pts.length - 1) : 0;
          const tier = w.tierEnd != null ? w.tier + (w.tierEnd - w.tier) * t : w.tier;
          return project(pt[0], pt[1], pt[2] + tier * exStep);
        });
        if (pts.length < 2) continue;
        const wireFocus = hoverRole === w.role || (hoverRole === "wire" && (w.role === "wire" || w.role === "bridge"));
        const wireDim = Boolean(hoverRole && !wireFocus);
        const wCol = wireDim ? pal.wireDim : (w.dashed ? pal.wireAlt : pal.wire);
        ctx.strokeStyle = wCol;
        ctx.lineWidth = wireFocus ? 1.75 : w.dashed ? 1 : 1.25;
        ctx.setLineDash(w.dashed ? [3, 3] : []);
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();
        ctx.setLineDash([]);

        if (w.pulse && !wireDim) {
          const segs = pts.length - 1;
          const u = ((st.t * (wireFocus ? 1.2 : 0.75)) % 1) * segs;
          const si = Math.min(segs - 1, Math.floor(u));
          const f = u - si;
          const px = pts[si].sx + (pts[si + 1].sx - pts[si].sx) * f;
          const py = pts[si].sy + (pts[si + 1].sy - pts[si].sy) * f;
          ctx.beginPath();
          ctx.arc(px, py, wireFocus ? 2.6 : 1.9, 0, Math.PI * 2);
          ctx.fillStyle = wCol;
          ctx.fill();
          ctx.lineWidth = 1;
          ctx.strokeStyle = pal.bg;
          ctx.stroke();
        }
      }

      // SVG focus callouts (CSS-pixel space matches canvas drawing space)
      const shown = showAllLabels
        ? callouts
        : hoverRole
          ? callouts.filter((c) => c.role === hoverRole)
          : callouts.filter((c) => c.hot).slice(0, 1);

      let html = "";
      for (const c of shown) {
        if (!matchesLayer(c.role) && c.role !== "wire") continue;
        const p = project(c.anchor[0], c.anchor[1], c.anchor[2] + c.tier * exStep);
        const x1 = p.sx, y1 = p.sy;
        const isHot = hoverRole ? c.role === hoverRole : c.hot;
        const lead = isHot ? pal.accent : pal.edge;
        const boxW = Math.min(W - 20, Math.max(c.label.length * 6.6, c.sub.length * 5.9) + 20);
        const boxH = 36;
        const rawX2 = x1 + c.dx;
        const rawBx = rawX2 < x1 ? rawX2 - boxW : rawX2;
        const bx = Math.max(10, Math.min(W - boxW - 10, rawBx));
        const by = Math.max(44, Math.min(H - 48 - boxH, y1 + c.dy - boxH / 2));
        const x2 = bx + boxW / 2 < x1 ? bx + boxW : bx;
        const y2 = by + boxH / 2;
        html += `<g>
          <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${lead}" stroke-width="1" />
          <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="2.75" fill="${lead}" stroke="${pal.bg}" stroke-width="1.5" />
          <rect x="${(bx + 0.5).toFixed(1)}" y="${(by + 0.5).toFixed(1)}" width="${boxW.toFixed(1)}" height="${boxH}" rx="4" fill="${pal.card}" stroke="${isHot ? pal.accent : pal.cardBorder}" stroke-width="1" />
          ${isHot ? `<rect x="${(bx + 0.5).toFixed(1)}" y="${(by + 0.5).toFixed(1)}" width="2" height="${boxH}" rx="1" fill="${pal.accent}" />` : ""}
          <text x="${(bx + 9).toFixed(1)}" y="${(by + 15).toFixed(1)}" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" font-weight="600" fill="${isHot ? pal.accent : pal.cardText}">${escapeXml(c.label)}</text>
          <text x="${(bx + 9).toFixed(1)}" y="${(by + 28).toFixed(1)}" font-family="Inter, -apple-system, sans-serif" font-size="10" fill="${pal.cardSub}">${escapeXml(c.sub)}</text>
        </g>`;
      }
      svg.innerHTML = html;

      rafId = requestAnimationFrame(render);
    };
    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      ro?.disconnect();
    };
  }, [compiled, callouts, layer, hoverRole, hotRole, showAllLabels, mode]);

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
    // Hit polygons are stored in CSS pixels (same space as drawing).
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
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

  const resultKey = result?.cache_key ?? "";
  const headline = result?.headline;
  const specSummary = useMemo(() => [
    headline?.die_area_mm2 ? `${Math.round(headline.die_area_mm2)} mm²` : null,
    headline?.power_w ? `${headline.power_w.toFixed(1)} W` : null,
    headline?.peak_temp_c ? `${headline.peak_temp_c.toFixed(1)} °C` : null,
  ].filter(Boolean).join(" · "), [headline?.die_area_mm2, headline?.power_w, headline?.peak_temp_c]);

  const topBound = result?.binding_chain?.[0];

  return (
    <div className="h-full w-full overflow-hidden bg-[var(--bg,#ffffff)]">
      <div
        ref={paneRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerLeave}
        className="relative h-full w-full cursor-grab select-none overflow-hidden bg-[var(--bg,#ffffff)] active:cursor-grabbing"
      >
        <canvas ref={canvasRef} className="block h-full w-full" />
        <svg ref={svgRef} className="pointer-events-none absolute inset-0 h-full w-full overflow-visible" />

        {/* Top HUD — keyed to result identity to avoid stale display */}
        <div key={`hud-${resultKey}`} className="pointer-events-none absolute top-2.5 right-2.5 left-2.5 flex flex-wrap items-start justify-between gap-2">
          <div className="flex flex-col gap-1">
            <div className={`${UI_CHIP} font-medium tracking-wide`}>
              {activeArch === "rack" ? rackCaption(detected.chips) : detected.archLabel}
              {activeArch === "rack" ? ` · ${activeTopo === "torus2d" ? "2D TORUS" : activeTopo === "ring" ? "RING" : "NVSWITCH"}` : ""}
            </div>
            {lens === "thermal" && !hoverRole && (
              <div className={`${UI_CHIP} flex items-center gap-1.5 text-[10px] text-[var(--ink-2,#565c66)]`}>
                <span>{Math.round(detected.ambientTemp)}°C</span>
                <span className="inline-block h-1.5 w-20 rounded-sm" style={{ background: THERMAL_GRADIENT_CSS }} />
                <span>{Math.round(detected.limitTemp)}°C</span>
              </div>
            )}
          </div>
          {topBound && (
            <div className={`${UI_CHIP} text-[var(--ink-2,#565c66)]`}>
              BOUND <span className="text-[var(--rule-strong,#94a3b8)]">/</span>{" "}
              <strong className="font-semibold text-[var(--accent,#1a73e8)]">{topBound.label.toUpperCase()} {topBound.share_pct.toFixed(1)}%</strong>
            </div>
          )}
        </div>

        {/* Bottom controls */}
        <div className="pointer-events-none absolute right-2.5 bottom-2.5 left-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className={`pointer-events-auto ${UI_SEG}`}>
            {(["all", "sub", "logic", "mem"] as LayerFilter[]).map((id) => (
              <button key={id} type="button" onClick={() => setLayer(id)} className={segBtnClass(layer === id)}>
                {id}
              </button>
            ))}
          </div>

          <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
            {detected.chips > 1 && (
              <div className={UI_SEG}>
                {(["package", "rack"] as const).map((sc) => (
                  <button key={sc} type="button" onClick={() => setScope(sc)} className={segBtnClass(scope === sc)}>
                    {sc === "package" ? "Package" : `${detected.chips}× Tray`}
                  </button>
                ))}
              </div>
            )}
            {activeArch === "rack" && (
              <div className={UI_SEG}>
                {(["torus2d", "ring", "nvswitch"] as FabricTopo[]).map((t) => (
                  <button key={t} type="button" onClick={() => setTopoOverride(t)} className={segBtnClass(activeTopo === t)}>
                    {t === "torus2d" ? "2D Torus" : t === "ring" ? "Ring" : "NVSwitch"}
                  </button>
                ))}
              </div>
            )}
            <button type="button" onClick={() => setExploded((v) => !v)} className={toggleBtnClass(exploded)}>
              Explode
            </button>
            <button type="button" onClick={() => setShowAllLabels((v) => !v)} className={toggleBtnClass(showAllLabels)}>
              {showAllLabels ? "Labels: All" : "Labels: Focus"}
            </button>
            {specSummary && (
              <div key={`spec-${resultKey}`} className={`hidden text-[var(--ink-2,#565c66)] sm:block ${UI_CHIP}`}>
                {specSummary}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export { archClassFromName } from "../archClassifier";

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
  const mode = useThemeMode();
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
    const pal = PALETTES[mode];

    const draw = () => {
      const r = canvas.getBoundingClientRect();
      const W = r.width > 0 ? r.width : tall ? 260 : 180;
      const H = r.height > 0 ? r.height : tall ? 200 : 104;
      const dpr = Math.max(1, window.devicePixelRatio || 1);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.imageSmoothingEnabled = true;

      ctx.fillStyle = accent ? pal.bgAccent : pal.bg;
      ctx.fillRect(0, 0, W, H);
      drawDotGrid(ctx, W, H, 12, pal.grid);

      const view = LENS_VIEWS[lens];
      const exStep = (exploded ? 0.95 : view.explode * 0.65) * 0.22;
      const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
      const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
      const scale = Math.min(W, H) * (arch === "wafer" ? 0.195 : 0.24);
      const project: Proj = (x, y, z) => {
        const rx = x * cy - y * sy;
        const ry = x * sy + y * cy;
        return { sx: W * 0.5 + rx * scale, sy: H * 0.54 + (ry * sp - z * cp) * scale, depth: ry * cp + z * sp };
      };

      const visible = compiled.prims.filter((p) => !(p.revealOnExplode && !exploded));
      const sorted = visible.map((p) => {
        const ez = p.z + p.tier * exStep;
        const center = project(p.x, p.y, ez + p.h * 0.5);
        return { p, ez, depth: center.depth, zKey: Math.round((ez + p.h * 0.3) * 80) };
      }).sort((a, b) => (a.zKey - b.zKey) || (a.depth - b.depth));

      for (const { p, ez } of sorted) {
        let style: PrimStyle;
        if (lens === "thermal") {
          const ink = mixHex(thermalColor(p.heat), "#000000", 0.3);
          style = { shade: thermalShade(p.heat, pal), edge: p.heat > 0.65 ? pal.edgeStrong : pal.edge, lw: 0.75, pat: ink, stripe: ink, alpha: 1 };
        } else {
          const hi = lens === "memory"
            ? (p.role === "memory" || p.role === "sram")
            : (p.role === "mxu" || (arch === "wafer" && p.role === "sram") || (arch === "dram3d" && p.role === "memory"));
          style = hi && accent
            ? { shade: pal.hot, edge: pal.accent, lw: 0.9, pat: pal.accent, stripe: pal.accent, alpha: 1 }
            : { shade: pal.roles[p.role] ?? pal.roles.logic, edge: hi ? pal.edgeStrong : pal.edge, lw: 0.75, pat: pal.pattern, stripe: pal.stripe, alpha: 1 };
        }
        drawPrim(ctx, p, ez, project, style);
      }
    };

    draw();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw()) : null;
    ro?.observe(canvas);
    return () => ro?.disconnect();
  }, [compiled, arch, accent, lens, exploded, tall, mode]);

  return (
    <canvas
      ref={canvasRef}
      className={
        tall
          ? "block h-[200px] w-full rounded border border-[var(--rule,#d5dae0)] bg-[var(--bg,#ffffff)]"
          : "block h-[104px] w-full rounded border border-[var(--rule,#d5dae0)] bg-[var(--bg,#ffffff)]"
      }
    />
  );
}
