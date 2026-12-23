import * as THREE from "three";
import { C, box, mat } from "../stage";
import { heat } from "./package";
import type { Kind, Plan, Rect, Side } from "./floorplan";
import type { Label3D, Scene } from "../types";

export const NAMES: Record<Kind, string> = { int8: "Matrix arrays, int8", bf16: "Matrix arrays, bf16", vpu: "Vector units", local: "Local SRAM", sram: "Shared SRAM", ctrl: "HBM controllers" };
export const COLOURS: Record<Kind, number> = { int8: 0x3d6fc8, bf16: 0x6f9be8, vpu: C.vector, local: 0x3f9a7c, sram: 0x86c7ad, ctrl: C.ctrl };
export interface Bus { wires: number; pitchMm: number; lengthMm: number; layer: string }
export interface DieOpts { colour: "block" | "power" | "busy"; bus: boolean; values: Record<Kind, number>; max: number; arrayRows: number; arrayCols: number; banks: number; sfuShare: number; macros: number; stacks: Array<{ side: Side; outline: [number, number]; at: number }>; phyMm: number; facts: Record<Kind, Array<[string, string]>> }

/** Instances of a box over rectangles given by their corner; x is east, y is south, both from the die's centre. */
function tiles(rects: Array<{ x: number; y: number; w: number; h: number }>, y: number, t: number, m: THREE.Material, info?: unknown) {
  const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), m, rects.length), M = new THREE.Matrix4(), Q = new THREE.Quaternion();
  rects.forEach((r, i) => im.setMatrixAt(i, M.compose(new THREE.Vector3(r.x + r.w / 2, y + t / 2, r.y + r.h / 2), Q, new THREE.Vector3(Math.max(r.w, 1e-4), t, Math.max(r.h, 1e-4)))));
  im.receiveShadow = true; im.castShadow = rects.length < 2000; im.frustumCulled = false; if (info) im.userData.info = info; return im;
}
/** A rectangle cut into nx x ny pieces with a gap, `gap` as a share of a piece. */
const cut = (r: { x: number; y: number; w: number; h: number }, nx: number, ny: number, gap: number, gapY = gap) => Array.from({ length: nx * ny }, (_, i) => ({ x: r.x + ((i % nx) + gap / 2) * (r.w / nx), y: r.y + (Math.floor(i / nx) + gapY / 2) * (r.h / ny), w: (r.w / nx) * (1 - gap), h: (r.h / ny) * (1 - gapY) }));
/** Columns and rows for n equal parts, as square as an exact fit allows. */
const grid = (n: number, w: number, h: number) => { let best = 1, off = Infinity; for (let nx = 1; nx <= n; nx++) if (n % nx === 0) { const q = Math.abs(Math.log((w / nx) / (h / (n / nx)))); if (q < off) { off = q; best = nx; } } return [best, Math.max(1, n / best)] as const; };

/** Which way the bus runs, as strips side by side at their true width. */
export function busStrips(p: Plan, b: Bus) {
  const sides = p.ctrlSides.filter((s) => s === "north" || s === "south"), use = sides.length ? sides : p.ctrlSides, n = p.tiles.length, w = (b.wires / n) * b.pitchMm;
  const near = (s: Side) => p.tiles.filter((t) => use.length < 2 || (s === "north" ? t.y + t.h / 2 <= 1e-6 : t.y + t.h / 2 > -1e-6));
  return use.flatMap((s) => { const own = [...near(s)].sort((a, z) => a.x - z.x || a.y - z.y), total = own.length * w, across = s === "east" || s === "west"; return own.map((t, i) => { const u = -total / 2 + i * w, far = across ? t.x + t.w / 2 : t.y + t.h / 2, e = p.side / 2, from = s === "north" || s === "west" ? -e : far, len = s === "north" || s === "west" ? far + e : e - far; return across ? { x: from, y: u, w: len, h: w } : { x: u, y: from, w, h: len }; }); });
}

export function buildDie(p: Plan, b: Bus | null, o: DieOpts): Scene {
  const g = new THREE.Group(), S = p.side, T = 0.775, top = T, th = S * 0.006, by = (k: Kind) => p.rects.filter((r) => r.key === k), centre = (r: Rect, y = top + th * 2): [number, number, number] => [r.x + r.w / 2, y, r.y + r.h / 2];
  const paint = (k: Kind, shade = 1) => mat(o.colour === "block" ? new THREE.Color(COLOURS[k]).multiplyScalar(shade).getHex() : heat(o.values[k] / (o.max || 1)), { rough: 0.55 }), info = (k: Kind) => ({ title: NAMES[k], rows: o.facts[k], ...(k === "int8" || k === "bf16" ? { go: "array" } : k === "local" || k === "sram" ? { go: "sram" } : {}) });
  g.add(box(S, T, S, mat(C.silicon, { metal: 0.3, rough: 0.5 }), 0, 0, 0, { title: "Logic die", rows: [["Side", `${S.toFixed(2)} mm`], ["Area", `${p.blocks.die.toFixed(0)} mm²`], ["Thickness", "0.775 mm (assumed)"]] }));
  g.add(tiles(by("int8").flatMap((r) => cut(r, Math.max(1, o.arrayCols / 8), Math.max(1, o.arrayRows / 8), 0.08)), top, th, paint("int8"), info("int8")));
  g.add(tiles(by("bf16").flatMap((r) => cut(r, Math.max(1, o.arrayRows / 8), Math.max(1, o.arrayCols / 16), 0.05)), top, th, paint("bf16"), info("bf16")));
  g.add(tiles(by("ctrl"), top, th, paint("ctrl"), info("ctrl")));
  const banks = by("vpu").flatMap((r) => { const [nx, ny] = grid(o.banks, r.w, r.h); return cut(r, nx, ny, 0.06).slice(0, Math.max(o.banks, 1)); });
  g.add(tiles(banks, top, th, paint("vpu"), info("vpu")));
  if (o.sfuShare && o.colour === "block") g.add(tiles(banks.map((r) => ({ x: r.x, y: r.y, w: r.w, h: r.h * o.sfuShare })), top + th, th * 0.35, mat(0x4e3fa0), { title: "Special-function units", rows: [["In each bank", "reciprocal and reciprocal square root"], ["Share of the bank", `${(100 * o.sfuShare).toFixed(1)}%`]] }));
  const each = o.macros / (p.blocks.local + p.blocks.sram || 1);
  for (const k of ["local", "sram"] as const) g.add(tiles(by(k).flatMap((r) => { const [nx, ny] = grid(Math.max(1, Math.round(each * r.w * r.h)), r.w, r.h); return cut(r, nx, ny, 0.12); }), top, th, paint(k), info(k)));
  const labels: Label3D[] = [], last = p.tiles.length - 1, pick = (k: Kind, a: number) => p.rects.find((r) => r.key === k && r.array === a), sub = (k: Kind) => (o.colour === "block" ? `${({ int8: p.blocks.mxu * p.blocks.int8Share, bf16: p.blocks.mxu * (1 - p.blocks.int8Share), vpu: p.blocks.vpu, local: p.blocks.local, sram: p.blocks.sram, ctrl: p.blocks.ctrl })[k].toFixed(0)} mm²` : o.colour === "power" ? `${o.values[k].toFixed(0)} mW/mm²` : `${(100 * o.values[k]).toFixed(0)}% busy`), x0 = Math.min(...p.tiles.map((t) => t.x)), west = p.tiles.findIndex((t) => t.x <= x0 + 1e-6), east = p.tiles.reduce((i, t, j) => (t.x > p.tiles[i].x + 1e-6 ? j : i), 0);
  const add = (k: Kind, a: number, dx: number, dy: number) => { const r = pick(k, a); if (r) labels.push({ title: NAMES[k], sub: sub(k), at: centre(r), dx, dy }); };
  add("bf16", west, -210, 40); add("vpu", west, -150, 80); const second = p.tiles.findIndex((t, i) => i > east && t.x > x0 + 1e-6), side = second < 0 ? last : second; add("int8", side, 60, -40); add("local", side, 60, 10); add("sram", side, 160, 60);
  // HBM outlines beside the die, and the length of die edge each stack's lanes need
  for (const s of o.stacks) {
    const ns = s.side === "north" || s.side === "south", sg = s.side === "north" || s.side === "west" ? -1 : 1, [long, deep] = s.outline, off = sg * (S / 2 + 0.6 + deep / 2);
    g.add(box(ns ? long : deep, 0.72, ns ? deep : long, mat(C.hbm, { alpha: 0.5 }), ns ? s.at : off, 0, ns ? off : s.at, { title: "HBM stack", rows: [["Outline", `${long} × ${deep} mm`], ["Die edge its wires need", `${o.phyMm.toFixed(2)} mm`]], go: "package" }));
    const e = sg * (S / 2 - 0.12); g.add(box(ns ? o.phyMm : 0.24, th * 2.4, ns ? 0.24 : o.phyMm, mat(C.copper, { metal: 0.5 }), ns ? s.at : e, top, ns ? e : s.at, { title: "HBM wires leaving the die", rows: [["Edge needed", `${o.phyMm.toFixed(2)} mm`]] }));
  }
  const c = p.rects.find((r) => r.key === "ctrl"); if (c) labels.push({ title: NAMES.ctrl, sub: sub("ctrl"), at: [c.x + c.w * 0.86, top + th, c.y + c.h / 2], dx: 90, dy: -50 });
  if (o.stacks[0]) { const s = o.stacks[0], ns = s.side === "north" || s.side === "south", sg = s.side === "north" || s.side === "west" ? -1 : 1, off = sg * (S / 2 + 6); labels.push({ title: "HBM", sub: `${o.stacks.length} beside this die`, at: ns ? [s.at - 3, 0.8, off] : [off, 0.8, s.at], dx: -70, dy: -30 }); }
  if (o.bus && b) {
    const strips = busStrips(p, b), y = top + th * 3, E = S / 2, inside: typeof strips = [], out: typeof strips = [];
    for (const r of strips) { const x0 = Math.max(r.x, -E), x1 = Math.min(r.x + r.w, E), y0 = Math.max(r.y, -E), y1 = Math.min(r.y + r.h, E); if (x1 > x0 && y1 > y0) inside.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 }); if (r.x < -E) out.push({ ...r, w: Math.min(r.w, -E - r.x) }); if (r.x + r.w > E) { const a = Math.max(r.x, E); out.push({ ...r, x: a, w: r.x + r.w - a }); } if (r.y < -E) out.push({ ...r, h: Math.min(r.h, -E - r.y) }); if (r.y + r.h > E && r.h < r.w) { const a = Math.max(r.y, E); out.push({ ...r, y: a, h: r.y + r.h - a }); } }
    const lines = (rs: typeof strips) => rs.flatMap((r) => (r.h >= r.w || strips[0].h > strips[0].w ? cut(r, Math.max(1, Math.round(r.w / 0.32)), 1, 0.45, 0) : cut(r, 1, Math.max(1, Math.round(r.h / 0.32)), 0, 0.45)));
    const row: Array<[string, string]> = [["Wires", b.wires.toLocaleString("en-US")], ["Pitch", `${(b.pitchMm * 1000).toFixed(1)} µm on ${b.layer}`], ["Side by side", `${(b.wires * b.pitchMm).toFixed(1)} mm`], ["Drawn", `1 line for ${Math.round(0.32 / b.pitchMm)} wires`]];
    g.add(tiles(lines(inside), y, 0.05, mat(C.copper, { metal: 0.55, rough: 0.4 }), { title: "Bus from the HBM controllers", rows: row }));
    if (out.length) g.add(tiles(lines(out), y, 0.05, mat(0xc0392b, { rough: 0.6 }), { title: "Bus wires that do not fit", rows: row }));
    const f = out[out.length - 1] ?? inside[inside.length - 1]; labels.push({ title: "Bus", sub: `${b.wires.toLocaleString("en-US")} wires, ${(b.wires * b.pitchMm).toFixed(0)} mm side by side`, at: [f.x + f.w / 2, y, f.y + f.h * 0.4], dx: 60, dy: -10 });
  }
  const has = (s: Side) => o.stacks.some((x) => x.side === s), cz = ((has("south") ? 6 : 0) - (has("north") ? 6 : 0)) * 0.7, cxx = ((has("east") ? 6 : 0) - (has("west") ? 6 : 0)) * 0.7;
  return { group: g, labels, view: { target: [cxx, 0, cz + S * 0.03], dist: S * 2.7, az: 0, el: 74, span: S * 0.95 } };
}
