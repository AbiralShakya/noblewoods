/** Block areas, powers and places of the logic die, in millimetres from its centre. No drawing here: the heat step and the tests use it too. */
import type { Ctx } from "../types";
import { chip } from "./chip";

export type Kind = "int8" | "bf16" | "vpu" | "local" | "sram" | "ctrl";
/** x and y are the block's corner nearest the west and north edges. */
export interface Rect { key: Kind; array: number; x: number; y: number; w: number; h: number }
export interface Blocks { die: number; used: number; mxu: number; vpu: number; local: number; sram: number; ctrl: number; int8Share: number }
export interface Plan { side: number; rects: Rect[]; tiles: Array<{ x: number; y: number; w: number; h: number }>; ctrlSides: Side[]; blocks: Blocks }
export type Side = "north" | "south" | "east" | "west";
export const SIDES: Side[] = ["north", "south", "east", "west"];

export function areas(ctx: Ctx): Blocks | null {
  const g = ctx.run?.geometry, d = g?.dies.find((x) => x.role === "logic"); if (!g || !d) return null;
  const cap = (n: string) => ctx.run!.levels.find((l) => l.name === n)?.capacity_bytes ?? 0, l = cap("local"), s = cap("sram"), sram = d.sram_mm2 ?? 0, share = l + s ? l / (l + s) : 0, sh = chip(ctx).shape.join("x"), a = ctx.all.die?.arrays ?? {};
  return { die: d.area_mm2, used: d.used_mm2 ?? 0, mxu: g.mxu_mm2 ?? 0, vpu: g.vpu_mm2 ?? 0, local: sram * share, sram: sram * (1 - share), ctrl: d.controller_mm2 ?? 0, int8Share: (a[sh] ?? a["64x64"])?.int8_share ?? 0.2 };
}

/** The die cut into controller strips and one tile per array. Areas are the engine's; the arrangement is ours. */
export function floorplan(b: Blocks, arrays: number, sides: Side[]): Plan {
  const S = Math.sqrt(b.die), rects: Rect[] = [], rim = Math.max(0, Math.min(S * 0.008, (S - (b.mxu + b.vpu + b.local + b.sram + b.ctrl) / S) / 5.3)), ns = sides.filter((s) => s === "north" || s === "south"), ew = sides.filter((s) => s === "east" || s === "west"), used = sides.length ? sides : (["north", "south"] as Side[]), each = b.ctrl / used.length;
  let x0 = -S / 2 + rim, x1 = -x0, y0 = x0, y1 = -x0; const L = x1 - x0, NS = sides.length ? ns : used.filter((s) => s === "north" || s === "south");
  for (const s of NS) { const h = each / L; rects.push({ key: "ctrl", array: -1, x: x0, y: s === "north" ? y0 : y1 - h, w: L, h }); if (s === "north") y0 += h + rim; else y1 -= h + rim; }
  for (const s of ew) { const H = y1 - y0, w = each / H; rects.push({ key: "ctrl", array: -1, x: s === "west" ? x0 : x1 - w, y: y0, w, h: H }); if (s === "west") x0 += w + rim; else x1 -= w + rim; }
  const W = x1 - x0, H = y1 - y0, need = (b.mxu + b.vpu + b.local + b.sram) / arrays; let cx = 1, best = Infinity;
  for (let c = 1; c <= arrays; c++) { const r = Math.ceil(arrays / c), q = Math.abs(Math.log(W / c / (H / r) / 2.1)) + (c * r - arrays) * 0.6; if (q < best) { best = q; cx = c; } }
  const cy = Math.ceil(arrays / cx), sw = W / cx, sh = H / cy, k = Math.min(1, Math.sqrt(need / (sw * sh))), fitW = need / (sw * k) > sh ? need / sh : sw * k, fitH = need / fitW, tiles: Plan["tiles"] = [];
  for (let a = 0; a < arrays; a++) {
    const c = a % cx, r = Math.floor(a / cx), tx = x0 + c * sw + (sw - fitW) / 2, ty = y0 + r * sh + (sh - fitH) / 2, m = b.mxu / arrays, i8 = m * b.int8Share, bf = m - i8, lo = b.local / arrays, vp = b.vpu / arrays, sr = b.sram / arrays;
    tiles.push({ x: tx, y: ty, w: fitW, h: fitH });
    const top = bf + i8 + lo, h1 = top / fitW, w1 = bf / h1, h2 = fitH - h1, wv = vp / h2, hi = i8 / (fitW - w1), put = (key: Kind, x: number, y: number, w: number, h: number) => { if (w > 0 && h > 0) rects.push({ key, array: a, x, y, w, h }); };
    put("bf16", tx, ty, w1, h1); put("int8", tx + w1, ty, fitW - w1, hi); put("local", tx + w1, ty + hi, fitW - w1, h1 - hi); put("vpu", tx, ty + h1, wv, h2); put("sram", tx + wv, ty + h1, sr / h2, h2);
  }
  return { side: S, rects, tiles, ctrlSides: used, blocks: b };
}
/** Sides of the die that have HBM beside them in this run. */
export function hbmSides(ctx: Ctx): Side[] { const s = ctx.run?.geometry.dies.find((d) => d.role === "logic")?.sides ?? {}; return SIDES.filter((k) => (s[k] ?? []).some((o) => Array.isArray(o))); }
export function plan(ctx: Ctx): Plan | null { const b = areas(ctx); return b && floorplan(b, chip(ctx).count, hbmSides(ctx)); }

/** Watts by block of the logic die for one chip. Leakage and standby are split between the die and the HBM as `d` says. */
export function powers(ctx: Ctx, hbmStandbyPerStack: number) {
  const r = ctx.run!, t = r.summary.step_time_s, chips = ctx.get<string>("package.kind", "") === "interposer_4chip" ? 4 : 1, J = (n: string) => (r.boundaries.find((b) => b.name === n)?.actual_energy_j ?? 0) / t / chips, U = (n: string) => (r.compute.find((c) => c.unit === n)?.actual_energy_j ?? 0) / t / chips;
  const by = (r.background as any).by_component_w ?? {}, W = (n: string) => (by[n] ?? 0) / chips, stacks = Number(ctx.get("memory.hbm.stacks", 2)) || 2, grid = Object.entries(by).reduce((s, [k, v]) => s + (k.includes("grid_loss") ? Number(v) : 0), 0) / chips;
  const standby = Math.min(W("static"), hbmStandbyPerStack * stacks), rest = W("static") - standby + grid, stacked = r.boundaries.find((b) => b.name === "stacked") ? J("stacked") : 0;
  return { mxu: U("mxu") + W("clock:mxu"), vpu: U("vpu") + W("clock:vpu"), local: J("local"), sram: J("sram"), ctrl: J("memory_controller:hbm") + J("logic_controller_to_bank"), rest, hbm: J("hbm") + J("hbm_attachment") + standby, stacked, total: r.summary.power_w / chips, stacks };
}
export function busy(ctx: Ctx): Record<Kind, number> {
  const r = ctx.run!, t = r.summary.step_time_s, u = (n: string) => { const c = r.compute.find((x) => x.unit === n); return c?.flops_per_step && c.peak_flops_per_s ? c.flops_per_step / c.peak_flops_per_s / t : 0; }, b = (n: string) => { const x = r.boundaries.find((y) => y.name === n); return x?.bytes_per_step && x.bandwidth_bytes_per_s ? x.bytes_per_step / x.bandwidth_bytes_per_s / t : 0; };
  return { int8: u("mxu"), bf16: u("mxu"), vpu: u("vpu"), local: b("local"), sram: b("sram"), ctrl: b("logic_controller_to_bank") };
}
