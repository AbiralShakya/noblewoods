import type { Ctx } from "../types";

/** What the engine makes of a 45 nm block at the chip's node and clock (vlsr/node_scaling.py), and how a page names it. */
export interface Kit { energy: number; idle: number; area: number; vdd: number; sram_area: number; clock: number }
export const nodeOf = (ctx: Ctx) => { const v = String(ctx.get<string | number>("process.node", "nangate45")).replace(/\s*nm$/, ""); return ["7", "5", "3"].includes(v) ? v : "45"; };
/** The chip is on ASAP5, which has transistors, rules and four cells: no multiply-add, no wire and no SRAM of its own here. */
export const asap5 = (ctx: Ctx) => nodeOf(ctx) === "5" && ctx.get<string>("accuracy.node_chain", "") === "asap5";
export const nodeName = (ctx: Ctx) => `${nodeOf(ctx)} nm${asap5(ctx) ? ", an estimate" : ""}`;
/** By node, the way it was reached and its clock, as the chip file has them: vlsr/stack/steps/wire.py kits(). */
export function kitOf(ctx: Ctx): Kit {
  const node = nodeOf(ctx), all = ctx.all.wire.kits as Record<string, Kit>, chain = node === "5" || node === "3" ? ctx.get<string>("accuracy.node_chain", "") : "", basis = ctx.get<string>("clock.basis", "iso_45");
  return all[`${node}|${chain}|${basis}`] ?? all[`${node}|${chain}|iso_45`] ?? all[`${node}||iso_45`];
}
/** Sides of the die that carry memory. */
export const memorySides = (ctx: Ctx) => Math.max(1, Object.values(ctx.run?.geometry.dies.find((d) => d.role === "logic")?.sides ?? {}).filter((s) => s.some(Array.isArray)).length);
/** Sides the bus is counted on: those where the chip file counts it from the stacks, else one. */
export const busSides = (ctx: Ctx) => (ctx.get<string>("accuracy.bus_edge", "") !== "stacks" ? 1 : memorySides(ctx));
/** Tracks in a micrometre of edge, over the bus's layers, and their names. */
export const busLayers = (ctx: Ctx) => { const l = ctx.get<string>("accuracy.bus_cross_section", ""); return l === "m8_m10" ? { per: 1 / 0.8 + 1 / 1.6, name: "metal 8 and metal 10", short: "M8, M10" } : l === "asap7_m9" ? { per: 1 / 0.32, name: "metal 9 of ASAP7", short: "M9" } : { per: 1 / 0.8, name: "metal 8", short: "M8" }; };
