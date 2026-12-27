import type { Row } from "./data";

export const same = (r: number | null | undefined) => r != null && Math.abs(r - 1) < 5e-4;
/** 1.20×. Above 1 is better, whichever way the quantity itself goes. */
export const times = (r: number | null | undefined) => (r == null ? "" : same(r) ? "same" : r >= 9.995 ? `${r.toPrecision(3)}×` : r > 1.01 || r < 0.99 ? `${r.toFixed(2)}×` : `${r.toFixed(3)}×`);
export function num(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "none";
  const a = Math.abs(v);
  return a >= 1000 ? Math.round(v).toLocaleString("en-US") : a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : a === 0 ? "0" : String(+v.toPrecision(3));
}
/** The unit a row is shown in, and what its numbers are divided by: seconds once both sides take one. */
export function unitOf(r: Row): [string, number] {
  if (/^ms\b/.test(r.unit) && (r.before ?? 0) >= 1000 && (r.after ?? 0) >= 1000) return [r.unit.replace(/^ms/, "s"), 1000];
  return [r.unit.replace("mm2", "mm²"), 1];
}
/** The table is read from the bottom up: the circuit at the foot, many chips at the head. */
export const topDown = (rows: Row[]) => [...rows].reverse();
/** More power is neither better nor worse: a chip that does more in the same time takes more. */
export const judged = (r: Row) => r.id !== "chip.watts";
/** 9% more, for what has no better direction. */
export const more = (r: Row) => { const x = r.before && r.after ? r.after / r.before : 1; return same(x) ? "same" : `${x > 1 ? "+" : "−"}${Math.abs(100 * (x - 1)).toFixed(1)}%`; };
/** Many chips serve many times the users, so a step of theirs says nothing beside one chip's: they are shown in tokens a second, all together and for each chip. */
export function racks(r: Row): Row & { each?: [number, number] } {
  const n = Number(r.id.match(/^scale\.(\d+)$/)?.[1]), a = r.tokens_per_s_before, b = r.tokens_per_s_after;
  return n && a && b ? { ...r, unit: "tokens/s", better: "higher", before: a, after: b, ratio: b / a, each: [a / n, b / n] } : r;
}
/** One log scale for every bar: the largest change on the page, at least 2x, is half the width. */
export function barScale(rows: Row[]): (r: number) => number {
  const most = Math.max(Math.log(2), ...rows.filter(judged).map((r) => (r.ratio && r.ratio > 0 ? Math.abs(Math.log(r.ratio)) : 0)));
  return (r) => (50 * Math.log(r)) / most;
}
const LEVEL: Record<string, string> = { circuit: "Circuit", tile: "Array", array: "Array", model: "Layers of the model", layer: "Layers of the model", chip: "One chip", step: "Step", scale: "Many chips" };
export const levelName = (r: Row) => LEVEL[r.level] ?? LEVEL[r.id.split(".")[0]] ?? r.level.charAt(0).toUpperCase() + r.level.slice(1).replace(/_/g, " ");
/** Where a gain went on its way from the array to many chips, or, for a change for the worse, which layers it costs most. Worked out from the rows on screen. */
export function lostLine(rows: Row[]): string | null {
  const r = (id: string) => rows.find((x) => x.id === id), best = (is: RegExp) => rows.filter((x) => is.test(x.id) && x.ratio).sort((a, b) => b.ratio! - a.ratio!)[0], chip = r("chip.tokens_per_s");
  if (!chip?.ratio) return null;
  const layers = rows.filter((x) => x.id.startsWith("layer.") && x.before != null && x.after != null), cost = [...layers].sort((a, b) => b.after! - b.before! - (a.after! - a.before!))[0];
  if (chip.ratio < 0.995) return `One chip is slower, ${times(chip.ratio)} the speed.${cost && cost.after! > cost.before! * 1.001 ? ` Most of the added time is in ${lower(cost.name)}: ${num(cost.before)} → ${num(cost.after)} ms.` : ""}`;
  const chain = [best(/^(tile\.|circuit\.clock)/), best(/^layer\./), chip, r("scale.8"), r("scale.64")].filter((x): x is Row => !!x?.ratio), top = chain.findIndex((x) => x.ratio! > 1.005);
  if (top < 0) return null;
  let worst: [Row, Row] | null = null, most = 0.005;
  for (let i = top; i + 1 < chain.length; i++) { const d = Math.log(chain[i].ratio! / chain[i + 1].ratio!); if (d > most) { most = d; worst = [chain[i], chain[i + 1]]; } }
  return worst ? `Most of the gain is lost between ${lower(worst[0].name)}, ${times(worst[0].ratio)}, and ${lower(worst[1].name)}, ${times(worst[1].ratio)}.` : "The gain reaches the last level nearly whole.";
}
/** For the middle of a sentence; SRAM and HBM stay as they are. */
export const lower = (name: string) => (/^[A-Z][a-z]/.test(name) ? name[0].toLowerCase() + name.slice(1) : name);
/** Why a change moves nothing: another block sets the clock, or this step does not wait for what was changed. */
export function nothing(rows: Row[], changed: string[]): string {
  const clock = rows.find((r) => r.id === "circuit.clock"), chip = rows.find((r) => r.id === "chip.tokens_per_s");
  if (clock?.limit_after && changed.some((id) => id.endsWith(".period"))) return `Nothing changes: ${clock.limit_after} sets the clock of the chip, not this block.`;
  return `Nothing changes at any level.${chip?.limit_after ? ` This step waits most for: ${chip.limit_after}.` : ""}`;
}
