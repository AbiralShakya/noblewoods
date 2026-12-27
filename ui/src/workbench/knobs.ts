import type { Knob, Knobs } from "./data";
import { baselineOf } from "./data";
import { PHASES, SPLITS, type Formats, type KnobValue, type Phase, type Split, type Thread } from "../thread";

/** Settings of the work and the model are fields of the design itself; every other knob is an entry of `set`. */
const FIELDS = ["model", "users", "context", "phase", "chips", "split"] as const;
type Field = (typeof FIELDS)[number];
const FORMATS = ["weights", "activations", "cache", "products"] as const;
export function fieldOf(id: string): Field | `format.${keyof Formats}` | null {
  if ((FIELDS as readonly string[]).includes(id)) return id as Field;
  const [level, last] = id.split(".");
  return level === "format" && (FORMATS as readonly string[]).includes(last) ? (`format.${last}` as `format.${keyof Formats}`) : null;
}
export function valueOf(t: Thread, k: Knob): KnobValue {
  const f = fieldOf(k.id);
  if (!f) return t.set[k.id] ?? k.value;
  return f.startsWith("format.") ? t.format[f.slice(7) as keyof Formats] ?? k.value : t[f as Field];
}
/** The change to the design that gives a knob this value; null takes it back to the chip's own. */
export function put(t: Thread, id: string, v: KnobValue | null): Partial<Thread> {
  const f = fieldOf(id);
  if (!f) { const set = { ...t.set }; if (v === null) delete set[id]; else set[id] = v; return { set }; }
  if (f.startsWith("format.")) { const format = { ...t.format }, key = f.slice(7) as keyof Formats; if (v === null) delete format[key]; else format[key] = String(v); return { format }; }
  return v === null ? {} : { [f]: ["users", "context", "chips"].includes(f) ? Number(v) : v };
}
export const putAll = (t: Thread, all: Record<string, KnobValue | null>): Thread => Object.entries(all).reduce((now, [id, v]) => ({ ...now, ...put(now, id, v) }), t);

/** A knob's value in the design it is compared with. Work and model are the same on both sides. */
export function baselineValue(t: Thread, k: Knob, base: Knobs | null): KnobValue | null {
  if (fieldOf(k.id) && !k.id.startsWith("format.")) return null;
  const own = base?.levels.flatMap((l) => l.knobs).find((x) => x.id === k.id);
  return own ? valueOf(baselineOf(t), own) : null;
}
export const sameValue = (a: KnobValue | null, b: KnobValue | null) => a !== null && b !== null && (a === b || String(a) === String(b) || (Number.isFinite(Number(a)) && Math.abs(Number(a) - Number(b)) < 1e-9));

/** What a page writes in the chip file, as settings of the design; null where a part of it is not one. A setting's number is not always the file's: ports are stated a region, a shape is two settings. */
const PATHS: Record<string, string> = { "compute.arrays.count": "array.count", "compute.arrays.weight_load.rows_per_cycle": "array.load_rows", "compute.arrays.sums_per_block": "array.sums", "compute.vector.banks_per_array": "lanes.banks", "memory.hbm.stacks": "hbm.stacks", "floorplan.bus_clock_ratio": "bus.clock" };
export function fromPaths(edits: Array<[path: string, value: unknown]>): Record<string, KnobValue | null> | null {
  const out: Record<string, KnobValue | null> = {};
  for (const [path, v] of edits) {
    if (path === "compute.arrays.weight_load.mode" && (v === "broadcast" || v === null)) continue;       // every chip here loads so
    if (path === "compute.arrays.shape" && (v === null || (Array.isArray(v) && v.length === 2))) { out["array.rows"] = v === null ? null : v[0]; out["array.columns"] = v === null ? null : v[1]; continue; }
    if (!PATHS[path] || !(v === null || typeof v === "number" || typeof v === "string")) return null;
    out[PATHS[path]] = v as KnobValue | null;
  }
  return Object.keys(out).length ? out : null;
}

/** Settings the link names and this chip does not have. */
export const strangers = (t: Thread, knobs: Knobs) => { const all = new Set(knobs.levels.flatMap((l) => l.knobs).map((k) => k.id)); return Object.keys(t.set).filter((id) => !all.has(id)); };
const FORMAT_NAMES: Record<string, string> = { fp8_e4m3: "FP8" }, cap = (s: string) => s[0].toUpperCase() + s.slice(1);
export const labelOf = (k: Knob, v: KnobValue | null): string => {
  if (v === null) return "";
  const c = k.choices?.find((x) => String(typeof x === "object" ? x.value : x) === String(v));
  if (c && typeof c === "object") return c.label;
  if (k.id === "phase" && v in PHASES) return PHASES[v as Phase];
  if (k.id === "split" && v in SPLITS) return cap(SPLITS[v as Split]);
  if (k.id.startsWith("format.")) return FORMAT_NAMES[v] ?? String(v).toUpperCase();
  return typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 4 }) : v;
};
/** What is wrong with a typed value, and the nearest one that works. */
export function check(k: Knob, text: string): { value: number } | { wrong: string; use: number } {
  const v = Number(text.replace(/,/g, "").trim()), unit = k.unit ? ` ${k.unit}` : "", say = (n: number) => `${n.toLocaleString("en-US")}${unit}`;
  if (text.trim() === "" || !Number.isFinite(v)) return { wrong: "Give a number", use: Number(k.value) };
  if (k.min !== undefined && v < k.min) return { wrong: `At least ${say(k.min)}`, use: k.min };
  if (k.max !== undefined && v > k.max) return { wrong: `At most ${say(k.max)}`, use: k.max };
  return { value: v };
}
