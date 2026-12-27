import { LineCounter, isCollection, isScalar, parseDocument, stringify, type Document } from "yaml";
import type { SweepValue } from "./types";

/** One user-made change to the base configuration. */
export interface Override {
  path: string;
  value: unknown;
  origin: "clicked" | "explicit" | "asserted" | "preset" | "inferred";
  /** For asserted overrides: the user's stated source. */
  source?: string;
}

/** Split a dotted config path; `asserted.<field path>` keeps the field path as one key. */
export function splitPath(path: string): string[] {
  if (path.startsWith("asserted.")) return ["asserted", path.slice("asserted.".length)];
  return path.split(".").map((p) => (/^\d+$/.test(p) ? p : p));
}

function keyFor(seg: string): string | number {
  return /^\d+$/.test(seg) ? Number(seg) : seg;
}

/** Why this text cannot be used as a configuration, in one line, or null when it can. */
export function yamlProblem(text: string): string | null {
  if (!text.trim()) return "The configuration is empty.";
  const lines = new LineCounter();
  try {
    const doc = parseDocument(text, { lineCounter: lines, prettyErrors: false });
    const err = doc.errors[0];
    if (err) {
      const { line, col } = lines.linePos(err.pos[0]);
      return `Line ${line}, column ${col}: ${err.message.split("\n")[0].replace(/[.:\s]+$/, "")}.`;
    }
    const root: unknown = doc.toJS();
    if (!root || typeof root !== "object" || Array.isArray(root)) return "The configuration must be a mapping with hardware and workload sections.";
    return null;
  } catch (e) {
    return (e as Error).message.split("\n")[0];
  }
}

/** Set one value, turning a scalar on the way into a mapping: `hardware: fabric_hbm` is shorthand for `extends`. */
function assign(doc: Document, keys: Array<string | number>, value: unknown) {
  if (!isCollection(doc.contents)) doc.contents = doc.createNode({}) as never;
  for (let n = 1; n < keys.length; n++) {
    const at = keys.slice(0, n);
    const node = doc.getIn(at, true);
    if (node === undefined || isCollection(node)) continue;
    const shorthand = n === 1 && keys[0] === "hardware" && isScalar(node) && typeof node.value === "string" ? { extends: node.value } : {};
    doc.setIn(at, doc.createNode(shorthand));
  }
  doc.setIn(keys, doc.createNode(value));
}

/** Edit YAML text, keeping comments and key order. Text that does not parse is returned as it is: it has no safe edit. */
function editYaml(text: string, edit: (doc: Document) => void): string {
  try {
    const doc = parseDocument(text || "{}") as unknown as Document;
    if (doc.errors.length) return text;
    edit(doc);
    return doc.toString({ lineWidth: 0 });
  } catch {
    return text;
  }
}

/** Apply overrides to YAML text, keeping comments and key order where possible. */
export function applyOverrides(baseYaml: string, overrides: Override[]): string {
  if (!overrides.length) return baseYaml;
  return editYaml(baseYaml, (doc) => {
    for (const o of overrides) {
      if (o.origin === "asserted") {
        assign(doc, ["asserted", o.path], { value: o.value, source: o.source || "User-asserted value", scope: "design" });
      } else {
        assign(doc, splitPath(o.path).map(keyFor), o.value);
      }
    }
  });
}

export function readPath(yamlText: string, path: string): unknown {
  try {
    const doc = parseDocument(yamlText || "{}");
    const v = doc.getIn(splitPath(path).map(keyFor));
    if (v && typeof v === "object" && "toJSON" in (v as object)) return (v as { toJSON(): unknown }).toJSON();
    return v;
  } catch {
    return undefined;
  }
}

export function setPath(yamlText: string, path: string, value: unknown): string {
  const keys = splitPath(path).map(keyFor);
  return editYaml(yamlText, (doc) => {
    if (value !== undefined) assign(doc, keys, value);
    else if (doc.hasIn(keys)) doc.deleteIn(keys);
  });
}

export function formatValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return fmtNum(v);
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "true" : "false";
  return stringify(v, { lineWidth: 0 }).trim();
}

/** Text for an edit box: exact, so leaving the box without typing never changes the value. */
export function editText(v: unknown): string {
  return typeof v === "number" ? String(v) : v === null || v === undefined ? "" : formatValue(v);
}

/** The choices of a control plus the value in effect, so a control never shows a value that is not the one evaluated. */
export function withCurrent<T extends string | number | boolean>(options: readonly T[], current: unknown): T[] {
  if (current === null || current === undefined || typeof current === "object" || options.some((o) => String(o) === String(current))) return [...options];
  const all = [...options, current as T];
  return all.every((o) => typeof o === "number") ? all.sort((a, b) => Number(a) - Number(b)) : all;
}

/** "8K" for 8192; an exact count for lengths that are not a multiple of 1024. */
export function fmtContext(tokens: number): string {
  return tokens >= 1024 && tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens);
}

/** Coerce text typed into an edit box to the type of the current value. */
export function coerce(text: string, like: unknown): unknown {
  const t = text.trim();
  if (typeof like === "number" || (like === undefined && /^[-+]?\d*\.?\d+(e[-+]?\d+)?$/i.test(t))) {
    const n = Number(t);
    return Number.isFinite(n) ? n : t;
  }
  if (typeof like === "boolean") return t === "true" || t === "1" || t === "yes";
  if (t === "true") return true;
  if (t === "false") return false;
  return t;
}

/** Drop trailing fractional zeros ("9.60" → "9.6", "45.0" → "45"); never touches integer strings. */
function stripFracZeros(s: string): string {
  return s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s;
}

/**
 * Human-readable number formatting. Values in [0.001, 1e12) never use scientific notation; millions and up are
 * shortened ("1.18M"), as on the plot axes.
 * `digits` is a precision hint: 0 requests an integer for |v| >= 1; otherwise
 *   - [10, 1000): one decimal
 *   - [1, 10): min(digits, 2) decimals
 *   - [0.001, 1): max(2, digits) significant digits (capped at 6)
 */
export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e12) return v.toExponential(2);
  if (a >= 999_950_000) return `${(v / 1e9).toFixed(2)}G`;
  if (a >= 999_999.5) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 100 || Number.isInteger(v)) return v.toFixed(0);
  const d = Math.max(0, Math.floor(digits));
  if (a >= 10) return stripFracZeros(v.toFixed(d === 0 ? 0 : 1));
  if (a >= 1) return stripFracZeros(v.toFixed(d === 0 ? 0 : Math.min(d, 2)));
  if (a >= 0.001) {
    // toPrecision only switches to exponent form when exponent < -6, so this range is always fixed-point.
    return stripFracZeros(v.toPrecision(Math.min(6, Math.max(2, d))));
  }
  return v.toExponential(2);
}

/** A share or a duration where "0" or an exponent would mislead: positive values below the resolution read "<0.01". */
export function fmtSmall(v: number | null | undefined, digits = 3, floor = 0.001): string {
  return v != null && v > 0 && v < floor ? `<${floor}` : fmtNum(v, digits);
}

/** Bandwidth in GB/s, in the unit that suits its size. */
export function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps)) return "—";
  if (gbps >= 1e6) return `${fmtNum(gbps / 1e6, 2)} PB/s`;
  return gbps >= 1000 ? `${fmtNum(gbps / 1000, 2)} TB/s` : `${fmtNum(gbps, gbps >= 10 ? 0 : 2)} GB/s`;
}

/** Capacity in GB of 10^9 bytes, as the server states it, in the unit that suits its size. */
export function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb)) return "—";
  // SRAM and DRAM are made in powers of two: stacks sold as 192 GB hold 192 GiB, which is 206 decimal GB. Flash is sold in decimal TB.
  if (gb >= 1e3) return `${fmtNum(gb / 1e3, gb >= 1e5 ? 0 : 1)} TB`;
  const b = gb * 1e9;
  const [v, unit] = b >= 2 ** 30 ? [b / 2 ** 30, "GiB"] : b >= 2 ** 20 ? [b / 2 ** 20, "MiB"] : [b / 2 ** 10, "KiB"];
  return `${fmtNum(v, v >= 100 ? 0 : 1)} ${unit}`;
}

// ---------- shareable URL state ----------

export interface ShareState {
  base: string;
  overrides: Override[];
  origins: Record<string, string>;
  prompt?: string;
  sweep?: { param: string; values: SweepValue[] } | null;
}

function b64encode(s: string): string {
  const bytes = new TextEncoder().encode(s);
  let bin = "";
  bytes.forEach((b) => (bin += String.fromCharCode(b)));
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function b64decode(s: string): string {
  const norm = s.replace(/-/g, "+").replace(/_/g, "/");
  const bin = atob(norm + "===".slice((norm.length + 3) % 4));
  return new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
}

export function encodeShare(state: ShareState): string {
  return b64encode(JSON.stringify(state));
}

export function decodeShare(param: string | null): ShareState | null {
  if (!param) return null;
  try {
    const s = JSON.parse(b64decode(param)) as ShareState;
    if (typeof s.base !== "string") return null;
    return { ...s, overrides: Array.isArray(s.overrides) ? s.overrides : [], origins: s.origins ?? {} };
  } catch {
    return null;
  }
}
