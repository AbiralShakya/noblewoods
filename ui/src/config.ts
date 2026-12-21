import { parseDocument, stringify } from "yaml";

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

/** Apply overrides to YAML text, keeping comments and key order where possible. */
export function applyOverrides(baseYaml: string, overrides: Override[]): string {
  if (!overrides.length) return baseYaml;
  const doc = parseDocument(baseYaml || "{}");
  if (doc.contents === null) doc.contents = doc.createNode({}) as never;
  for (const o of overrides) {
    if (o.origin === "asserted") {
      doc.setIn(["asserted", o.path], doc.createNode({
        value: o.value,
        source: o.source || "User-asserted value",
        scope: "design",
      }));
    } else {
      doc.setIn(splitPath(o.path).map(keyFor), doc.createNode(o.value));
    }
  }
  return doc.toString({ lineWidth: 0 });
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
  const doc = parseDocument(yamlText || "{}");
  const keys = splitPath(path).map(keyFor);
  if (value === undefined) {
    try {
      if (doc.hasIn(keys)) doc.deleteIn(keys);
    } catch {
      /* parent mapping does not exist; nothing to delete */
    }
  } else {
    doc.setIn(keys, doc.createNode(value));
  }
  return doc.toString({ lineWidth: 0 });
}

export function formatValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return fmtNum(v);
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "true" : "false";
  return stringify(v, { lineWidth: 0 }).trim();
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
 * Human-readable number formatting. Values in [0.01, 1e6) never use scientific notation.
 * `digits` is a precision hint: 0 requests an integer for |v| >= 1; otherwise
 *   - [10, 1000): one decimal
 *   - [1, 10): min(digits, 2) decimals
 *   - [0.01, 1): max(2, digits) significant digits (capped at 6)
 */
export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return v.toExponential(2);
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 100 || Number.isInteger(v)) return v.toFixed(0);
  const d = Math.max(0, Math.floor(digits));
  if (a >= 10) return stripFracZeros(v.toFixed(d === 0 ? 0 : 1));
  if (a >= 1) return stripFracZeros(v.toFixed(d === 0 ? 0 : Math.min(d, 2)));
  if (a >= 0.01) {
    // toPrecision only switches to exponent form when exponent < -6, so this range is always fixed-point.
    return stripFracZeros(v.toPrecision(Math.min(6, Math.max(2, d))));
  }
  return v.toExponential(2);
}

// ---------- shareable URL state ----------

export interface ShareState {
  base: string;
  overrides: Override[];
  origins: Record<string, string>;
  prompt?: string;
  sweep?: { param: string; values: Array<number | string> } | null;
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
