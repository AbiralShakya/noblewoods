import type { HardwarePreset, ModelEntry, SweepValue } from "./types";
import { fmtContext } from "./config";
import { findHubRef, modelForRef } from "./hub";

/*
 * Everything the prompt bar reads without the server: workload settings, bundled models, completions and slash commands.
 * vlsr/ui_compiler.py reads settings and models by the same rules, with the same aliases from the catalog.
 */

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Matches a name however it is spaced: "qwen3 8b", "Qwen3-8B" and "qwen 3 8b" are one name. */
function namePattern(name: string): string {
  const spaced = name.toLowerCase().replace(/\(.*?\)/g, "").trim().replace(/^([a-z]{3,})(?=\d)/, "$1 ");
  return `(?<![\\w.])${spaced.split(/[\s_-]+/).filter(Boolean).map(escapeRe).join("[\\s_-]*")}(?!\\w|\\.\\d)`;
}

// ---------- workload settings ----------

export interface WorkloadSettings { batch?: number; context?: number; tp?: number; pp?: number }

const SETTINGS: Record<keyof WorkloadSettings, { name: string; max: number }> = {
  batch: { name: "batch(?:\\s*size)?|bs", max: 1024 },
  context: { name: "context(?:\\s*(?:length|window))?|ctx|seq(?:uence)?\\s*len(?:gth)?", max: 1_048_576 },
  tp: { name: "tp|tensor[- ]parallel(?:ism)?", max: 64 },
  pp: { name: "pp|pipeline[- ]parallel(?:ism)?|pipeline stages?", max: 64 },
};
const NUM = "(\\d+(?:,\\d{3})*(?:\\.\\d+)?)(k|m)?";
const NAMES = Object.values(SETTINGS).map((s) => s.name).join("|");
const numberFirst = (name: string) => `(?<![\\w.-])${NUM}[\\s-]*(?:tokens?\\s*(?:of\\s*)?)?(?:${name})\\b`;
const nameFirst = (name: string) =>
  `\\b(?:${name})\\s*(?:of|=|:|is|to)?\\s*${NUM}(?![\\w.]|,\\d|\\s*(?:to|-|–|through|\\.\\.)\\s*\\d)`;
const RANGE = new RegExp(`\\b(?:${NAMES})\\s*(?:from\\s*)?\\d[\\d,.]*[km]?\\s*(?:to|-|–|through|\\.\\.)\\s*\\d`, "i");
const amount = (n: string, unit?: string) =>
  Math.round(Number(n.replace(/,/g, "")) * (unit ? (unit.toLowerCase() === "k" ? 1024 : 1_048_576) : 1));

/**
 * Batch, context and rank counts in either word order ("batch 16 context 4096", "4k context 16 batch"). Each number is
 * read once, and the order the prompt opens with is tried first, so 16 is never taken for the context.
 */
export function parseWorkload(text: string): { set: WorkloadSettings; errors: string[]; range: boolean } {
  const set: WorkloadSettings = {};
  const errors: string[] = [];
  const used: Array<[number, number]> = [];
  const free = (a: number, b: number) => !used.some(([x, y]) => a < y && b > x);
  const first = text.match(new RegExp(`\\b(?:${NAMES})\\b|(?<number>${numberFirst(NAMES)})`, "i"));
  const orders = first?.groups?.number ? [numberFirst, nameFirst] : [nameFirst, numberFirst];
  const failed = new Set<string>();
  for (const order of orders) {
    for (const key of Object.keys(SETTINGS) as Array<keyof WorkloadSettings>) {
      if (key in set || failed.has(key)) continue;
      for (const m of text.matchAll(new RegExp(order(SETTINGS[key].name), "gi"))) {
        const end = m.index + m[0].length;
        if (!free(m.index, end)) continue;
        used.push([m.index, end]);
        const v = amount(m[1], m[2]);
        if (v >= 1 && v <= SETTINGS[key].max) set[key] = v;
        else { failed.add(key); errors.push(`${key} must be between 1 and ${SETTINGS[key].max.toLocaleString("en-US")}`); }
        break;
      }
    }
  }
  if (set.context === undefined && !failed.has("context")) {
    const m = text.match(/(?<![\w.-])(?:(2|4|8|16|32)\s*k|(2048|4096|8192|16384|32768))\b/i);
    if (m && free(m.index!, m.index! + m[0].length)) set.context = m[1] ? Number(m[1]) * 1024 : Number(m[2]);
  }
  return { set, errors, range: RANGE.test(text) };
}

// ---------- models ----------

const FAMILY = "(?<![\\w.])(?:qwen|llama|mixtral|mistral|smollm|inkling|deepseek|gemma|gpt|kimi|glm|phi"
  + "|nemotron(?:[\\s_-]*labs)?(?:[\\s_-]*cascade)?|muse(?:[\\s_-]*(?:glimmer|spark))?)"
  + "(?:[\\s_-]*[krv]?\\d(?:\\.\\d+)?(?!\\w|\\.\\d))?(?:[\\s_-]*(?:\\d+x\\d+b|\\d+(?:\\.\\d+)?b|\\d{3}m)(?!\\w))?"
  + "(?:[\\s_-]*a\\d+b(?!\\w))?(?![a-z])";

export const modelLabel = (m: ModelEntry) => m.name.replace(/\s*\(.*\)/, "");

export interface ModelMention {
  id?: string;
  /** Named, but not a bundled model: another size or version is never answered with the bundled one. */
  unknown?: string;
  /** The text without the name, whose digits are not settings ("qwen 3 context 4096"). */
  rest: string;
}

export function resolveModel(text: string, models: ModelEntry[]): ModelMention {
  // A Hugging Face name or link says exactly which model, whatever else the text contains.
  const hub = findHubRef(text);
  if (hub) {
    const known = modelForRef(hub.text, models);
    const rest = text.slice(0, hub.start) + "#".repeat(hub.end - hub.start) + text.slice(hub.end);
    return known ? { id: known.id, rest } : { unknown: hub.text, rest };
  }
  const hits = models.flatMap((m) => [modelLabel(m), m.id, ...(m.aliases ?? [])].flatMap((name) =>
    [...text.matchAll(new RegExp(namePattern(name), "gi"))].map((x) => ({ a: x.index, b: x.index + x[0].length, id: m.id }))));
  const blank = (a: number, b: number) => text.slice(0, a) + "#".repeat(b - a) + text.slice(b);
  const mention = [...text.matchAll(new RegExp(FAMILY, "gi"))].map((x) => ({ a: x.index, b: x.index + x[0].length }));
  for (const { a, b } of mention) {
    const cover = hits.filter((h) => h.a <= a && h.b >= b).sort((x, y) => (y.b - y.a) - (x.b - x.a))[0];
    if (!cover) {
      const end = b + text.slice(b).match(/^(?:\.?\w)*/)![0].length;      // the rest of an id such as llama3_3_70b
      return { unknown: text.slice(a, end).trim(), rest: blank(a, end) };
    }
    const size = [...text.matchAll(/(?<![\w.])\d+(?:\.\d+)?b(?!\w)/gi)]
      .find((s) => !hits.some((h) => h.a <= s.index && s.index < h.b) && !mention.some((m) => m.a <= s.index && s.index < m.b));
    if (size) return { unknown: `${text.slice(a, b).trim()} ${size[0]}`, rest: blank(a, b) };
    return { id: cover.id, rest: blank(cover.a, cover.b) };
  }
  const best = hits.sort((x, y) => x.a - y.a || y.b - x.b)[0];
  return best ? { id: best.id, rest: blank(best.a, best.b) } : { rest: text };
}

export interface NamedModel extends Pick<ModelMention, "id" | "unknown"> { start: number; end: number }

/** Every model a text names, in the order it names them. A name that is not on offer ends the reading. */
export function namedModels(text: string, models: ModelEntry[]): NamedModel[] {
  const found: NamedModel[] = [];
  let rest = text;
  for (;;) {
    const { id, unknown, rest: left } = resolveModel(rest, models);
    const blanked = [...left].flatMap((c, i) => (c !== rest[i] ? i : []));
    if (!blanked.length) break;
    found.push({ id, unknown, start: blanked[0], end: blanked[blanked.length - 1] + 1 });
    if (unknown) break;
    rest = left;
  }
  return found.sort((a, b) => a.start - b.start);
}

export function unknownModelMessage(name: string, models: ModelEntry[]): string {
  if (name.includes("/")) return `${name} is not among the models here. Paste it into the Model menu to import it.`;
  const family = name.toLowerCase().match(/^[a-z]+/)?.[0] ?? "";
  const kin = models.filter((m) => family && m.name.toLowerCase().startsWith(family)).map(modelLabel);
  return kin.length ? `“${name}” doesn't name a bundled model. Bundled: ${kin.join(", ")}.` : `“${name}” is not bundled. Pick one from the Model menu.`;
}

// ---------- what this bar does not do ----------

const QUESTION = /^\s*(?:what|what's|whats|why|how|which|when|where|who|does|do|did|is|are|can|could|should|would|will|explain|tell|describe|summari[sz]e)\b|\?\s*$/i;
const PART = /\b(?:sram|hbm|bus|clock|leakage|multiplier|multiply[- ]?add(?:er)?s?|mac|cell|lane|adder|wires?|register|phy|bump|bond|interposer|voltage|supply)s?\b/i;
const CHANGE = /\b(?:half|halve[ds]?|twice|double[ds]?|less|lower|fewer|more|cheaper|faster|slower|better|free|\d+(?:\.\d+)?\s*(?:%|x|times|percent)|cut|reduce[ds]?|save[ds]?|improve[ds]?|replace[ds]?|swap(?:ped)?)\b|\d\s*%/i;

/**
 * Why a prompt is not carried out, or null. The bar compares designs, changes the workload and runs sweeps. It reads names and numbers, not sentences: a question once
 * opened whatever design had one of its words in its name.
 */
export function outOfReach(text: string, index: AskEntry[]): string | null {
  if (text.startsWith("/") || findHubRef(text)) return null;
  if (PART.test(text) && CHANGE.test(text) && !index.some((e) => e.kind === "design" && mentions(text, e))) return "To change part of a chip, open Circuits, Replace a block, or run: vlsr circuit";
  if (/\bspeculative\b/i.test(text) && !/\bfabric\b/i.test(text)) return "The app has no speculative decoding for a real chip. It compares chips, changes the model and runs sweeps: A100 vs H100, Qwen4 at 16K.";
  if (/\b(?:[2-6]\s*nm|asap[- ]?5)\b/i.test(text) && !index.some((e) => e.kind === "design" && mentions(text, e))) return "Our designs are at 45 nm (NanGate45) and 7 nm (ASAP7). Nothing here is laid out at 5 or 3 nm. Try: 45 nm vs 7 nm.";
  if (QUESTION.test(text) && !index.some((e) => mentions(text, e))) return "This bar doesn't answer questions. It compares chips, changes the model and runs sweeps: A100 vs MI300X, or batch 1 to 64. Type / for commands.";
  return null;
}

// ---------- completion ----------

export interface AskEntry { kind: "design" | "model"; id: string; text: string; keys: string[]; note?: string }

export function buildIndex(presets: HardwarePreset[], models: ModelEntry[]): AskEntry[] {
  const plain = (s: string) => s.replace(/\s*\(.*\)/, "");
  return [
    ...presets.map((p): AskEntry => {
      const keys = [...new Set([...(p.aliases ?? []), plain(p.name), p.id.replace(/^chip:/, "")])];
      return { kind: "design", id: p.id, text: keys[0], keys, note: p.llm_ready === false ? p.compatibility_note ?? "datasheet only" : undefined };
    }),
    ...models.map((m): AskEntry => {
      const aliases = (m.aliases ?? []).filter((a) => /^[a-z]{3}/i.test(a) && /\d/.test(a));
      return { kind: "model", id: m.id, text: modelLabel(m), keys: [modelLabel(m), ...aliases, m.id] };
    }),
  ];
}

export const COMMANDS = [
  { name: "/compare", args: "A100 MI300X [with MODEL]", hint: "Show exactly these designs" },
  { name: "/sweep", args: "batch 1..64", hint: "Sweep batch, context, model, phase or tp" },
  { name: "/preset", args: "NAME", hint: "Open a design" },
  { name: "/reset", args: "", hint: "Undo every change here" },
  { name: "/export", args: "[csv|yaml|cli|link]", hint: "Take the results or design with you" },
] as const;

const EXPORTS = ["csv", "yaml", "data", "cli", "link"] as const;
const SWEEPS = ["batch", "context", "model", "phase", "tp"] as const;
export type ExportFormat = (typeof EXPORTS)[number];
const SMALL_WORDS = new Set(["in", "on", "at", "to", "of", "is", "as", "an", "or", "by", "up", "me", "we", "it", "vs"]);

const mentions = (text: string, e: AskEntry) => e.keys.some((k) => new RegExp(namePattern(k), "i").test(text));

/**
 * What is left of `key` after `typed`, or null when it does not start that way. A model name may be typed with any
 * separator or none ("qwen4_35", "qwen 3.5", "llama3"), as `namePattern` reads it; a design name is typed as written.
 */
function remainder(key: string, typed: string, kind: AskEntry["kind"]): string | null {
  const k = key.toLowerCase();
  if (kind === "design") return k.startsWith(typed) ? key.slice(typed.length) : null;
  const separator = /[\s_-]/;
  let i = 0;
  for (let j = 0; j < typed.length; j++) {
    if (separator.test(typed[j])) {
      if (separator.test(k[i] ?? "")) i++;
      else if (!/^[a-z]{3,}$/.test(k.slice(0, i)) || !/\d/.test(k[i] ?? "")) return null;
      continue;
    }
    if (separator.test(k[i] ?? "") && !separator.test(typed[j - 1] ?? "")) i++;
    if (k[i] !== typed[j]) return null;
    i++;
  }
  return key.slice(i);
}

/** The rest of the name being typed at the end of the prompt, or "" when nothing fits. Local and deterministic. */
export function ghost(text: string, index: AskEntry[]): string {
  if (!text.trim() || /\s$/.test(text) && !/[a-z]\s$/i.test(text)) return "";
  if (/^\/\w*$/.test(text)) {
    const c = COMMANDS.find((x) => x.name.startsWith(text.toLowerCase()) && x.name !== text.toLowerCase());
    return c && text.length > 1 ? c.name.slice(text.length) + (c.args ? " " : "") : "";
  }
  const command = text.match(/^\/(\w+)\s/)?.[1].toLowerCase();
  const word = text.match(/\S+$/)?.[0].toLowerCase() ?? "";
  const ofModels = command === "sweep" && /^\/sweep\s+models?\s/i.test(text);
  if ((command === "sweep" && !ofModels) || command === "export") {
    const options: readonly string[] = command === "sweep" ? SWEEPS : EXPORTS;
    return /^\/\w+\s+\S+$/.test(text) ? options.find((o) => o.startsWith(word) && o !== word)?.slice(word.length) ?? "" : "";
  }
  const pool = index.filter((e) => !e.note && (ofModels ? e.kind === "model" : command === "preset" ? e.kind === "design" : command !== "compare" || e.kind === "design" || /\swith\s/i.test(text)));
  const words = text.split(/(?<=[\s,])/);
  for (let n = Math.min(3, words.length); n >= 1; n--) {     // the longest trailing phrase first: "direct d", then "d"
    const typed = words.slice(-n).join("").toLowerCase();
    if (typed.trim().length < 2 || /^[\d.,\s]+[km]?$/.test(typed) || SMALL_WORDS.has(typed.trim())) continue;
    const head = text.slice(0, text.length - typed.length);
    const fits = pool.filter((e) => !mentions(head, e))
      .flatMap((e) => e.keys.map((k) => ({ k, main: k === e.text, model: e.kind === "model", rest: remainder(k, typed, e.kind) })))
      .filter((f): f is typeof f & { rest: string } => f.rest !== null);
    fits.sort((a, b) => Number(b.main) - Number(a.main) || a.k.length - b.k.length || a.k.localeCompare(b.k));
    // Already a complete name. A model's short alias ("qwen4") still completes to the name it stands for.
    if (fits.some((f) => !f.rest && !(f.model && fits[0].main))) return "";
    if (fits.length) return fits[0].rest;
  }
  return "";
}

/**
 * The designs whose name a whole prompt is the start of: "nw45" for nw45_vlsr and nw45_final. Empty for a complete
 * name, and for anything that does not name one. Read here, so that a guess never opens another design than the one
 * the bar suggested.
 */
export function designsStarting(text: string, index: AskEntry[]): AskEntry[] {
  const typed = text.trim().toLowerCase();
  if (typed.length < 3) return [];
  const designs = index.filter((e) => e.kind === "design" && !e.note);
  if (designs.some((e) => mentions(typed, e))) return [];
  return designs.filter((e) => e.keys.some((k) => k.toLowerCase().startsWith(typed)));
}

// ---------- slash commands ----------

export type AskCommand =
  | { type: "compare"; chips: string[]; model?: string }
  /** No values where the prompt left them open: "/sweep model". */
  | { type: "sweep"; param: string; values: SweepValue[] }
  | { type: "preset"; id: string }
  | { type: "reset" }
  | { type: "export"; format?: ExportFormat }
  | { type: "error"; message: string };

const error = (message: string): AskCommand => ({ type: "error", message });
const MAX_SWEEP = 12;

/** Read designs off the front of `text`; stops at the first word that names none. */
function takeDesigns(text: string, index: AskEntry[]): { found: AskEntry[]; unknown?: string } {
  const found: AskEntry[] = [];
  let rest = text;
  for (;;) {
    rest = rest.replace(/^(?:[\s,&+]|(?:vs\.?|versus|and)(?=\s))+/i, "");
    if (!rest) return { found };
    let best: { e: AskEntry; n: number } | null = null;
    for (const e of index) {
      if (e.kind !== "design") continue;
      for (const k of e.keys) {
        const n = rest.match(new RegExp(`^${namePattern(k)}`, "i"))?.[0].length ?? 0;
        if (n > (best?.n ?? 0)) best = { e, n };
      }
    }
    if (!best) return { found, unknown: rest.split(/[\s,]/)[0] };
    if (!found.includes(best.e)) found.push(best.e);
    rest = rest.slice(best.n);
  }
}

function editDistance(a: string, b: string): number {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + Number(a[i - 1] !== b[j - 1]));
    row = next;
  }
  return row[b.length];
}

function closest(name: string, index: AskEntry[]): string {
  const q = name.toLowerCase();
  const score = (e: AskEntry) => Math.min(...e.keys.map((k) => editDistance(q, k.toLowerCase().slice(0, Math.max(q.length, 3)))));
  return index.filter((e) => e.kind === "design" && !e.note).map((e) => ({ e, d: score(e) }))
    .sort((a, b) => a.d - b.d).slice(0, 3).map(({ e }) => e.text).join(", ");
}

function sweepValues(text: string): number[] | null {
  const num = "(\\d[\\d,]*)(k)?";
  const range = text.match(new RegExp(`^${num}\\s*(?:\\.\\.|to|-|–)\\s*${num}$`, "i"));
  let values: number[];
  if (range) {
    const [lo, hi] = [amount(range[1], range[2]), amount(range[3], range[4])].sort((a, b) => a - b);
    if (lo < 1) return null;
    values = [];
    for (let v = lo; v < hi; v *= 2) values.push(v);
    values.push(hi);
  } else {
    const parts = text.split(/[\s,]+/).filter(Boolean).map((p) => p.match(/^(\d+)(k)?$/i));
    if (!parts.length || parts.some((p) => !p)) return null;
    values = [...new Set(parts.map((p) => amount(p![1], p![2])))].sort((a, b) => a - b);
  }
  return values.every((v) => v >= 1) ? values : null;
}

/** A slash command, or null when the prompt is not one. Mistakes come back as a message and change nothing. */
export function parseCommand(text: string, index: AskEntry[], models: ModelEntry[]): AskCommand | null {
  const m = text.trim().match(/^\/(\w*)\s*([\s\S]*)$/);
  if (!m) return null;
  const [, name, args] = [m[0], m[1].toLowerCase(), m[2].trim()];
  if (name === "reset") return { type: "reset" };
  if (name === "compare") {
    const [designs, wanted] = args.split(/\s+with\s+/i);
    const { found, unknown } = takeDesigns(designs, index);
    if (unknown) return error(`No design named “${unknown}”. Closest: ${closest(unknown, index)}.`);
    if (!found.length) return error("Name the designs, e.g. /compare A100 MI300X");
    const blocked = found.find((e) => e.note);
    if (blocked) return error(`${blocked.text} can't be evaluated: ${blocked.note}.`);
    if (!wanted) return { type: "compare", chips: found.map((e) => e.id) };
    const model = resolveModel(wanted, models);
    return model.id ? { type: "compare", chips: found.map((e) => e.id), model: model.id } : error(unknownModelMessage(model.unknown ?? wanted, models));
  }
  if (name === "preset") {
    if (!args) return error("Name a design, e.g. /preset B200");
    const { found, unknown } = takeDesigns(args, index);
    if (unknown || !found.length) return error(`No design named “${args}”. Closest: ${closest(args, index)}.`);
    return found[0].note ? error(`${found[0].text} can't be evaluated: ${found[0].note}.`) : { type: "preset", id: found[0].id };
  }
  if (name === "sweep") {
    const p = args.match(/^(batch|bs|context|ctx|models?|phases?|tp)\b\s*(.*)$/i);
    if (!p) return error("Sweep batch, context, model, phase or tp, e.g. /sweep batch 1..64");
    const key = { bs: "batch", ctx: "context", models: "model", phases: "phase" }[p[1].toLowerCase()] ?? p[1].toLowerCase();
    if (key === "phase") return { type: "sweep", param: "workload.phase", values: ["decode", "prefill"] };
    if (key === "model") {
      if (/^all$/i.test(p[2])) return { type: "sweep", param: "workload.model", values: models.map((m) => m.id) };
      const named = namedModels(p[2], models);
      const extra = named.reduceRight((s, m) => s.slice(0, m.start) + " " + s.slice(m.end), p[2]).replace(/[,;&+]|\b(?:vs|versus|and|or|with)\b\.?/gi, " ").trim();
      const unknown = named.find((m) => m.unknown)?.unknown ?? extra.split(/\s+/)[0];
      return unknown ? error(unknownModelMessage(unknown, models)) : { type: "sweep", param: "workload.model", values: [...new Set(named.map((m) => m.id!))] };
    }
    const values = p[2] ? sweepValues(p[2].trim()) : { batch: [1, 2, 4, 8, 16, 32, 64], context: [2048, 4096, 8192, 16384, 32768], tp: [1, 2, 4, 8] }[key]!;
    if (!values) return error(`Couldn't read “${p[2]}”. Use a range (1..64) or a list (2k,8k,32k).`);
    const max = SETTINGS[key as keyof WorkloadSettings].max;
    if (values[values.length - 1] > max) return error(`${key} must be between 1 and ${max.toLocaleString("en-US")}`);
    if (values.length > MAX_SWEEP) return error(`A sweep takes at most ${MAX_SWEEP} values`);
    return { type: "sweep", param: key === "tp" ? "workload.parallelism.tp" : `workload.${key}`, values };
  }
  if (name === "export") {
    const format = args.toLowerCase();
    if (!format) return { type: "export" };
    return (EXPORTS as readonly string[]).includes(format) ? { type: "export", format: format as ExportFormat } : error(`Export as ${EXPORTS.join(", ")}`);
  }
  return error(`No command /${name}. Try ${COMMANDS.map((c) => c.name).join(", ")}.`);
}

/** "Batch 16 · Context 8k" for the settings a prompt changed. */
export function describeSettings(s: WorkloadSettings): string[] {
  return [
    s.batch !== undefined ? `Batch ${s.batch}` : "",
    s.context !== undefined ? `Context ${fmtContext(s.context).replace("K", "k")}` : "",
    s.tp !== undefined ? `TP ${s.tp}` : "",
    s.pp !== undefined ? `PP ${s.pp}` : "",
  ].filter(Boolean);
}
