import { useSyncExternalStore } from "react";

export { ThreadLine } from "./workbench/ThreadLine";

/** One design, one workload: what every page of the workbench is about. It lives in the address, so a link, a reload, Back and Forward all give the same design. */
export interface Formats { weights?: string; activations?: string; cache?: string; products?: string }
export type KnobValue = string | number;
export interface Thread {
  /** Where the design starts from, and the chip it is compared with. */
  chip: string; base: string;
  model: string; format: Formats; users: number; context: number;
  phase: Phase; chips: number; split: Split;
  /** What is changed, by knob. */
  set: Record<string, KnobValue>;
  /** The design it is compared with in place of `base`: "as it is now". */
  compare: Thread | null;
}
export const PHASES = { decode: "Generating", prefill: "Reading the prompt", forward: "Forward pass", backward: "Backward pass", training: "Training step" } as const;
export const SPLITS = { tp: "every matrix cut over the chips", ep: "experts spread over the chips", pp: "layers spread over the chips", dp: "a copy of the model on each chip" } as const;
export type Phase = keyof typeof PHASES;
export type Split = keyof typeof SPLITS;

/** What opens when nothing is chosen. */
export const FIRST: Thread = {
  chip: "nw45_vlsr_realistic", base: "nw45_vlsr_realistic", model: "qwen4_35b_a3b", format: {}, users: 16, context: 4096,
  phase: "decode", chips: 64, split: "ep", set: {}, compare: null,
};
/** The change Circuits shows on a first visit, marked as an example: every port of the local SRAM in use. */
export const EXAMPLE: Record<string, KnobValue> = { "local.ports": 512 };
const KEYS = ["chip", "base", "model", "format", "users", "context", "phase", "chips", "split", "set", "compare"] as const;
const FORMAT_KEYS = ["weights", "activations", "cache", "products"] as const;
const NAME = /^[A-Za-z0-9_.@/-]{1,200}$/, KNOB = /^[A-Za-z0-9_.:-]{1,80}$/, VALUE = /^[A-Za-z0-9_.+ x-]{1,80}$/;

const pairs = (o: Record<string, KnobValue | undefined>) => Object.entries(o).filter(([, v]) => v !== undefined).map(([k, v]) => `${k}:${v}`).join(",");
/** Readable: the characters a knob list is made of stay as they are. */
const plain = (text: string) => encodeURIComponent(text).replace(/%3A/g, ":").replace(/%2C/g, ",").replace(/%2F/g, "/").replace(/%40/g, "@");

export function encode(t: Thread): string {
  const out: string[] = [];
  const put = (k: string, v: string | number) => out.push(`${k}=${plain(String(v))}`);
  put("chip", t.chip); if (t.base !== t.chip) put("base", t.base);
  put("model", t.model); if (pairs({ ...t.format })) put("format", pairs({ ...t.format }));
  put("users", t.users); put("context", t.context); put("phase", t.phase); put("chips", t.chips); put("split", t.split);
  if (Object.keys(t.set).length) put("set", pairs(t.set));
  if (t.compare) out.push(`compare=${encodeURIComponent(encode({ ...t.compare, compare: null }))}`);
  return out.join("&");
}

/** The design an address states, and what in it could not be read: each by its name, none dropped in silence. */
export function decode(search: string): { thread: Thread; refused: string[] } {
  const q = new URLSearchParams(search), refused: string[] = [];
  if (!KEYS.some((k) => q.has(k))) return { thread: FIRST, refused };
  const t: Thread = { ...FIRST, set: {}, format: {} };
  const name = (k: "chip" | "base" | "model") => { const v = q.get(k); if (v === null) return; if (NAME.test(v)) t[k] = v; else refused.push(`${k}=${v}`); };
  const whole = (k: "users" | "context" | "chips", most: number) => { const v = q.get(k); if (v === null) return; const n = Number(v); if (Number.isInteger(n) && n >= 1 && n <= most) t[k] = n; else refused.push(`${k}=${v}`); };
  name("chip"); t.base = t.chip; name("base"); name("model");
  whole("users", 256); whole("context", 131072); whole("chips", 4096);
  const phase = q.get("phase"), split = q.get("split");
  if (phase !== null) { if (phase in PHASES) t.phase = phase as Phase; else refused.push(`phase=${phase}`); }
  if (split !== null) { if (split in SPLITS) t.split = split as Split; else refused.push(`split=${split}`); }
  for (const item of (q.get("format") ?? "").split(",").filter(Boolean)) {
    const [k, v] = [item.slice(0, item.indexOf(":")), item.slice(item.indexOf(":") + 1)];
    if ((FORMAT_KEYS as readonly string[]).includes(k) && NAME.test(v)) t.format[k as keyof Formats] = v; else refused.push(`format=${item}`);
  }
  for (const item of (q.get("set") ?? "").split(",").filter(Boolean)) {
    const at = item.indexOf(":"), k = item.slice(0, at), v = item.slice(at + 1);
    if (at > 0 && KNOB.test(k) && VALUE.test(v)) t.set[k] = v.trim() !== "" && Number.isFinite(Number(v)) ? Number(v) : v; else refused.push(`set=${item}`);
  }
  const other = q.get("compare");
  if (other) { const inner = decode(other); t.compare = { ...inner.thread, compare: null }; refused.push(...inner.refused.map((r) => `compare: ${r}`)); }
  return { thread: t, refused };
}

// ---------------------------------------------------------------- one store, kept in the browser's own history

export interface Held { thread: Thread; refused: string[]; /** Nothing was chosen: no part of a design is in the address. */ fresh: boolean; /** The change in force is the example, not the person's own. */ example: boolean; /** Changes behind this one, and ahead of it, in this tab's history. */ depth: number; top: number }
const steps = () => { const s = window.history.state as { threadDepth?: number } | null; return typeof s?.threadDepth === "number" ? s.threadDepth : 0; };
const isFresh = () => { const q = new URLSearchParams(window.location.search); return !KEYS.some((k) => q.has(k)); };
const isExample = () => (window.history.state as { example?: boolean } | null)?.example === true;
let held: Held | null = null, lastKey = "", lastAt = 0;
const listeners = new Set<() => void>();
const tell = () => listeners.forEach((f) => f());

function read(): Held {
  if (!held) held = { ...decode(window.location.search), fresh: isFresh(), example: isExample(), depth: steps(), top: steps() };
  return held;
}
if (typeof window !== "undefined") window.addEventListener("popstate", () => {
  held = { ...decode(window.location.search), fresh: isFresh(), example: isExample(), depth: steps(), top: Math.max(held?.top ?? 0, steps()) };
  lastKey = ""; tell();
});

const address = (t: Thread, hash = window.location.hash) => `${window.location.pathname}?${encode(t)}${hash}`;

/** Change the design. Each change is a step of the browser's history; a slider's many values within a second are one (`gesture`). */
export function setThread(patch: Partial<Thread> | ((t: Thread) => Partial<Thread>), gesture = "") {
  const now = read(), change = typeof patch === "function" ? patch(now.example ? { ...now.thread, set: {} } : now.thread) : patch, next: Thread = { ...now.thread, ...change };
  // The design it is compared with runs the same work.
  if (next.compare) next.compare = { ...next.compare, model: next.model, users: next.users, context: next.context, phase: next.phase, chips: next.chips, split: next.split, compare: null };
  if (encode(next) === encode(now.thread) && !now.refused.length) return;
  // The example is where a visit starts, not a step of the person's own: their first change takes its place, and other work keeps it.
  const example = gesture === "example" || (now.example && !change.set), same = (gesture === "example" && now.fresh) || gesture !== "" && gesture === lastKey && Date.now() - lastAt < 1000 && now.depth > 0;
  lastKey = gesture; lastAt = Date.now();
  const depth = same ? now.depth : now.depth + 1;
  // The entry left behind says in full what it was, so that Back returns to it.
  if (!same) window.history.replaceState({ ...window.history.state, threadDepth: now.depth }, "", address(now.thread));
  window.history[same ? "replaceState" : "pushState"]({ threadDepth: depth, ...(example ? { example } : {}) }, "", address(next));
  held = { thread: next, refused: [], fresh: false, example, depth, top: depth };
  tell();
}
/** Undo is the browser's Back while there is a change behind this one. */
export const undo = () => { if (read().depth > 0) window.history.back(); };
export const redo = () => { const h = read(); if (h.depth < h.top) window.history.forward(); };

/** Go to a page (`#circuits`, `#stack-array`) with the same design. */
export function goTo(hash: string, how: "push" | "replace" = "push") {
  if (window.location.hash === hash) return;
  const h = read();
  if (how === "push") window.history.pushState({ threadDepth: h.depth, ...(h.example ? { example: true } : {}) }, "", address(h.thread, hash));
  else window.history.replaceState({ ...window.history.state, threadDepth: h.depth }, "", address(h.thread, hash));
  hashListeners.forEach((f) => f());
}
const hashListeners = new Set<() => void>();
if (typeof window !== "undefined") for (const e of ["hashchange", "popstate"]) window.addEventListener(e, () => hashListeners.forEach((f) => f()));
export const useHash = () => useSyncExternalStore((f) => { hashListeners.add(f); return () => { hashListeners.delete(f); }; }, () => window.location.hash);

export const currentThread = (): Held => read();
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; };
export const useHeld = (): Held => useSyncExternalStore(subscribe, read);
/** The design, and the way to change it. */
export function useThread(): [Thread, typeof setThread] { return [useHeld().thread, setThread]; }

/** Only a model with experts can be split by them; another one is cut by its matrices. `name` is the model's name in the lists, which says so. */
export const splitFor = (name: string, split: Split): Split => (split === "ep" && !/MoE/i.test(name) ? "tp" : split);

/** For tests: forget what was read from the address. */
export const forget = () => { held = null; lastKey = ""; };
