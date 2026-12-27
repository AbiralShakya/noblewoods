import { useEffect, useRef, useState } from "react";
import type { MenuOption } from "../components/ui/primitives";
import { importModel } from "../api";
import first from "./first.json";
import { keep, recall } from "./kept";
import { EXAMPLE, FIRST, type KnobValue, type Thread } from "../thread";

/** What the server answers (docs of the shapes: vlsr/workbench). */
export type Kind = "floor" | "estimate" | "simulation" | "RTL" | "layout" | "measured";
export interface Knob { id: string; name: string; unit?: string; kind: "number" | "choice" | "factor"; value: KnobValue; choices?: Array<KnobValue | { value: KnobValue; label: string }>; min?: number; max?: number; step?: number; note?: string; help?: string; path?: string; /** A gain somebody assumes for a part of the model or the network, not a circuit. */ assumed?: boolean }
export interface KnobLevel { id: string; name: string; knobs: Knob[] }
/** `can`: what this server does beyond the knobs. "compare": it takes `base` and `compare`; "order": it ranks the knobs without holding up the estimates. */
export interface Knobs { levels: KnobLevel[]; chips: MenuOption[]; models: MenuOption[]; can: string[] }
export interface Row {
  id: string; level: string; name: string; unit: string; better: "lower" | "higher"; before: number | null; after: number | null; ratio: number | null;
  limit_before?: string | null; limit_after?: string | null; runner_up?: string | null; runner_up_ratio?: number | null; kind: Kind; terms?: Record<string, number | null>; terms_before?: Record<string, number | null>; network_before?: number; network_after?: number; tokens_per_s_before?: number; tokens_per_s_after?: number; page?: string | null; note?: string;
}
/** A way out that the server tried: settings (null: as the chip has it), and fields of the design beside them. */
export interface Fix extends Partial<Omit<Thread, "set" | "compare">> { label: string; set: Record<string, KnobValue | null> }
export interface Answer {
  ok: true; kind: Kind; die: { used_mm2: number; of_mm2: number; parts: Array<{ name: string; mm2: number }> }; rows: Row[];
  /** Numbers of chips this model cannot be split over, and why. */
  skipped?: Array<{ chips: number; why: string }>;
  next?: { limit: string; ratio: number } | null; lost?: Array<{ from: string; to: string; ratio: number }>; cli?: string;
}
export interface Refusal { ok: false; reason: string; fix?: Fix[]; /** There is no estimate for this design, and the engine can answer. */ engine_can?: boolean; die?: Answer["die"] }
type Reply = Answer | Refusal | { superseded: true };

const FAR = "The VLSR server can't be reached. Start it with: vlsr ui";
async function said(r: Response): Promise<string> { const b = await r.json().catch(() => null); return typeof b?.detail === "string" ? b.detail : b?.reason ?? b?.error ?? `${r.status} ${r.statusText}`; }
async function post(url: string, body: unknown, signal: AbortSignal): Promise<Reply> {
  let r: Response;
  try { r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }); }
  catch (e) { if ((e as Error).name === "AbortError") throw e; return { ok: false, reason: FAR }; }
  return r.ok ? r.json() : { ok: false, reason: await said(r) };
}

const option = (x: any): MenuOption => (typeof x === "string" ? { value: x, label: x } : { value: String(x.id ?? x.value), label: String(x.name ?? x.label ?? x.id), sub: x.facts ?? x.sub });
const kept = new Map<string, Promise<Knobs>>();
function askKnobs(chip: string, model: string): Promise<Knobs> {
  const url = `/api/workbench/knobs?chip=${encodeURIComponent(chip)}&model=${encodeURIComponent(model)}`;
  let p = kept.get(url);
  if (!p) {
    p = fetch(url).catch(() => { throw new Error(FAR); }).then(async (r) => { if (!r.ok) throw new Error(await said(r)); const k = await r.json(); if (k.ok === false) throw new Error(k.reason); return { levels: k.levels ?? [], chips: (k.chips ?? []).map(option), models: (k.models ?? []).map(option), can: k.can ?? [] }; });
    p.catch(() => kept.delete(url)); kept.set(url, p);
  }
  return p;
}
/** Every model the server knows, those imported in this session among them. */
let models: Promise<MenuOption[]> | null = null;
const modelListeners = new Set<() => void>();
const askModels = () => (models ??= fetch("/api/models").then(async (r) => ((await r.json()).models ?? []).map((m: any) => ({ value: String(m.id), label: String(m.name ?? m.id), sub: m.revision ? m.hf_repo : undefined })), () => { models = null; return []; }));
export function useModels(): MenuOption[] {
  const [got, setGot] = useState<MenuOption[]>([]);
  useEffect(() => { let on = true; const read = () => void askModels().then((m) => on && setGot(m)); read(); modelListeners.add(read); return () => { on = false; modelListeners.delete(read); }; }, []);
  return got;
}
/** Reads a model's config.json by its Hugging Face name or link, or by its path here, and gives its id. */
export async function bringModel(source: string): Promise<string> {
  const m = await importModel(source); models = null; await askModels(); modelListeners.forEach((f) => f()); return m.id;
}
/** The knobs of a chip with its own values. The last list stays up while the next is read. */
export function useKnobs(chip: string, model: string): { knobs: Knobs | null; failed: string | null; retry: () => void } {
  const [got, setGot] = useState<Knobs | null>(null), [failed, setFailed] = useState<string | null>(null), [n, setN] = useState(0);
  useEffect(() => { let on = true; askKnobs(chip, model).then((k) => { if (on) { setGot(k); setFailed(null); } }, (e: Error) => on && setFailed(e.message)); return () => { on = false; }; }, [chip, model, n]);
  return { knobs: got, failed, retry: () => setN((x) => x + 1) };
}

/** The chips by name before the server has answered. */
export const FIRST_CHIPS: MenuOption[] = first.chips.map(option);

export interface Shown { answer: Answer | null; estimate: Answer | null; refusal: Refusal | null; /** The model is larger than one chip's memory: the engine prices one chip as if it held it, which is what a split over many starts from. */ large: Refusal | null; /** The numbers on screen are of an earlier run of this very design, on this day. */ earlier: string | null; /** Why there is no estimate, where only the engine can answer. */ without: string | null; /** The engine is still at work on this design. */ running: boolean; waited: number; /** The numbers on screen are of an older design. */ old: boolean }
const tooBig = (r: Refusal) => /needs [\d.,]+ GB/.test(r.reason);
const day = (at: number | string) => new Date(at).toLocaleDateString("en-US", { month: "short", day: "numeric" });
/** An earlier answer of the engine for this very design: from this browser, or the stored one that comes with the first page. */
function before(body: string): { answer: Answer; earlier: string } | null {
  const mine = recall(body);
  if (mine) return { answer: mine.answer, earlier: day(mine.at) };
  const held = body === JSON.stringify(FIRST) ? first.page : body === JSON.stringify({ ...FIRST, set: EXAMPLE }) ? first.example : null;
  return held ? { answer: held as unknown as Answer, earlier: day(first.made) } : null;
}
/** The estimate at once, then the engine's answer for the same design. A newer design stops both. */
export function useAnswer(t: Thread): Shown {
  const viewer = useRef(Math.random().toString(36).slice(2)), body = JSON.stringify(t);
  const [s, setS] = useState<Omit<Shown, "waited" | "old"> & { of: string }>(() => ({ answer: null, estimate: null, refusal: null, without: null, large: null, earlier: null, running: true, of: "" })), [waited, setWaited] = useState(0);
  useEffect(() => {
    const stop = new AbortController(), run = new AbortController(), state = JSON.parse(body), from = Date.now(); let on = true, final = false;
    const seen = before(body);
    setWaited(0); setS((x) => (seen ? { ...seen, estimate: null, refusal: null, without: null, large: null, running: true, of: body } : { ...x, without: null, large: null, running: true }));
    const clock = setInterval(() => setWaited(Math.round((Date.now() - from) / 1000)), 1000);
    const quiet = () => undefined;
    post("/api/workbench/estimate", { state }, stop.signal).then((r) => {
      if (!on || final || "superseded" in r) return;
      // An earlier run of this design is nearer to the engine than the estimate: it stays, and the estimate is kept to compare with.
      if (r.ok && seen) { setS((x) => ({ ...x, estimate: r })); return; }
      setS((x) => (r.ok ? { answer: r, estimate: r, refusal: null, without: null, large: null, earlier: null, running: true, of: body } : tooBig(r) ? { ...x, estimate: null, refusal: null, without: "No estimate for a model larger than one chip's memory", large: r } : !r.engine_can ? { ...x, estimate: null, refusal: r, without: null, running: false, of: body } : { ...x, estimate: null, refusal: null, without: r.reason.replace(/^\w+: /, "").replace(/; run the engine$/, "") }));
      // What the die has no room for, the engine refuses in the same words: it is not asked.
      if (!r.ok && !r.engine_can && !tooBig(r)) { final = true; clearInterval(clock); clearTimeout(wait); run.abort(); }
    }, quiet);
    const wait = setTimeout(() => post("/api/workbench/run", { state, viewer: viewer.current }, run.signal).then((r) => {
      if (!on || final || "superseded" in r) return;
      final = true; clearInterval(clock); if (r.ok) keep(body, r);
      setS((x) => { const estimate = x.of === body ? x.estimate : null; return r.ok ? { answer: r, estimate, refusal: null, without: null, large: x.large, earlier: null, running: false, of: body } : { ...x, estimate, refusal: r, without: null, large: null, running: false, of: body }; });
    }, quiet), 450);
    return () => { on = false; stop.abort(); run.abort(); clearTimeout(wait); clearInterval(clock); };
  }, [body]);
  return { answer: s.answer, estimate: s.estimate, refusal: s.of === body ? s.refusal : null, without: s.without, large: s.large, earlier: s.of === body ? s.earlier : null, running: s.running || s.of !== body, waited, old: s.of !== body }; // running from the first frame after a change
}

/** Which knobs move this model on this chip most, by the estimate. */
export interface Step { ratio: number | null; energy_ratio?: number | null; to?: KnobValue; why?: string }
export function useOrder(t: Thread, wanted: boolean): Record<string, Step> {
  const [order, setOrder] = useState<Record<string, Step>>({});
  const about = JSON.stringify({ ...t, set: {}, compare: null, base: t.chip });
  useEffect(() => { if (!wanted) return; let on = true; fetch("/api/workbench/order", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ state: JSON.parse(about) }) }).then((r) => (r.ok ? r.json() : null), () => null).then((d) => { const rows = Array.isArray(d) ? d : d?.order; if (on && Array.isArray(rows)) setOrder(Object.fromEntries(rows.map((r: Step & { knob: string }) => [r.knob, r]))); }); return () => { on = false; }; }, [about, wanted]);
  return order;
}

/** The chip file of a design, as the command line takes it. */
export async function chipFile(t: Thread): Promise<string> {
  const r = await fetch(`/api/workbench/chipfile?state=${encodeURIComponent(JSON.stringify(t))}`).catch(() => { throw new Error(FAR); });
  if (!r.ok) throw new Error(await said(r));
  const text = await r.text();
  try { const j = JSON.parse(text); if (typeof j === "string") return j; if (typeof j?.yaml === "string") return j.yaml; } catch { /* plain YAML */ }
  return text;
}
/** What a design is compared with, as a design of its own. */
export const baselineOf = (t: Thread): Thread => (t.compare ? { ...t.compare, compare: null } : { ...t, chip: t.base, set: {}, format: {}, compare: null });
