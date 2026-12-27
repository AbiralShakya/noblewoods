import type { Thread } from "./thread";

/** The Overview's stack: what the server says of one design from a circuit to 64 chips (POST /api/workbench/stack). */
export interface StackNumber { name: string; value: number; unit: string; kind: "estimate" | "simulation" | "layout" | "design" }
export interface StackRow {
  level: "circuit" | "array" | "die" | "model" | "step" | "scale";
  name: string;
  /** What it is, in a line. */
  what: string;
  numbers: StackNumber[];
  time_ms: number | null;
  limit: string | null;
  /** What that limit is, in a line. */
  limit_says?: string | null;
  /** What the row's numbers are; each number has its own. */
  kind?: StackNumber["kind"] | null;
  /** Said of this row alone, such as a pass that does not fit in memory. */
  note?: string | null;
  /** The equation with this design's numbers in it. */
  equation: string | null;
  /** The page of Circuits that draws it. */
  page: string;
  limits_token?: boolean;
  /** The step the rest of the page is about. */
  chosen?: boolean;
  /** Why this step cannot run here. */
  refused?: string;
}
export interface StackAnswer { ok: boolean; kind?: "estimate" | "simulation"; rows?: StackRow[]; sentence?: string; helps?: string | null; note?: string | null; split_note?: string | null; cli?: string; reason?: string; fix?: Array<Record<string, unknown>>; engine_can?: boolean }

async function ask<T>(path: string, body: unknown, signal: AbortSignal): Promise<T> {
  const res = await fetch(`/api/workbench/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!res.ok) throw new Error(((await res.json().catch(() => null)) as { error?: string } | null)?.error ?? `${res.status} ${res.statusText}`);
  return res.json();
}
export const fetchStack = (state: Partial<Thread>, by: "estimate" | "run" | "passes", signal: AbortSignal) => ask<StackAnswer>("stack", { state, by }, signal);
export const fetchStackHelp = (state: Partial<Thread>, signal: AbortSignal) => ask<{ ok: boolean; helps?: string | null }>("order", { state }, signal).then((r) => r.helps ?? null);
