import type { Answer } from "./data";

/** The engine's answers of this browser, so that a design seen before is on screen at once. They are marked as an earlier run until the engine has answered again. */
const KEY = "vlsr.workbench.runs", MOST = 24;
export interface Kept { of: string; at: number; answer: Answer }
const all = (): Kept[] => { try { const x = JSON.parse(localStorage.getItem(KEY) ?? "[]"); return Array.isArray(x) ? x : []; } catch { return []; } };
export const recall = (of: string): Kept | null => all().find((k) => k.of === of && k.answer?.ok && Array.isArray(k.answer.rows)) ?? null;
export function keep(of: string, answer: Answer) {
  try { localStorage.setItem(KEY, JSON.stringify([{ of, at: Date.now(), answer }, ...all().filter((k) => k.of !== of)].slice(0, MOST))); } catch { /* full or not allowed: the engine answers anyway */ }
}
