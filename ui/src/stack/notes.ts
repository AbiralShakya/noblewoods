import type { Note } from "./types";

/** The chapter each step sits in. */
export const GROUPS: Record<string, string> = { account: "Circuit to token", circuit: "Circuit to token", follow: "Circuit to token", architecture: "Model", wire: "Circuits", lowswing: "Circuits", clock: "Circuits", gating: "Circuits", mac: "Compute", array: "Compute", hierarchy: "Memory", cells: "Memory", interposer: "Packaging", package: "Packaging", die: "Packaging", heat: "Packaging", collectives: "Many chips", parallel: "Many chips", model: "Whole step", token: "Whole step" };

const files = import.meta.glob<{ note: Note }>("./notes/*.ts", { eager: true });
/** Design notes by step. */
export const NOTES: Record<string, Note> = Object.fromEntries(Object.entries(files).map(([path, m]) => [path.replace(/^.*\/|\.ts$/g, ""), m.note]));
