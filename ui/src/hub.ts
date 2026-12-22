import type { ModelEntry } from "./types";
import type { MenuLookup } from "./components/ui/primitives";

/*
 * Hugging Face names and links, recognized before the server is asked. vlsr/model_import.py (find_reference) reads a
 * prompt by the same rules; the server alone decides whether a reference is valid.
 */

const REFERENCE = /(?<!\S)["'(<]*((?:https?:\/\/|huggingface\.co\/)[^\s"'<>)]+|[A-Za-z0-9][\w.-]*\/[\w.-]+(?:@[\w./-]+)?)/gi;
const NOT_A_MODEL = /^(?:batch|context|ctx|tp|pp|prefill|decode|int|bf|fp|nvfp|mxfp|hbm|ddr|lpddr|gddr|tok|tokens?|[abh]\d|mi\d|tpu|nw\d)[\w.]*(?:-\w+)?$/i;

const isLink = (text: string) => /^(?:https?:\/\/|huggingface\.co\/)/i.test(text);

/** Tells "org/repo" from "prefill/decode", "int8/bf16" and "A100/H100". */
function namedLikeAModel(text: string): boolean {
  const [owner, name = ""] = text.split("@")[0].split("/");
  return /[A-Za-z]{2}/.test(owner) && /[-_.\d]/.test(name) && name.length >= 3 && !NOT_A_MODEL.test(owner) && !NOT_A_MODEL.test(name);
}

export interface HubMention { text: string; start: number; end: number }

/** The first Hugging Face link or org/repo name in a prompt. */
export function findHubRef(prompt: string): HubMention | null {
  for (const m of prompt.matchAll(REFERENCE)) {
    const text = m[1].replace(/[.,;:?!]+$/, "");
    if (!isLink(text) && !namedLikeAModel(text)) continue;
    const start = m.index + m[0].length - m[1].length;
    return { text, start, end: start + text.length };
  }
  return null;
}

/** What typing in the model menu asks to import: a link, an org/repo name or a config.json path. */
export function importable(query: string): string | null {
  const q = query.trim();
  if (!q || /\s/.test(q)) return null;
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(q) || isLink(q) || /^[\w.-]+\/[\w.-]+(?:@\S+)?\/*$/.test(q) || /\.json$/i.test(q) ? q : null;
}

/** A link as the name it stands for: "org/repo", with the revision unless that is the main one. */
export const hubName = (ref: string) =>
  ref.replace(/^https?:\/\//i, "").replace(/^huggingface\.co\//i, "").replace(/[?#].*$/, "").replace(/\/(?:tree|blob|resolve)\/main(?:\/.*)?$/, "").replace(/\/+$/, "");

/** Lets a model menu bring in what a typed link or org/repo names. */
export const hubLookup = (run: MenuLookup["run"]): MenuLookup =>
  ({ placeholder: "Filter, or paste a Hugging Face link", hint: "Paste org/repo to import it.", accepts: importable, nameOf: hubName, run });

/** "org/repo" and the revision a reference names, for matching against models already here. */
function parts(ref: string): { repo: string; revision?: string } {
  const path = ref.replace(/^https?:\/\//i, "").replace(/^huggingface\.co\//i, "").replace(/[?#].*$/, "").replace(/\/+$/, "");
  const [owner, name = "", page, revision] = path.split("/");
  const [repo, at] = [name.split("@")[0], path.match(/@(.+)$/)?.[1]];
  return { repo: `${owner}/${repo}`.toLowerCase(), revision: at ?? (page ? revision : undefined) };
}

/** The model a reference names when it is already in the list. Another revision of it is another model. */
export function modelForRef(ref: string, models: ModelEntry[]): ModelEntry | undefined {
  const { repo, revision } = parts(ref);
  return models.find((m) => m.hf_repo?.toLowerCase() === repo && (!revision || revision === "main" || revision === m.revision));
}

/** "org/repo" for a model id that carries its commit. */
export const shortHubId = (id: string) => id.replace(/@[0-9a-f]{40}$/, "");
