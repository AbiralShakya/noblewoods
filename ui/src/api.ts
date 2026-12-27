import type {
  Assumption, CompileResponse, EvaluateResponse, ExtractResponse, FrontierResponse, Health, ModelEntry, PresetsResponse, SweepResponse, SweepValue, VerifyEvent,
} from "./types";

async function detail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (typeof body?.error === "string") return body.error;
    if (Array.isArray(body?.detail)) return body.detail.map((d: { msg?: string }) => d.msg ?? String(d)).join("; ");
  } catch {
    /* fall through */
  }
  return `${res.status} ${res.statusText}`;
}

async function post<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw new Error(await detail(res));
  return (await res.json()) as T;
}

export async function getHealth(): Promise<Health> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await detail(res));
  return res.json();
}

export async function getPresets(): Promise<PresetsResponse> {
  const res = await fetch("/api/presets");
  if (!res.ok) throw new Error(await detail(res));
  const p = (await res.json()) as Partial<PresetsResponse>;
  return {
    hardware_presets: p.hardware_presets ?? [],
    default_compare_chips: p.default_compare_chips,
    chip_formats: p.chip_formats,
    known_results: p.known_results,
    local_presets: p.local_presets ?? [],
    models: p.models ?? [],
    starter_scenes: p.starter_scenes ?? [],
  };
}

export class ImportError extends Error {
  constructor(message: string, readonly code?: string, readonly retryable = false) { super(message); }
}

/** Read a Hugging Face model's configuration by name or link. The server keeps it until it stops. */
export async function importModel(source: string, signal?: AbortSignal): Promise<ModelEntry> {
  let res: Response;
  try {
    res = await fetch("/api/import-model", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source }), signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ImportError("The VLSR server can't be reached", "server", true);
  }
  const body = (await res.json().catch(() => null)) as { model?: ModelEntry; error?: string; code?: string; retryable?: boolean } | null;
  if (res.ok && body?.model?.id) return body.model;
  throw new ImportError(body?.error ?? `The import failed (HTTP ${res.status})`, body?.code, body?.retryable ?? res.status >= 500);
}

export function evaluate(
  config_yaml: string,
  field_origins: Record<string, string>,
  signal?: AbortSignal,
  include_sensitivity = false,
): Promise<EvaluateResponse> {
  return post("/api/evaluate", {
    config_yaml,
    field_origins,
    include_sensitivity,
    include_floorplan: true,
    include_memory_table: true,
    thermal_mode: "fast",
    check_fixes: true,
  }, signal);
}

/** Every table of one step as CSV and JSON, zipped: what `vlsr roofline --data` writes. */
export async function stepData(config_yaml: string): Promise<Blob> {
  const res = await fetch("/api/data", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ config_yaml }) });
  if (!res.ok) throw new Error(await detail(res));
  return res.blob();
}

export function sensitivity(
  config_yaml: string,
  field_origins: Record<string, string>,
  signal?: AbortSignal,
): Promise<{ ok: boolean; cache_key: string; assumptions_card: Assumption[] }> {
  return post("/api/sensitivity", {
    config_yaml,
    field_origins,
    include_sensitivity: true,
    include_floorplan: false,
    include_memory_table: false,
    thermal_mode: "fast",
  }, signal);
}

export function sweep(
  config_yaml: string,
  param: string,
  values: SweepValue[],
  signal?: AbortSignal,
): Promise<SweepResponse> {
  return post("/api/sweep", { config_yaml, param, values }, signal);
}

export function compilePrompt(
  prompt: string,
  current_config_yaml: string,
  provider: string,
  api_key: string | null,
  model: string | null,
): Promise<CompileResponse> {
  return post("/api/compile-prompt", {
    prompt, current_config_yaml, provider, api_key, model,
    validate: false,     // the workbench evaluates the same configuration next
  });
}

export async function extractDoc(args: {
  file?: File | null;
  text?: string;
  kind: string;
  apiKey?: string;
  provider?: string;
}): Promise<ExtractResponse> {
  const form = new FormData();
  if (args.file) form.append("file", args.file);
  if (args.text) form.append("text", args.text);
  form.append("kind", args.kind);
  if (args.apiKey) form.append("api_key", args.apiKey);
  if (args.provider) form.append("provider", args.provider);
  const res = await fetch("/api/extract-doc", { method: "POST", body: form });
  if (!res.ok) throw new Error(await detail(res));
  return res.json();
}

export async function saveLocalPreset(body: { name: string; kind: string; yaml: string }): Promise<{ ok: boolean; id?: string; path?: string; error?: string }> {
  return post("/api/local-presets", body);
}

/** A model's config.json given as text, added to the models as an import from Hugging Face is. */
export const importConfig = (text: string, name: string): Promise<{ model: ModelEntry }> => post("/api/import-config", { text, name });

/** Streams Tier-2 verification events from the SSE endpoint. */
export async function verify(
  config_yaml: string,
  backend: string,
  onEvent: (ev: VerifyEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ config_yaml, backend }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await detail(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = chunk
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      try {
        onEvent(JSON.parse(data) as VerifyEvent);
      } catch {
        onEvent({ stage: "progress", message: data });
      }
    }
  }
}

/**
 * A browser opens six connections to a server. Each chip of a comparison holds one for as long as the engine runs, so two at a time: the
 * rest stay free for what somebody is waiting for on the same page.
 */
const AT_ONCE = 2;
let running = 0;
const waiting: Array<() => void> = [];
export async function inTurn<T>(ask: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  // A place is handed on, not given back and taken again. One that is given up while it waits has none to hand on.
  if (running >= AT_ONCE) await new Promise<void>((go, no) => {
    waiting.push(go);
    signal?.addEventListener("abort", () => { const at = waiting.indexOf(go); if (at >= 0) { waiting.splice(at, 1); no(signal.reason); } }, { once: true });
  });
  else running++;
  try { signal?.throwIfAborted(); return await ask(); }
  finally { const next = waiting.shift(); if (next) next(); else running--; }
}

export function frontier(
  body: {
    model: string;
    phase: string;
    context: number;
    tp?: number;
    batches?: number[];
    chips?: string[];
    custom_chip_name?: string | null;
    custom_chip_yaml?: string | null;
  },
  signal?: AbortSignal,
): Promise<FrontierResponse> {
  return inTurn(() => post<FrontierResponse>("/api/frontier", body, signal), signal);
}
