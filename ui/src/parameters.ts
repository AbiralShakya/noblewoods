/** A design's settings: what they are called, where they are set, and how each one is swept. */
import type { Assumption, ModelEntry, SweepValue } from "./types";
import type { MenuGroup } from "./components/ui/primitives";
import { fmtContext, readPath, withCurrent } from "./config";
import { designHwId, type SweepSpec } from "./designDoc";
import { limitBadge } from "./feasibility";

const FRIENDLY_NAMES: Record<string, string> = {
  "hardware.extends": "Hardware",
  "workload.model": "Model",
  "workload.batch": "Batch size",
  "workload.context": "Context length",
  "workload.phase": "Phase",
  "workload.build.gdn_chunk_size": "GDN chunk length",
  "workload.parallelism.tp": "Tensor parallel",
  "workload.parallelism.pp": "Pipeline parallel",
  "hardware.logic.array_count": "Matrix arrays / die",
  "hardware.logic.fold_pipelining": "Fold pipelining",
  "hardware.logic.weight_load_mode": "Weight load mode",
  "hardware.logic.weight_load_rows_per_cycle": "Weight rows / cycle",
  "hardware.logic.partial_sum_unit": "Partial-sum unit",
  "hardware.logic.vector_banks_per_array": "Vector banks / array",
  "hardware.logic.split_reduction": "Split reduction",
  "options.weight_prefetch.speculate_gathers": "Speculative prefetch",
  "options.weight_prefetch.hit_rate": "Prefetch hit rate",
};

export function cleanLabel(path: string, label: string) {
  if (FRIENDLY_NAMES[path]) return FRIENDLY_NAMES[path];
  if (!label.includes(".") && !label.includes("_")) return label;
  const tail = label.split(".").slice(-1)[0].replace(/_/g, " ");
  return tail.charAt(0).toUpperCase() + tail.slice(1);
}

function groupFor(path: string): string {
  if (path.startsWith("workload.")) return "Workload";
  if (path.includes("logic.") || path.includes("matrix") || path.includes("vector")) return "Microarchitecture";
  if (path.startsWith("options.weight_prefetch") || path.includes("memory") || path.includes("hbm") || path.includes("sram")) return "Memory & prefetch";
  return "Other";
}

const GROUP_ORDER = ["Workload", "Microarchitecture", "Memory & prefetch", "Other"];

/** Settings by group, each path once, in the order the groups are read. */
function grouped(settings: Assumption[]): Array<{ name: string; items: Assumption[] }> {
  const seen = new Set<string>();
  const map = new Map<string, Assumption[]>();
  for (const a of settings) {
    if (!a.path || seen.has(a.path) || a.path.includes("clock_handoff") || a.path === "hardware.extends") continue;
    seen.add(a.path);
    const g = groupFor(a.path);
    map.set(g, [...(map.get(g) ?? []), a]);
  }
  return GROUP_ORDER.filter((g) => map.has(g)).map((name) => ({ name, items: map.get(name)! }));
}

/** Set in the strip above the workspace, in this order. */
const STRIP_PATHS = ["workload.model", "workload.phase", "workload.context", "workload.batch"];

/** Whether a setting is part of the workload that every design has. */
export const isStripSetting = (path: string) => STRIP_PATHS.includes(path);

/** What the Parameters panel lists: everything the strip does not already set. */
export const panelGroups = (settings: Assumption[]) => grouped(settings.filter((a) => !isStripSetting(a.path)));

/** A bundled chip states its own hardware and runs as one chip, so the strip holds every setting it has. */
export const isChipSpec = (yaml: string) => designHwId(yaml).startsWith("chip:");

/* ---------------- Sweeps ---------------- */

/** Values one request takes on every server, and models a comparison opens with at most. */
export const MAX_SWEEP = 12;

export type SweepMetric = "tokens_per_s" | "energy_mj_per_token" | "system_power_w";

/** What a sweep measures at every value. */
export const SWEEP_METRICS: Array<{ id: SweepMetric; label: string; unit: string; better: "high" | "low"; digits: number }> = [
  { id: "tokens_per_s", label: "tok/s", unit: "tok/s", better: "high", digits: 1 },
  { id: "energy_mj_per_token", label: "mJ/tok", unit: "mJ/tok", better: "low", digits: 2 },
  { id: "system_power_w", label: "System W", unit: "W (system)", better: "low", digits: 1 },
];

/** The values to try for a setting. Empty where there is no telling what a sensible range is. */
export function sweepValuesFor(a: Assumption): SweepValue[] {
  if (a.options?.length) return a.options;
  const v = typeof a.value === "number" ? a.value : Number(a.value);
  if (!Number.isFinite(v) || v === 0) return [];
  if (a.min != null && a.max != null) {
    const n = 7;
    return Array.from({ length: n }, (_, i) => +(a.min! + ((a.max! - a.min!) * i) / (n - 1)).toPrecision(4));
  }
  const ints = Number.isInteger(v) && Math.abs(v) >= 1;
  return [0.25, 0.5, 0.75, 1, 1.5, 2, 4].map((f) => (ints ? Math.max(1, Math.round(v * f)) : +(v * f).toPrecision(4)))
    .filter((x, i, arr) => arr.indexOf(x) === i);
}

/** The models to compare on a design when none were named: the featured ones, whatever was imported, and its own. */
export function modelsToSweep(models: ModelEntry[], current: string): string[] {
  const imported = models.filter((m) => m.imported).reverse();      // the newest first
  const featured = models.filter((m) => m.featured && !m.imported);
  const others = featured.length ? featured : models.filter((m) => !m.imported).slice(0, 4);
  return [...new Set([current, ...others.map((m) => m.id), ...imported.map((m) => m.id)])].filter(Boolean).slice(0, MAX_SWEEP);
}

/** Said in the menu for settings whose values are compared side by side, where no single step stands for them. */
const SWEEP_HINT: Record<string, string> = {
  "workload.model": "Featured and imported models on this design",
  "workload.phase": "Decode and prefill side by side",
};

/** What one step of a setting does: "1→2: +72% tok/s", "4→8: Topology". */
function stepHint(a: Assumption): string | undefined {
  // "fold pipelining none→pipelined: +49% tok/s" starts with the name the option already has.
  const step = a.impact_label?.replace(/^.*?(\S+→)/, "$1");
  const said = step && a.impact_category ? step.replace(/:.*$/, `: ${limitBadge(a.impact_category)}`) : step;
  return a.path === "workload.context" ? said?.replace(/\d{3,}/g, (n) => fmtContext(Number(n))) : said;
}

/**
 * The Sweep tab's menu: every setting that can be swept, with what one step of it does where that is known. The settings
 * of the strip come first, in its order.
 */
export function sweepMenu(settings: Assumption[]): MenuGroup[] {
  const rank = (a: Assumption) => (STRIP_PATHS.indexOf(a.path) + 1) || STRIP_PATHS.length + 1;
  return grouped(settings.filter((a) => a.sweepable !== false && sweepValuesFor(a).length > 1).sort((a, b) => rank(a) - rank(b)))
    .map((g) => ({
      label: g.name,
      options: g.items.map((a) => ({
        value: a.path,
        label: cleanLabel(a.path, a.label),
        sub: SWEEP_HINT[a.path] ?? stepHint(a),
      })),
    }));
}

/** What the Sweep tab shows until a setting is picked: batch, or for prefill the prompt length. */
export function defaultSweep(yaml: string): NonNullable<SweepSpec> {
  if (readPath(yaml, "workload.phase") === "prefill") {
    return { param: "workload.context", values: withCurrent([512, 1024, 2048, 4096, 8192], readPath(yaml, "workload.context")) };
  }
  // Chips that only have SRAM run out of it at larger batches.
  const sramOnly = /wafer_sram|sram_mesh|groq/i.test(designHwId(yaml));
  return { param: "workload.batch", values: withCurrent(sramOnly ? [1, 2, 4, 8] : [1, 2, 4, 8, 16, 32, 64], readPath(yaml, "workload.batch")) };
}

/** Names, modes and on/off have no scale between them, so they are compared row by row and never joined by a line. */
export const isCategorical = (values: readonly SweepValue[]) => values.some((v) => typeof v !== "number");

/** Ids the page has names for. */
export interface Names {
  /** The id the menus use for a model a configuration names, perhaps by its file. */
  modelId: (stated: string) => string;
  model: (id: string) => string;
  design: (id: string) => string;
}

/** What the design has now. The configuration says it as soon as it changes; `settings` fill in what it leaves out. */
export function currentValue(param: string, yaml: string, names: Pick<Names, "modelId">, settings: Assumption[] = []): SweepValue | undefined {
  if (param === "hardware.extends") return designHwId(yaml);
  const v = readPath(yaml, param) ?? settings.find((a) => a.path === param)?.value;
  if (v == null || typeof v === "object") return undefined;
  return param === "workload.model" ? names.modelId(String(v)) : (v as SweepValue);
}

/**
 * What the Sweep tab shows: the sweep that was asked for, or else the default one. A comparison of names always has the
 * design's own among them, so that the numbers above it are one of its rows.
 */
export function activeSweep(spec: SweepSpec, yaml: string, names: Pick<Names, "modelId">): NonNullable<SweepSpec> {
  if (!spec?.values.length) return defaultSweep(yaml);
  return isCategorical(spec.values) ? { ...spec, values: withCurrent(spec.values, currentValue(spec.param, yaml, names)) } : spec;
}

/** A swept value as the figure, its tooltip and the strip name it. */
export function valueName(param: string, value: SweepValue, names: Names): string {
  if (param === "workload.model") return names.model(String(value));
  if (param === "hardware.extends") return names.design(String(value));
  if (param === "workload.context" && typeof value === "number") return fmtContext(value);
  if (param === "workload.phase") return value === "prefill" ? "Prefill" : value === "decode" ? "Decode" : String(value);
  return typeof value === "boolean" ? (value ? "On" : "Off") : String(value);
}

/** Which of the swept values the design has, in the words of a caption: "at batch 1", "with Qwen3-8B". */
export function atValue(param: string, name: string, label: string): string {
  if (param === "workload.model") return `with ${name}`;
  if (param === "workload.phase") return `in ${name.toLowerCase()}`;
  if (param === "workload.context") return `at ${name} context`;
  return param === "workload.batch" ? `at batch ${name}` : `${label} ${name}`;
}

/** A setting of the strip while the chart below runs through its values. */
export interface Swept {
  param: string;
  /** "Swept 1–64", "Swept 5 models". */
  text: string;
  /** The same for a control too narrow for it. */
  short?: string;
  /** Every value, and the one the design has. */
  title: string;
}

/** What the strip says in place of a setting being swept, or null where the strip does not hold it. */
export function sweptSetting(spec: SweepSpec, yaml: string, names: Names): Swept | null {
  if (!spec || !isStripSetting(spec.param)) return null;
  const { param, values } = spec;
  const said = values.map((v) => valueName(param, v, names));
  const now = currentValue(param, yaml, names);
  const label = cleanLabel(param, param);
  return {
    param,
    // The phase control has no label beside it, so the text says which setting it is.
    text: param === "workload.model" ? `Swept ${values.length} model${values.length === 1 ? "" : "s"}`
      : param === "workload.phase" ? "Phase swept"
      : `Swept ${said.length > 3 ? `${said[0]}–${said[said.length - 1]}` : said.join(", ")}`,
    short: param === "workload.model" ? `${values.length} swept` : undefined,
    title: `${label} is swept in the chart below: ${said.join(", ")}.${now === undefined ? "" : ` The design itself runs ${atValue(param, valueName(param, now, names), label)}.`}`,
  };
}
