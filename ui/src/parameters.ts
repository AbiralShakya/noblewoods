/** A design's settings: what they are called, where they are set, and how each one is swept. */
import type { Assumption } from "./types";
import type { MenuGroup } from "./components/ui/primitives";
import { readPath, withCurrent } from "./config";
import { designHwId, type SweepSpec } from "./designDoc";

const FRIENDLY_NAMES: Record<string, string> = {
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

/** Set in the strip above the workspace. */
const STRIP_PATHS = new Set(["workload.model", "workload.phase", "workload.context", "workload.batch"]);

/** What the Parameters panel lists: everything the strip does not already set. */
export const panelGroups = (settings: Assumption[]) => grouped(settings.filter((a) => !STRIP_PATHS.has(a.path)));

/** A bundled chip states its own hardware and runs as one chip, so the strip holds every setting it has. */
export const isChipSpec = (yaml: string) => designHwId(yaml).startsWith("chip:");

/** The values to try for a setting. Empty where there is no telling what a sensible range is. */
export function sweepValuesFor(a: Assumption): Array<number | string> {
  if (a.options?.length) return a.options.filter((o): o is number | string => typeof o !== "boolean");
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

/** The Sweep tab's menu: every setting that can be swept, with what one step of it does where that is known. */
export function sweepMenu(settings: Assumption[]): MenuGroup[] {
  return grouped(settings.filter((a) => a.sweepable !== false && !["workload.model", "workload.phase"].includes(a.path) && sweepValuesFor(a).length > 1))
    .map((g) => ({
      label: g.name,
      // "fold pipelining none→pipelined: +49% tok/s" starts with the name the option already has.
      options: g.items.map((a) => ({ value: a.path, label: cleanLabel(a.path, a.label), sub: a.impact_label?.replace(/^.*?(\S+→)/, "$1") })),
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
