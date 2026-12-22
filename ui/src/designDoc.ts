import { stringify } from "yaml";
import type { Assumption, BranchAlt, HardwarePreset, UnmodeledConstraint } from "./types";
import { applyOverrides, readPath, setPath, type Override } from "./config";

export type SweepSpec = { param: string; values: Array<number | string> } | null;

/** Everything that defines one design tab. It lives on the tab, so switching or closing tabs can never mix designs. */
export interface DesignDoc {
  /** The configuration the tab was opened from. Opening the same one again keeps the tab's edits. */
  source: string;
  baseYaml: string;
  overrides: Override[];
  fieldOrigins: Record<string, string>;
  sweepSpec: SweepSpec;
  branches: BranchAlt[];
  unmodeled: Array<UnmodeledConstraint | string>;
  /** Text typed in the configuration editor and not applied yet. */
  yamlDraft: string | null;
}

export interface Workload {
  model: string;
  phase: string;
  context: number;
  batch?: number;
}

export function newDesignDoc(yaml: string, init: Partial<Omit<DesignDoc, "source" | "baseYaml">> = {}): DesignDoc {
  return { source: yaml, baseYaml: yaml, overrides: [], fieldOrigins: {}, sweepSpec: null, branches: [], unmodeled: [], yamlDraft: null, ...init };
}

export function effectiveYamlOf(doc: DesignDoc): string {
  return applyOverrides(doc.baseYaml, doc.overrides);
}

/** Where each stated value came from, for the server to label it with. */
export function originsOf({ fieldOrigins, overrides }: Pick<DesignDoc, "fieldOrigins" | "overrides">): Record<string, string> {
  const o: Record<string, string> = { ...fieldOrigins };
  for (const ov of overrides) o[ov.origin === "asserted" ? `asserted.${ov.path}` : ov.path] = ov.origin;
  for (const ov of overrides) if (ov.origin === "asserted") o[ov.path] = "asserted";
  return o;
}

export function isEdited(doc: DesignDoc): boolean {
  return doc.overrides.length > 0 || doc.baseYaml !== doc.source || doc.yamlDraft !== null;
}

/** The preset a configuration builds on, or "custom" when it states its hardware inline. */
export function designHwId(yaml: string): string {
  const hw = readPath(yaml, "hardware");
  if (typeof hw === "string" && hw) return hw;
  const ext = hw && typeof hw === "object" ? (hw as Record<string, unknown>).extends : undefined;
  return typeof ext === "string" && ext ? ext : "custom";
}

export function withWorkload(yaml: string, w: Workload): string {
  let y = setPath(yaml, "workload.model", w.model);
  y = setPath(y, "workload.phase", w.phase);
  if (w.batch !== undefined) y = setPath(y, "workload.batch", w.batch);
  return setPath(y, "workload.context", w.context);
}

/** A preset as it ships, at the given workload: the same point the comparison evaluates for it. */
export function presetYaml(preset: HardwarePreset, w: Workload): string {
  const isChip = preset.id.startsWith("chip:");
  const isFabric = !isChip && (preset.id.startsWith("fabric_") || preset.category === "fabric");
  const formats = preset.supported_formats ?? [];
  const needsBf16 = !isFabric && formats.includes("bf16") && !formats.includes("int8");
  const pp = preset.default_pp ?? 1;
  return stringify({
    hardware: { extends: preset.id },
    workload: {
      model: w.model,
      phase: w.phase,
      batch: w.batch ?? 1,
      context: w.context,
      // A reference chip runs as the one chip its spec states.
      ...(isChip ? {} : { parallelism: { tp: preset.default_tp ?? (isFabric ? 4 : 1), ...(pp > 1 ? { pp } : {}) } }),
      ...(needsBf16 ? { precision: { weights: "bf16", activations: "bf16", kv_cache: "bf16", compute: "bf16" } } : {}),
    },
  }, { lineWidth: 0 });
}

/**
 * The sensitivity pass returns the parameters sorted by impact. Keep the rows where they already are on screen and only
 * take the new values, so nothing moves under the cursor when it arrives.
 */
export function mergeAssumptions(shown: Assumption[], ranked: Assumption[]): Assumption[] {
  const key = (a: Assumption) => a.path ?? a.label;
  const position = new Map(shown.map((a, i) => [key(a), i]));
  const at = (a: Assumption) => position.get(key(a)) ?? shown.length;
  return [...ranked].sort((a, b) => at(a) - at(b));
}
