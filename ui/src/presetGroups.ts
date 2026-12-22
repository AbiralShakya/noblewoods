import type { HardwarePreset, ModelEntry } from "./types";
import type { MenuGroup } from "./components/ui/primitives";

const billions = (n: number) =>
  n >= 1000 ? `${Number((n / 1000).toFixed(1))}T` : n >= 10 ? `${Math.round(n)}B` : n >= 1 ? `${Number(n.toFixed(1))}B` : n >= 0.1 ? `${n}B` : `${Number((n * 1000).toFixed(1))}M`;

/** "MoE · MLA · 671B, 38B active": what decides a model's compute and memory, in one line. */
export function modelFacts(m: ModelEntry): string {
  const size = m.params_b != null ? billions(m.params_b) : "";
  const active = m.is_moe && m.params_b != null && m.active_params_b != null ? `, ${billions(m.active_params_b)} active` : "";
  return [m.kind, size + active].filter(Boolean).join(" · ");
}

/** The featured models and any imported ones, with the rest one click or a search away. */
export function modelGroups(models: ModelEntry[]): MenuGroup[] {
  const option = (m: ModelEntry) => ({
    value: m.id,
    label: m.name.replace(/\s*\(.*\)/, ""),
    sub: modelFacts(m),
    keywords: [m.id, m.name, m.lab, m.hf_repo, ...(m.aliases ?? [])].filter(Boolean).join(" "),
  });
  const imported = models.filter((m) => m.imported);
  const bundled = models.filter((m) => !m.imported);
  const featured = bundled.filter((m) => m.featured);
  return [
    { label: "", options: (featured.length ? featured : bundled).map(option) },
    { label: "Imported", options: imported.map(option) },
    { label: "More models", options: featured.length ? bundled.filter((m) => !m.featured).map(option) : [], collapsed: true },
  ].filter((g) => g.options.length > 0);
}

/** Hardware presets under one heading per kind, so no row has to repeat what it is. */
export function presetGroups(presets: HardwarePreset[]): MenuGroup[] {
  const kind = (h: HardwarePreset) =>
    h.llm_ready === false ? "Datasheet only" : h.kind === "chip" ? "Reference chips" : h.id.startsWith("fabric_") ? "Exploratory fabrics (45 nm)" : "Commercial accelerators";
  return ["Reference chips", "Exploratory fabrics (45 nm)", "Commercial accelerators", "Datasheet only"]
    .map((label) => ({
      label,
      options: presets.filter((h) => kind(h) === label).map((h) => ({
        value: h.id, label: h.name, disabled: h.llm_ready === false, sub: h.llm_ready === false ? h.compatibility_note ?? undefined : undefined,
      })),
    }))
    .filter((g) => g.options.length > 0);
}
