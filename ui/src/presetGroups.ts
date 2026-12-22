import type { HardwarePreset, ModelEntry } from "./types";
import type { MenuGroup } from "./components/ui/primitives";

/** The featured models, with the rest one click or a search away. */
export function modelGroups(models: ModelEntry[]): MenuGroup[] {
  const option = (m: ModelEntry) => ({
    value: m.id,
    label: m.name.replace(/\s*\(.*\)/, ""),
    sub: [m.kind, m.params_b != null ? `${m.params_b >= 10 ? Math.round(m.params_b) : m.params_b >= 1 ? Number(m.params_b.toFixed(1)) : m.params_b}B` : ""].filter(Boolean).join(" · "),
    keywords: [m.id, m.name, ...(m.aliases ?? [])].join(" "),
  });
  const featured = models.filter((m) => m.featured);
  if (!featured.length) return [{ label: "", options: models.map(option) }];
  return [
    { label: "", options: featured.map(option) },
    { label: "More models", options: models.filter((m) => !m.featured).map(option), collapsed: true },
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
