import type { HardwarePreset } from "./types";
import type { MenuGroup } from "./components/ui/primitives";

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
