import { readPath } from "./config";

/** "INT8, BF16 cache" in words: the cache is the one of keys and values. */
export const formatWords = (text: string) => text.replace(/^(\w+), (\w+) cache$/, "$1, keys and values in $2");

/** What sets the time, in words. The engine names a path by its two ends in the hardware description. */
export function partName(label: string): string {
  const path = /^interconnect \((.+)\)$/i.exec(label)?.[1];
  if (/^kernel launch \/ host$/i.test(label)) return "Launching kernels from the host";
  if (!path) return label;
  if (/^logic controller to bank$/i.test(path)) return "Bus across the die, from the HBM controllers";
  const pins = /^(\S+) dq$/i.exec(path);
  return pins ? `${pins[1].toUpperCase()} pin rate` : /^collective/i.test(path) ? "Links between chips" : label;
}

/** Row name of a memory level. The engine names a level by its key in the chip file. */
export function memoryLevelName(tier: string): string {
  const registers = /^mxu stationary registers \((\w+)\)$/i.exec(tier);
  if (registers) return `Weight registers in the ${registers[1].toUpperCase()} arrays`;
  const known: Record<string, string> = {
    local: "Local SRAM, at the arrays", sram_local: "Local SRAM, at the arrays", sram: "Shared SRAM", smem: "SRAM of the shader cores", lds: "SRAM of the compute units (LDS)",
    l1: "L1 cache", l2: "L2 cache", infinity_cache: "Infinity Cache", vmem: "Vector memory (VMEM)", dram: "DRAM", hbm: "HBM", hbm3: "HBM", lpddr: "LPDDR", gddr6: "GDDR6", memoryx: "MemoryX, off the wafer",
  };
  return known[tier.toLowerCase()] ?? tier.replace(/_/g, " ");
}

/** Row name of an operand-ingress rate. The group already names the unit, so only the number format sets rows apart. */
export function operandIngressLabel(path: string): string {
  const [head, tail = ""] = path.split("operand_ingress_bytes_per_s");
  const unit = head.replace(/^hardware\.(compute\.)?/, "").replace(/\.$/, "");
  const format = tail.replace(/^_by_format/, "").replace(/^\./, "");
  const words = (s: string) => s.replace(/[._]/g, " ").trim().toUpperCase();
  return ["Operand ingress", unit === "mxu" || unit === "vpu" ? "" : words(unit), words(format)].filter(Boolean).join(" · ");
}

/**
 * Said when a design selects the ASAP7 process pack and nothing in it can use it: a pack applies only to a compute die
 * whose own node is asap7, and every bundled fabric states a 45 nm one.
 */
export function processNote(yaml: string): string | null {
  const pack = readPath(yaml, "hardware.process");
  if (typeof pack !== "string" || pack.toLowerCase() !== "asap7") return null;
  const base = readPath(yaml, "hardware.extends");
  if (typeof base !== "string" || !base.startsWith("fabric_")) return null;
  const dies = readPath(yaml, "hardware.dies");
  if (Array.isArray(dies) && dies.some((d) => String((d as { node?: unknown } | null)?.node).toLowerCase() === "asap7")) return null;
  return "ASAP7 has no effect on this fabric. Its compute die is 45 nm, so these are the 45 nm results.";
}
