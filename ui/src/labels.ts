import { readPath } from "./config";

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
