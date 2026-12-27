import { fmtNum } from "./config";
import type { ChipFormat, FrontierPoint } from "./types";

/** One of our designs in another number format than its chip file states is `chip:NAME@FORMAT` in a comparison. */
export const chipOf = (id: string) => id.split("@")[0];
export const formatOf = (id: string) => id.split("@")[1] ?? "";
export const inFormat = (id: string, format: string) => (format ? `${chipOf(id)}@${format}` : chipOf(id));

/** "nw45_vlsr3, BF16" for `chip:nw45_vlsr3@bf16`. */
export function formatName(name: string, id: string, formats: ChipFormat[] | undefined): string {
  const f = formatOf(id);
  return f ? `${name}, ${(formats?.find((x) => x.id === f)?.label ?? f).split(" ")[0]}` : name;
}

export interface Quality { short: string; long: string; known: boolean }

/** What is known of the model's quality in a format. A measurement on one model says nothing about another. */
export function qualityOf(format: ChipFormat | undefined, model: string, modelName: (id: string) => string): Quality | null {
  if (!format) return null;
  const { status, text, model: about } = format.quality;
  if (status === "reference") return { short: "reference", long: "BF16 is the format the quality of the others is measured against.", known: true };
  const same = model === about;
  if (status === "measured") {
    const ppl = /perplexity ([\d.]+) against ([\d.]+)/.exec(text);
    const said = ppl ? `perplexity ${ppl[1]} (BF16 ${ppl[2]})` : text.replace(/^measured: /, "");
    return same ? { short: `measured, ${said}`, long: `${text.replace(/^m/, "M")}.`, known: true }
      : { short: "not verified on this model", long: `Not verified on this model. On ${modelName(about)}: ${text}.`, known: false };
  }
  return { short: "not verified on this model", long: same ? `${text.replace(/^unverified/, "Not verified")}.` : `Not verified on this model. For ${modelName(about)} the record says: ${text.replace(/^unverified/, "not verified")}.`, known: false };
}

/** What the format changes in silicon, and how sure its speed is. The die outline of the chip file does not move. */
export function formatFacts(p: FrontierPoint | null | undefined): string | null {
  if (!p) return null;
  const mm2 = p.format_array_mm2, other = p.format_other;
  return [
    mm2 == null || Math.abs(mm2) < 0.05 ? "Array area unchanged" : `Arrays ${fmtNum(Math.abs(mm2), 0)} mm² ${mm2 < 0 ? "smaller" : "larger"} than in INT8, in the same die outline`,
    other && p.throughput_tps != null && p.energy_j_per_token != null
      && `with the scales' bits rounded down: ${fmtNum(other.tokens_per_s, 1)} tok/s, ${fmtNum(other.j_per_token * 1000, 1)} mJ/tok`,
  ].filter(Boolean).join("; ") || null;
}
