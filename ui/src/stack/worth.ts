import type { PointResult } from "./types";
import { partsOf } from "./sheets/token";

/** What a page's part takes of a token's energy, and how far our number for it was from something real. Every comparison: docs/ERRORS.md. */
export interface Worth { part?: string; checked: string }

export const WORTH: Record<string, Worth> = {
  architecture: { checked: "Shapes come from the model's own config file." },
  wire: { part: "On-die bus", checked: "A 10 mm on-chip pair measured in 90 nm: our energy is 21% low to 1% high, our rate 2% above the best sample and 23% above the rate every sample reached." },
  lowswing: { part: "On-die bus", checked: "Not on this chip. The energy above is all it could save from. A published low-swing link in 45 nm: ours is 18% low." },
  clock: { part: "Clocks", checked: "From our own layout. In Google's first TPU our clock and leakage come out a third below its measured idle power." },
  gating: { part: "Leakage and HBM standby", checked: "HBM standby is 69% above an idle HBM3E stack; no HBM4 figure is published. In Google's first TPU our clock and leakage come out a third below its measured idle power." },
  mac: { part: "Matrix arrays", checked: "BF16: 14% low to 8% high against four published chips, and 6 to 7 times two at 65 nm. Probably 18% low: SPICE keeps more of its glitches than we charge. INT8: 1.2 to 2.1 times what two NVIDIA chips spend." },
  array: { part: "Matrix arrays", checked: "Clocks against our own RTL: 2 to 8% too fast." },
  hierarchy: { part: "SRAM", checked: "A read takes 1.6 times the average of 18 published SRAMs. They differ among themselves by a factor of two either way." },
  cells: { part: "HBM devices", checked: "Below an H200's by up to 38% for reads of random data, 44% for zeros and 54% for writes. We do not know why." },
  interposer: { part: "Wires to HBM", checked: "Whole published interfaces take 6 to 13 times what these wires and drivers take. Clocks, serializers and samplers are not drawn." },
  package: { part: "Wires to HBM", checked: "Dimensions are from published parts. The energy has the same gap as the page before." },
  die: { checked: "Our floating-point units are 47 to 87% smaller than two published ones, which are 3 to 5 times as fast. A product's die would be larger." },
  heat: { checked: "3 to 6 °C hotter than HotSpot on two test dies. Within 2% of a published formula." },
  collectives: { checked: "On four A100s, 7 to 10% off. On a rack of GB200 with these latencies, 2.4 times too slow." },
  parallel: { checked: "162 runs of eight programs on 32 to 128 H100s: 13% off as a median, 54% at worst." },
  model: { checked: "This chip has not been built. Its arrays' clocks are 2 to 8% too fast against our own RTL." },
  token: { checked: "This chip has not been built. The same method on one A100 is within 8% for forward and backward passes, with a file calibrated on that GPU. This chip has no such file." },
};

export function shareOf(run: PointResult | null, part: string): string | null {
  if (!run) return null;
  const all = partsOf(run), it = all.find(([k]) => k === part), sum = all.reduce((a, [, v]) => a + v, 0);
  return it ? `${(1e3 * it[1]).toPrecision(3)} mJ, ${((100 * it[1]) / sum).toPrecision(2)}%` : "none";
}
