/** Of 100 assumed scenarios, how many keep the order of two designs when each side has an error of its own. */
export interface OrderKept {
  /** The size of that error, as printed. */
  side: number;
  /** Rounded down, so 95 always means 95. The errors of the parts are left out, and they only lower it. */
  atMost: number;
}

/** The share of a standard normal law below z (Abramowitz and Stegun 26.2.17, good to 1e-7). */
function below(z: number): number {
  const t = 1 / (1 + 0.2316419 * z);
  const tail = Math.exp((-z * z) / 2) / Math.sqrt(2 * Math.PI) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return 1 - tail;
}

/** Null where there is nothing to say: a number is missing, the two are the same, or a design's error is not known. */
export function orderKept(a: number | null | undefined, b: number | null | undefined, sidesA?: number[], sidesB?: number[]): OrderKept[] | null {
  if (!a || !b || !sidesA?.length || !sidesB?.length || Math.abs(Math.log(a / b)) < 1e-9) return null;
  const shown = sidesB.length > sidesA.length ? sidesB : sidesA;
  return shown.map((side, i) => {
    const spread = Math.hypot(Math.log(sidesA[i % sidesA.length]), Math.log(sidesB[i % sidesB.length]));
    return { side, atMost: Math.floor(100 * below(Math.abs(Math.log(a / b)) / spread)) };
  });
}

/** The two verdicts of a row as one line: speed, then energy, at the same sizes. */
export function orderLine(speed: OrderKept[] | null, energy: OrderKept[] | null): string | null {
  const any = speed ?? energy;
  if (!any) return null;
  const said = [speed && `speed ${speed.map((k) => k.atMost).join(", ")}`, energy && `energy ${energy.map((k) => k.atMost).join(", ")}`].filter(Boolean).join("; ");
  return `Order kept in at most, of 100 scenarios: ${said} (own error ${any.map((k) => `x${k.side.toFixed(2)}`).join(", ")} a side)`;
}

export const orderText = (kept: OrderKept[]) =>
  `Order kept in at most ${kept.map((k) => k.atMost).join(", ")} of 100 scenarios at ${kept.map((k) => `x${k.side.toFixed(2)}`).join(", ")} a side`;
