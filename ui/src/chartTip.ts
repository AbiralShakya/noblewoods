export interface TipBox { width: number; height: number }

/** Top-left corner of a readout beside (x, y): right of the point where it fits, else left of it, never outside the plot. */
export function tipPosition(x: number, y: number, tip: TipBox, plot: TipBox, gap = 12): { left: number; top: number } {
  const clamp = (v: number, max: number) => Math.max(0, Math.min(v, Math.max(0, max)));
  const right = x + gap;
  const left = right + tip.width <= plot.width ? right : x - gap - tip.width;
  return { left: clamp(left, plot.width - tip.width), top: clamp(y - tip.height - gap, plot.height - tip.height) };
}

/** The item drawn closest to the pointer, within `reach` pixels. */
export function nearestPoint<T extends { px: number; py: number }>(points: T[], x: number, y: number, reach = 32): T | null {
  let best: T | null = null;
  let bestD = reach * reach;
  for (const p of points) {
    const d = (p.px - x) ** 2 + (p.py - y) ** 2;
    if (d <= bestD) { best = p; bestD = d; }
  }
  return best;
}
