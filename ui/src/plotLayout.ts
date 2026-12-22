/** Geometry behind the comparison chart: where its axes end, where its frontier runs and where its labels fit. */

export interface LogAxis { min: number; max: number; major: number[]; minor: number[] }

const clean = (v: number) => Number(v.toPrecision(6));

/**
 * A log axis that ends on the nearest 1-2-5 step around the data. Ending on whole decades instead can leave most of a
 * plot empty: values from 90 to 1,100 would be drawn on an axis from 10 to 10,000.
 */
export function logAxis(vals: number[]): LogAxis {
  const pos = vals.filter((v) => Number.isFinite(v) && v > 0);
  if (!pos.length) return { min: 1, max: 100, major: [1, 10, 100], minor: [] };
  // A little air, so the outermost marker is not cut in half by the frame.
  const lo = Math.min(...pos) / 1.08, hi = Math.max(...pos) * 1.08;
  const steps: number[] = [];
  for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)); e++) for (const m of [1, 2, 5]) steps.push(clean(m * 10 ** e));
  const min = steps.filter((v) => v <= lo).pop()!;
  const max = steps.find((v) => v >= hi)!;
  const inside = steps.filter((v) => v >= min && v <= max);
  const decades = Math.log10(max / min);
  if (decades > 2.4) {
    const major = inside.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-6);
    return { min, max, major, minor: inside.filter((v) => !major.includes(v)) };
  }
  if (inside.length > 3) return { min, max, major: inside, minor: [] };
  // Less than a decade: 1-2-5 alone would leave two ticks.
  const fine: number[] = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) for (let m = 1; m < 10; m++) fine.push(clean(m * 10 ** e));
  const major = fine.filter((v) => v >= min && v <= max);
  // Between 1 and 2 of a decade there is no whole step.
  return { min, max, major: major.length > 2 ? major : [0, 1, 2, 3, 4, 5].map((i) => clean(min + ((max - min) * i) / 5)), minor: [] };
}

export interface Pt { x: number; y: number }

/**
 * The edge of what the compared designs can do: going from the fastest speed to the slowest, every point where a curve
 * improves on all the points right of it. In pixels, with every curve ordered by x; `up` when higher on the plot is
 * better. It follows the curves as drawn, so it never cuts below one, and it ends where going slower gains nothing.
 */
export function frontierEdge(curves: Pt[][], up: boolean): Pt[] {
  const better = (a: number, b: number) => (up ? a < b : a > b);
  const columns = new Set<number>();
  for (const c of curves) {
    for (const p of c) columns.add(p.x);
    // Between two designs' points the lead can change anywhere: a column per pixel finds where.
    for (let x = Math.ceil(c[0]?.x ?? 0); x < (c[c.length - 1]?.x ?? 0); x++) columns.add(x);
  }
  const edge: Pt[] = [];
  let flat = false;
  for (const x of [...columns].sort((a, b) => b - a)) {
    let y: number | null = null;
    for (const c of curves) {
      const v = heightAt(c, x, up);
      if (v != null && (y == null || better(v, y))) y = v;
    }
    const last = edge[edge.length - 1];
    if (y == null || (last && !better(y, last.y))) { flat = true; continue; }
    if (last && flat) edge.push({ x, y: last.y });
    edge.push({ x, y });
    flat = false;
  }
  return edge.reverse();
}

/** Where a curve is at one x: its better end where two of its points share that x, null beside it. */
function heightAt(c: Pt[], x: number, up: boolean): number | null {
  let at: number | null = null;
  const take = (y: number) => { if (at == null || (up ? y < at : y > at)) at = y; };
  for (let i = 0; i < c.length; i++) {
    if (c[i].x === x) take(c[i].y);
    else if (i && c[i - 1].x < x && x < c[i].x) take(c[i - 1].y + ((c[i].y - c[i - 1].y) * (x - c[i - 1].x)) / (c[i].x - c[i - 1].x));
  }
  return at;
}

export interface Box { x: number; y: number; w: number; h: number }

const touch = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

/** Whether the segment from (x0, y0) to (x1, y1) passes through a box (Liang–Barsky). */
function crosses(b: Box, x0: number, y0: number, x1: number, y1: number): boolean {
  const dx = x1 - x0, dy = y1 - y0;
  let t0 = 0, t1 = 1;
  for (const [p, q] of [[-dx, x0 - b.x], [dx, b.x + b.w - x0], [-dy, y0 - b.y], [dy, b.y + b.h - y0]]) {
    if (p === 0) { if (q < 0) return false; continue; }
    const r = q / p;
    if (p < 0) t0 = Math.max(t0, r); else t1 = Math.min(t1, r);
    if (t0 > t1) return false;
  }
  return true;
}

export interface LabelWant { id: string; /** The marker it names. */ x: number; y: number; w: number; h: number }
/** `anchor` is the side that touches the marker, so a label shorter than its box still sits next to it. */
export interface LabelSpot extends Box { anchor: "start" | "middle" | "end" }

/**
 * A place beside its marker for every label that has one, most important first. A label that would touch another label,
 * cover a marker or leave the plot is dropped, never stacked: the table beside the chart still names that design.
 */
export function placeLabels(
  want: LabelWant[], markers: Pt[], lines: Pt[][], plot: Box, /** A soft mark: readable through, but better avoided. */ band: Pt[] = [],
): Map<string, LabelSpot> {
  const placed = new Map<string, LabelSpot>();
  const GAP = 9, near = GAP - 3;
  for (const l of want) {
    const above = l.y - l.h, left = l.x - l.w;
    const spots: Array<[number, number, LabelSpot["anchor"]]> = [
      [l.x + GAP, l.y - l.h / 2, "start"], [left - GAP, l.y - l.h / 2, "end"],
      [l.x - l.w / 2, above - GAP, "middle"], [l.x - l.w / 2, l.y + GAP, "middle"],
      [l.x + near, above - near, "start"], [left - near, above - near, "end"],
      [l.x + near, l.y + near, "start"], [left - near, l.y + near, "end"],
    ];
    let best: { box: LabelSpot; cost: number } | null = null;
    for (const [x, y, anchor] of spots) {
      const box = { x, y, w: l.w, h: l.h, anchor };
      if (x < plot.x || y < plot.y || x + l.w > plot.x + plot.w || y + l.h > plot.y + plot.h) continue;
      if ([...placed.values()].some((b) => touch(box, b))) continue;
      if (markers.some((m) => m.x > x - 5 && m.x < x + l.w + 5 && m.y > y - 4 && m.y < y + l.h + 4)) continue;
      const under = (pts: Pt[]) => pts.reduce((n, q, i) => n + (i && crosses(box, pts[i - 1].x, pts[i - 1].y, q.x, q.y) ? 1 : 0), 0);
      const cost = lines.reduce((n, pts) => n + under(pts), 0) + (under(band) ? 0.5 : 0);
      if (!best || cost < best.cost) best = { box, cost };
      if (cost === 0) break;
    }
    // One line behind the text is readable, a knot of them is not.
    if (best && best.cost < 2) placed.set(l.id, best.box);
  }
  return placed;
}
