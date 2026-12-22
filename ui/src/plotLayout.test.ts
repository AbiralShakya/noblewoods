import { describe, expect, it } from "vitest";
import { frontierEdge, logAxis, placeLabels, type LabelWant, type Pt } from "./plotLayout";

describe("logAxis", () => {
  it("ends on the nearest round values instead of opening empty decades", () => {
    expect(logAxis([90, 1100])).toMatchObject({ min: 50, max: 2000 });
    expect(logAxis([0.29, 7.2])).toMatchObject({ min: 0.2, max: 10 });
  });

  it("has at least three labeled ticks and holds every value", () => {
    for (const vals of [[7, 7], [12, 14], [0.3, 0.9], [90, 1100], [1, 1e6]]) {
      const { min, max, major } = logAxis(vals);
      expect(major.length, String(vals)).toBeGreaterThanOrEqual(3);
      expect(min, String(vals)).toBeLessThan(vals[0]);
      expect(max, String(vals)).toBeGreaterThan(vals[vals.length - 1]);
      expect([major[0] >= min, major[major.length - 1] <= max]).toEqual([true, true]);
    }
  });

  it("labels only the decades of a wide range", () => {
    expect(logAxis([1.5, 90_000]).major).toEqual([1, 10, 100, 1000, 10_000, 100_000]);
  });

  it("skips values a log axis cannot show", () => {
    expect(logAxis([0, -3, 5, 40])).toEqual(logAxis([5, 40]));
    expect(logAxis([]).major.length).toBeGreaterThan(2);
  });
});

describe("frontierEdge", () => {
  // In pixels: smaller y is higher on the plot. The curves cross near x = 23.
  const slow: Pt[] = [{ x: 10, y: 20 }, { x: 60, y: 60 }];
  const fast: Pt[] = [{ x: 40, y: 30 }, { x: 100, y: 80 }];
  const edge = frontierEdge([slow, fast], true);
  const at = (pts: Pt[], x: number) => {
    const i = pts.findIndex((p, k) => k > 0 && pts[k - 1].x <= x && x <= p.x);
    const [a, b] = [pts[i - 1], pts[i]];
    return b.x === a.x ? Math.min(a.y, b.y) : a.y + ((b.y - a.y) * (x - a.x)) / (b.x - a.x);
  };

  it("runs from the most efficient point to the fastest one", () => {
    expect(edge[0]).toEqual({ x: 10, y: 20 });
    expect(edge[edge.length - 1]).toEqual({ x: 100, y: 80 });
  });

  it("follows the leading curve and never cuts below one", () => {
    for (const curve of [slow, fast]) for (let x = curve[0].x; x <= curve[1].x; x += 3) expect(at(edge, x), `x ${x}`).toBeLessThanOrEqual(at(curve, x) + 1e-9);
    edge.forEach((p, i) => { if (i) expect(p.y).toBeGreaterThanOrEqual(edge[i - 1].y); });
    // Where no curve improves on the points to its right, the edge is level.
    expect(at(edge, 30)).toBeCloseTo(30);
  });

  it("is not moved by a design that leads nowhere", () => {
    const more = frontierEdge([slow, fast, [{ x: 20, y: 90 }, { x: 80, y: 95 }]], true);
    for (let x = 10; x <= 100; x++) expect(at(more, x), `x ${x}`).toBeCloseTo(at(edge, x));
  });

  it("mirrors when lower values are better", () => {
    const flip = (pts: Pt[]) => pts.map(({ x, y }) => ({ x, y: 100 - y }));
    expect(flip(frontierEdge([flip(slow), flip(fast)], false))).toEqual(edge.map(({ x, y }) => ({ x, y: expect.closeTo(y) })));
  });

  it("has nothing to draw without curves", () => {
    expect(frontierEdge([], true)).toEqual([]);
  });
});

describe("placeLabels", () => {
  const plot = { x: 0, y: 0, w: 400, h: 240 };
  const want = (id: string, x: number, y: number): LabelWant => ({ id, x, y, w: 80, h: 14 });

  it("puts a label right of its marker, or left of it at the edge, with the text against the marker", () => {
    const spots = placeLabels([want("mid", 200, 100), want("edge", 390, 180)], [{ x: 200, y: 100 }, { x: 390, y: 180 }], [], plot);
    expect(spots.get("mid")).toMatchObject({ anchor: "start", x: 209 });
    expect(spots.get("edge")).toMatchObject({ anchor: "end", x: 390 - 80 - 9 });
  });

  it("moves off a curve when there is a clear side", () => {
    const line = [{ x: 200, y: 100 }, { x: 399, y: 100 }];
    const spot = placeLabels([want("a", 200, 100)], [{ x: 200, y: 100 }], [line], plot).get("a")!;
    expect(spot.x + spot.w <= 200 || spot.y + spot.h < 100 || spot.y > 100).toBe(true);
  });

  it("never lets labels touch each other, cover a marker or leave the plot", () => {
    // Twelve designs at once, half of them crowded into one corner.
    const markers = Array.from({ length: 12 }, (_, i) => (i < 6 ? { x: 60 + i * 9, y: 60 + (i % 3) * 8 } : { x: 40 + (i - 6) * 62, y: 150 + (i % 2) * 40 }));
    const spots = [...placeLabels(markers.map((m, i) => want(String(i), m.x, m.y)), markers, [markers.slice(0, 6), markers.slice(6)], plot).values()];
    expect(spots.length).toBeGreaterThan(4);
    expect(spots.length).toBeLessThan(12);             // dropped, not stacked: the table still names them
    spots.forEach((a, i) => {
      expect(a.x >= 0 && a.y >= 0 && a.x + a.w <= plot.w && a.y + a.h <= plot.h).toBe(true);
      expect(markers.some((m) => m.x > a.x && m.x < a.x + a.w && m.y > a.y && m.y < a.y + a.h)).toBe(false);
      for (const b of spots.slice(i + 1)) expect(a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h).toBe(false);
    });
  });
});
