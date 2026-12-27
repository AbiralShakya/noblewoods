import { expect, it } from "vitest";
import { num, place, sayTime } from "./components/StackOverview";

it("writes a level's numbers as they are read", () => {
  const n = (value: number, unit: string) => num({ name: "x", value, unit, kind: "estimate" });
  expect([n(71.2, "%"), n(0.02, "%"), n(0, "%"), n(490.1, "mm2"), n(1.736, "pJ"), n(0.264, "pJ")]).toEqual(["71%", "<1%", "0%", "490 mm²", "1.74 pJ", "0.26 pJ"]);
  expect([6.02e-6, 1.93e-4, 51.2, 6028].map(sayTime)).toEqual(["6 ns", "193 ns", "51.2 ms", "6.03 s"]);
});

it("puts every time on one scale, a thousandfold a mark", () => {
  expect(place(1e-3) - place(1e-6)).toBeCloseTo(place(1) - place(1e-3));
  expect([place(1e-9), place(1e9)]).toEqual([0, 1]);
});
