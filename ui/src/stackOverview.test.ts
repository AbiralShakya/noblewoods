import { expect, it } from "vitest";
import { compared } from "./components/OverviewPage";
import { num, place, sayTime, ways, wordsOf, inWords } from "./components/StackOverview";
import type { StackRow } from "./stackOverview";

it("writes a level's numbers as they are read", () => {
  const n = (value: number, unit: string) => num({ name: "x", value, unit, kind: "estimate" });
  expect([n(71.2, "%"), n(0.02, "%"), n(0, "%"), n(490.1, "mm2"), n(1.736, "pJ"), n(0.264, "pJ")]).toEqual(["71%", "<1%", "0%", "490 mm²", "1.74 pJ", "0.26 pJ"]);
  expect([6.02e-6, 1.93e-4, 51.2, 6028].map(sayTime)).toEqual(["6 ns", "193 ns", "51.2 ms", "6.03 s"]);
});

it("puts every time on one scale, a thousandfold a mark", () => {
  expect(place(1e-3) - place(1e-6)).toBeCloseTo(place(1) - place(1e-3));
  expect([place(1e-9), place(1e9)]).toEqual([0, 1]);
});

it("explains the limits its sentence names, in that order, and no others", () => {
  const row = (limit: string, limit_says: string) => ({ limit, limit_says } as StackRow);
  const rows = [row("sum ports", "B."), row("weight loader", "A."), row("weight loader", "A."), row("vector lanes", "C.")];
  expect(wordsOf({ ok: true, rows, sentence: "The step waits for the weight loader in 39% of its time and for the sum ports in 35%." })).toEqual([["weight loader", "A."], ["sum ports", "B."]]);
});

it("says what the comparison of chips is of, whatever step the page is about", () => {
  expect(compared("decode")).toEqual({ says: "generating", other: false });
  expect(["train_bwd", "forward", "backward", "training"].every((p) => compared(p).other && compared(p).says.startsWith("generating"))).toBe(true);
});

it("says why a number of chips has no answer, and what to try", () => {
  expect(inWords("tp: 64 chips > 32 attention heads")).toBe("64 chips > 32 attention heads");
  expect(inWords("dp on 8 chips: each chip needs 395.5 GB of hbm and has 103.1 GB")).toBe("Each chip needs 395.5 GB of HBM and has 103.1 GB");
  expect(ways({ split: "tp", users: 16, phase: "forward" }, "tp: 64 chips > 32 attention heads")).toEqual([["Put a copy on each chip", { split: "dp" }]]);
  expect(ways({ split: "dp", users: 16, phase: "forward" }, "dp on 8 chips: each chip needs 395.5 GB of hbm")).toEqual([["Try 4 sequences", { users: 4 }]]);
  expect(ways({ split: "dp", users: 1, phase: "forward" }, "dp on 8 chips: each chip needs 395.5 GB of hbm")).toEqual([]);
});
