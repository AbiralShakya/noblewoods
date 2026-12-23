import { describe, expect, it } from "vitest";
import { mac } from "../scenes/macBits";
import { stages } from "./mac";

/** The compressor tree on the sheet against the gate-level multiplier it is read from. */
describe("dot diagram", () => {
  for (const [a, w] of [[-93, 57], [127, -128], [-1, -1], [0, 5]]) it(`reduces ${a} × ${w} with the gates macBits counts and keeps the value`, () => {
    const m = mac("int8", a & 255, w & 255, 0n, 32), cols: number[][] = Array.from({ length: 16 }, () => []); m.rows.filter((r) => r.part === "partial").forEach((r) => r.cells.forEach((c) => c.col < 16 && cols[c.col].push(c.v)));
    const st = stages(cols, 16), chain = m.rows.find((r) => r.part === "carry")!.cells.filter((c) => c.kind === "fa").length;
    expect(st.reduce((n, s) => n + s.fa, 0) + chain + 32).toBe(m.count.fa); expect(st).toHaveLength(m.levels + 1);
    for (const s of st) { const v = s.dots.reduce((x, c, i) => x + c.reduce((y, b) => y + b.v, 0) * 2 ** i, 0); expect(((v % 65536) + 65536) % 65536).toBe((((a * w) % 65536) + 65536) % 65536); }
  });
});
