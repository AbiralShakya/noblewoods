import { expect, it } from "vitest";
import { inTurn } from "./api";

it("runs two at a time, and one that is given up leaves its place", async () => {
  let now = 0, most = 0;
  const ends: Array<() => void> = [], job = () => { most = Math.max(most, ++now); return new Promise<number>((done) => ends.push(() => { now--; done(1); })); };
  const ctl = new AbortController();
  const a = inTurn(job), b = inTurn(job), c = inTurn(job, ctl.signal), d = inTurn(job);
  await Promise.resolve();
  expect(ends).toHaveLength(2);
  ctl.abort();
  await expect(c).rejects.toThrow();
  ends.shift()!(); await a; await new Promise((r) => setTimeout(r));
  ends.shift()!(); await b; await new Promise((r) => setTimeout(r));
  ends.shift()!(); await d;
  expect([most, now]).toEqual([2, 0]);
  const e = inTurn(job); await Promise.resolve(); ends.shift()!(); await expect(e).resolves.toBe(1);
});
