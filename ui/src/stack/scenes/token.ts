// @ts-nocheck
import { THREE, C, mat, box } from "../stage";
import { BOUNDS, joules, lower, secs, words } from "./model";

const VIEW = { target: [.4, -2.6, 2.4], dist: 52, az: 6, el: 36, span: 15, floor: -.1 };
const flat = (c) => mat(c, { rough: .6 });
/** One step as lanes: what each operation asks of each boundary. `pack` slides every lane together, which is the whole-step roofline. */
export function buildToken(s) {
  if (!s) return { group: new THREE.Group(), labels: [{ title: "Waiting for the first run", at: [0, 0, 0], dx: 0, dy: 0 }], view: VIEW };
  const g = new THREE.Group(), L = [], X = 26, k = X / Math.max(s.step, s.base), x0 = -X / 2, lanes = BOUNDS.filter((b) => s.ops.some((o) => o.terms[b[0]] > 0)), dz = 1.35, z = (i) => (i - (lanes.length - 1) / 2) * dz + 1.6, busy = new Map(lanes.map((b) => [b[0], 0]));
  g.add(box(X + 1, .1, lanes.length * dz + .5, flat(C.silicon), 0, -.1, 1.6));
  let t = 0; for (const o of s.ops) {
    lanes.forEach((b, i) => { const v = o.terms[b[0]] ?? 0; if (!(v > 0)) return; const from = t + (busy.get(b[0]) - t) * s.pack, w = v * k, wins = b[0] === o.bound; busy.set(b[0], busy.get(b[0]) + v); if (w < .004) return;
      g.add(box(w * .985, wins ? 1.1 : .34, dz * .72, flat(b[2]), x0 + from * k + w / 2, 0, z(i), { title: words(o.name), rows: [["Boundary", b[1]], ["Needs", secs(v)], ["Takes", secs(o.time)], ["Waits on", BOUNDS.find((q) => q[0] === o.bound)?.[1] ?? o.bound], ["Energy, step", joules(o.energy)]], go: b[3] }, w > .12)); });
    t += o.time;
  }
  const front = z(lanes.length - 1) + dz * .6, back = z(0) - dz * .6, wall = (v, c) => g.add(box(.07, 1.9, front - back, mat(c, { alpha: .7 }), x0 + v * k, 0, (front + back) / 2, undefined, false)), top = [...busy].sort((a, b) => b[1] - a[1]);
  wall(s.step, C.light); wall(s.roof, C.steel);
  L.push({ title: `Step, ${secs(s.step)}`, sub: "every operation waits on its slowest boundary", at: [x0 + s.step * k, 0, front], dx: -10, dy: 34 }, { title: `Whole-step roofline, ${secs(s.roof)}`, sub: "the busiest boundary alone", at: [x0 + s.roof * k, 0, front], dx: s.roof < .6 * s.step ? 20 : -200, dy: 44 });
  for (const i of top.slice(0, 3).map(([name]) => lanes.findIndex((b) => b[0] === name)).sort((a, b) => a - b)) { const name = lanes[i][0]; L.push({ title: lanes[i][1], sub: `${secs(busy.get(name))} of work`, at: [x0, .3, z(i)], dx: -30, dy: 10 }); }
  // Energy of one token on the same length, back row.
  const E = s.energy.reduce((a, e) => a + e.value, 0), ze = back - 2.6; let x = x0; g.add(box(X + 1, .1, 2.4, flat(C.silicon), 0, -.1, ze)); for (const e of s.energy) { const w = (X * e.value) / E; if (w > .004) g.add(box(w * .99, 1.6, 1.7, flat(e.color), x + w / 2, 0, ze, { title: e.label, rows: [["Per token", joules(e.value)], ["Share", `${((100 * e.value) / E).toFixed(1)}%`]], go: e.go }, w > .12)); x += w; }
  const most = [...s.energy].sort((a, b) => b.value - a.value)[0], xm = x0 + (X * s.energy.slice(0, s.energy.indexOf(most)).reduce((a, e) => a + e.value, 0)) / E;
  L.push({ title: `Energy of one token, ${joules(E)}`, sub: `most of it: ${lower(most.label)}, ${((100 * most.value) / E).toFixed(0)}%`, at: [xm + (X * most.value) / E / 2, 1.6, ze], dx: -60, dy: -64 });
  return { group: g, labels: L, view: VIEW };
}
