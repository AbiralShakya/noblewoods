// @ts-nocheck
import { THREE, C, mat, box, many } from "../stage";
const COL = { regs: C.array, local: C.sram, sram: 0x4a9c82, stacked: 0x3c8790, hbm: C.hbm };
export const bytes = (b) => { const u = ["B", "KiB", "MiB", "GiB", "TiB"]; let i = 0; while (b >= 1024 && i < 4) { b /= 1024; i++; } return `${b >= 100 ? b.toFixed(0) : +b.toFixed(1)} ${u[i]}`; };
export const rate = (r) => (r >= 1e12 ? `${(r / 1e12).toFixed(2)} TB/s` : `${(r / 1e9).toFixed(0)} GB/s`);
/** Move the picture left and up by shares of its span, to clear the plot in the lower right corner. */
export function aside(v, left, up) { const a = v.az * Math.PI / 180, e = v.el * Math.PI / 180, x = left * v.span, y = up * v.span; return { ...v, target: [v.target[0] + x * Math.cos(a) + y * Math.sin(a) * Math.sin(e), v.target[1] - y * Math.cos(e), v.target[2] - x * Math.sin(a) + y * Math.cos(a) * Math.sin(e)] }; }
/** Launch times within one step, as shares of it. Each layer's bytes start together, for the level's busy share of that layer's time. */
function launches(layers, step, n, busy, weight) {
  const all = layers.reduce((s, l) => s + weight(l), 0) || 1, out = []; let t = 0, sum = 0;
  for (const l of layers) { const w = weight(l), a = Math.round((sum / all) * n), b = Math.round(((sum + w) / all) * n), len = l.time_s / step; for (let i = a; i < b; i++) out.push(t + ((i - a) / (b - a)) * len * busy); sum += w; t += len; } return out;
}
/** Levels as cubes whose volume is their capacity, or as their silicon at true area. Pipes have a cross-section proportional to bandwidth. */
export function buildHierarchy(levels, run, o) {
  const g = new THREE.Group(), L = [], cap = o.size === "capacity", find = (k) => levels.find((l) => l.key === k), K = ((find("hbm")?.stacks || 1) > 2 ? 24 : 34) / Math.cbrt(48 * 2 ** 30), step = run?.summary.step_time_s || 1;
  const info = (l) => ({ title: l.name, rows: l.rows, go: l.key === "regs" ? "array" : "cells" }), place = {}, sub = (l) => [bytes(l.capacity), l.bandwidth ? rate(l.bandwidth) : null, l.pj ? `${l.pj.toFixed(2)} pJ/bit` : null].filter(Boolean).join(", ");
  const near = levels.filter((l) => l.key !== "hbm"), hb = find("hbm"), side = (l) => (cap ? Math.cbrt(l.capacity) * K : Math.sqrt(l.area || 1)), regs = find("regs"), rs = side(regs), mids = near.filter((l) => l !== regs), gap = cap ? 6 : 5, tall = (l) => (cap ? side(l) : 1.2);
  const x0 = -30; g.add(box(rs, cap ? rs : 1.2, rs, mat(COL.regs), x0, 0, 0, info(regs))); if (!cap) { const n = 8, a = []; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) a.push([x0 + (i - 3.5) * rs / n, 1.25, (j - 3.5) * rs / n]); g.add(many(new THREE.BoxGeometry(rs / n * .82, .12, rs / n * .82), mat(0x7ba3e8), a, info(regs))); }
  L.push({ title: regs.name, sub: cap ? sub(regs) : `${regs.area.toFixed(0)} mm² with the multipliers`, at: [x0, cap ? rs : 1.3, 0], dx: -40, dy: -80 });
  const total = mids.reduce((s, l) => s + side(l), 0) + gap * (mids.length - 1); let z = -total / 2; const mx = cap ? -10 : 4;
  mids.forEach((l, i) => { const s = side(l), cz = z + s / 2; z += s + gap; const b = box(s, tall(l), s, mat(COL[l.key]), mx + s / 2, 0, cz, info(l)); g.add(b); place[l.key] = [[x0 + rs / 2, .9, cz * .35], [mx - 6, .9, cz], [mx, .9, cz]]; L.push({ title: l.name, sub: cap ? sub(l) : `${l.area.toFixed(0)} mm² for ${bytes(l.capacity)}`, at: [mx + s / 2, tall(l), cz], dx: i ? -40 - 60 * (i % 2) : -20, dy: i ? 60 + 50 * (i - 1) : -76 }); });
  let far = mx; if (hb) {
    const n = Math.max(1, hb.stacks), one = cap ? Math.cbrt(hb.capacity / n) * K : 0, w = cap ? one : 11, d = cap ? one : 14.2, hx = cap ? 12 : mx + Math.max(...mids.map(side)) + 9, per = Math.min(2, n), zs = []; for (let i = 0; i < n; i++) { const cx = hx + w / 2 + Math.floor(i / 2) * (w + 3), cz = n === 1 ? 0 : (i % 2 - .5) * (d + 3); zs.push(cz); if (cap) g.add(box(w, one, d, mat(COL.hbm, { alpha: .93 }), cx, 0, cz, info(hb))); else { g.add(box(w, 1, d, mat(C.base), cx, 0, cz, info(hb))); for (let k = 0; k < hb.dies; k++) g.add(box(w * .98, .32, d * .98, mat(k % 2 ? C.hbm : C.hbm2), cx, 1.1 + k * .42, cz, info(hb))); } far = Math.max(far, cx + w / 2); }
    const zz = total / 2 + 5; place.hbm = [[x0, .9, rs / 2], [x0, .9, zz], [hx - 4, .9, zz], [hx - 4, .9, Math.min(zz, Math.max(...zs))], [hx, .9, Math.min(zz, Math.max(...zs))]];
    L.push({ title: hb.name, sub: cap ? sub(hb) : `${n} stack${n > 1 ? "s" : ""}, ${hb.dies} DRAM dies each`, at: [hx + w * .9, cap ? one : 6.2, zs[0] - d * .3], dx: 26, dy: -30 });
  }
  const big = Math.max(...levels.map((l) => l.bytes || 0)), unit = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].map((v) => v * 1e6).find((v) => big / v <= 220) || 1e10, flows = [], dot = new THREE.BoxGeometry(.75, .75, .75), M = new THREE.Matrix4(), OFF = new THREE.Matrix4().makeScale(0, 0, 0);
  for (const l of levels) {
    const p = place[l.key]; if (!p) continue; const r = .42 * Math.sqrt((l.bandwidth || 1e11) / 1e12), m = new THREE.MeshStandardMaterial({ color: 0x9aa6b8, transparent: true, opacity: .38, depthWrite: false, roughness: .4 }), curve = new THREE.CurvePath();
    for (let i = 1; i < p.length; i++) { const a = new THREE.Vector3(...p[i - 1]), b = new THREE.Vector3(...p[i]), len = a.distanceTo(b); if (len < .01) continue; curve.add(new THREE.LineCurve3(a, b)); const t = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len + r, 14), m); t.position.copy(a).add(b).multiplyScalar(.5); t.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize()); t.userData.info = { title: `Path to ${l.name.toLowerCase()}`, rows: [["Bandwidth", l.bandwidth ? rate(l.bandwidth) : "not known"], ["Moved per step", l.bytes ? `${(l.bytes / 1e9).toFixed(2)} GB` : "run to see"], ["Busy", l.busy ? `${(100 * l.busy).toFixed(1)}% of the step` : "run to see"]] }; g.add(t); }
    if (!run || !l.bytes) continue; const n = Math.max(1, Math.round(l.bytes / unit)), im = new THREE.InstancedMesh(dot, mat(C.light, { glow: 1.1 }), n), byHbm = l.key === "hbm", starts = launches(run.operations.layers, step, n, Math.min(1, l.busy), (x) => (byHbm ? x.hbm_bytes : x.time_s)); im.frustumCulled = false; im.raycast = () => {}; for (let i = 0; i < n; i++) im.setMatrixAt(i, OFF); g.add(im); flows.push({ im, starts, curve, m, was: new Uint8Array(n) });
  }
  let u = 0; const v = new THREE.Vector3(), travel = .035;
  const tick = (dt) => { u = (u + dt / o.seconds) % 1; for (const f of flows) { let live = 0; f.starts.forEach((s, i) => { const k = (u - s + 1) % 1; if (k < travel) { f.curve.getPoint(1 - k / travel, v); f.im.setMatrixAt(i, M.makeTranslation(v.x, v.y + .2, v.z)); f.was[i] = 1; live++; } else if (f.was[i]) { f.im.setMatrixAt(i, OFF); f.was[i] = 0; } }); f.im.instanceMatrix.needsUpdate = true; f.m.color.setHex(live ? C.array : 0x9aa6b8); f.m.opacity = live ? .45 : .34; } };
  const cx = (x0 + far) / 2, span = (far - x0) * .62; return { group: g, labels: L, tick, unit, view: aside({ target: [cx, cap ? 10 : 2, 0], dist: (far - x0) * (cap ? 2.4 : 2) + 16, az: -14, el: 34, span }, .04, cap ? .3 : .42) };
}
