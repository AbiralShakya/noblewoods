// @ts-nocheck
/** What the three scaling drawings share: the chip colours, links, and a strip that shows how long each stage takes. */
import { THREE, C, mat, box } from "../stage";

const STOPS = [C.array, C.sram, C.ctrl, C.copper, C.vector].map((c) => new THREE.Color(c));
/** A calm colour for chip i of n: the same ramp in all three drawings. */
export function ramp(i, n) { const x = n < 2 ? 0 : (i / (n - 1)) * (STOPS.length - 1), k = Math.min(STOPS.length - 2, Math.floor(x)); return STOPS[k].clone().lerp(STOPS[k + 1], x - k); }
/** Straight rods between pairs of points, in one draw. */
export function rods(segs, r, m) {
  const im = new THREE.InstancedMesh(new THREE.CylinderGeometry(r, r, 1, 8), m, segs.length), M = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  segs.forEach(([p, s], i) => { a.set(...p); b.set(...s); d.subVectors(b, a); const l = d.length() || 1e-6; q.setFromUnitVectors(up, d.divideScalar(l)); M.compose(a.add(b).multiplyScalar(.5), q, new THREE.Vector3(1, l, 1)); im.setMatrixAt(i, M); });
  im.raycast = () => {}; return im;
}
export function arc(a, b, lift, r, m) { const c = new THREE.QuadraticBezierCurve3(new THREE.Vector3(...a), new THREE.Vector3((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 2 * lift, (a[2] + b[2]) / 2), new THREE.Vector3(...b)), t = new THREE.Mesh(new THREE.TubeGeometry(c, 24, r, 6), m); t.raycast = () => {}; return t; }

/** Stages in a row on the floor, each as long as it takes, with a pin at the present one. Neighbours of one name share a label. */
export function strip(stages, x0, z, len, info) {
  const g = new THREE.Group(), unit = new THREE.BoxGeometry(1, 1, 1), M = new THREE.Matrix4(), all = stages.reduce((s, q) => s + q.time, 0) || 1, ends = [x0], labels = []; for (const q of stages) ends.push(ends[ends.length - 1] + (q.time / all) * len);
  const bars = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: .6 }), stages.length), gap = stages.length > 40 ? 0 : len * .004; bars.receiveShadow = true;
  stages.forEach((q, i) => { const w = Math.max(len * .002, ends[i + 1] - ends[i] - gap); M.makeScale(w, .5, 2.4).setPosition((ends[i] + ends[i + 1]) / 2, .25, z); bars.setMatrixAt(i, M); bars.setColorAt(i, new THREE.Color(q.colour)); }); bars.userData.info = info; g.add(bars);
  const pin = box(.5, 3, 3.4, mat(C.light, { glow: .5 }), x0, 0, z, null, false); g.add(pin);
  let from = 0; stages.forEach((q, i) => { if (i + 1 === stages.length || stages[i + 1].name !== q.name) { const k = i + 1 - from; labels.push({ title: q.name, sub: q.sub ?? `${k} step${k > 1 ? "s" : ""}`, at: [(ends[from] + ends[i + 1]) / 2, .5, z], dx: 6, dy: 24 }); from = i + 1; } });
  return { group: g, labels, at: (i, u) => { pin.position.x = i >= stages.length ? ends[stages.length] : ends[i] + (ends[i + 1] - ends[i]) * u; } };
}
