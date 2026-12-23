// @ts-nocheck
import { THREE, C, mat, box } from "../stage";
import { arc, ramp, rods, strip } from "./scaleparts";
import { coords, index, states, busiest, wraps } from "./schedule";

const W = 10, SLAB = 1;
function places(q) {
  const { n, topo, dims } = q, pitch = W + 5;
  if (topo === "torus3d") return Array.from({ length: n }, (_, i) => { const [a, b, c] = coords(i, dims); return [(c - (dims[2] - 1) / 2) * (pitch + 3), a * (pitch + 5), (b - (dims[1] - 1) / 2) * (pitch + 3)]; });
  if (topo === "mesh2d" || topo === "torus2d") return Array.from({ length: n }, (_, i) => { const [a, b] = coords(i, dims); return [(b - (dims[1] - 1) / 2) * pitch, 0, (a - (dims[0] - 1) / 2) * pitch]; });
  if (n <= 16) { const R = Math.max(14, (n * (W + 4.5)) / (2 * Math.PI)); return Array.from({ length: n }, (_, i) => { const a = (2 * Math.PI * i) / n - Math.PI / 2; return [R * Math.cos(a) * 1.12, 0, R * Math.sin(a)]; }); }
  const cols = 8, rows = n / 8, at = (r, c) => [(c - (cols - 1) / 2) * pitch, 0, (r - (rows - 1) / 2) * pitch];
  if (topo !== "ring") return Array.from({ length: n }, (_, i) => at(Math.floor(i / cols), i % cols));
  const loop = []; for (let c = 0; c < cols; c++) loop.push(at(0, c)); for (let r = 1; r < rows; r++) for (let c = 1; c < cols; c++) loop.push(at(r, r % 2 ? cols - c : c)); for (let r = rows - 1; r > 0; r--) loop.push(at(r, 0)); return loop;
}

/** The chips, the links, each chip's blocks, and the schedule played over them. `o.at` holds one step still when not playing. */
export function buildCollective(q, o, words) {
  const g = new THREE.Group(), { n, topo, dims, steps } = q, P = places(q), side = Math.ceil(Math.sqrt(n)), cell = (W - 1.6) / side, high = n > 16 ? 3.2 : 4.6, sums = q.coll === "all_reduce" || q.coll === "reduce_scatter", labels = [];
  const xs = P.map((p) => p[0]), zs = P.map((p) => p[2]), ys = P.map((p) => p[1]), x0 = Math.min(...xs) - W / 2, x1 = Math.max(...xs) + W / 2, z1 = Math.max(...zs) + W / 2, z0 = Math.min(...zs) - W / 2, top = Math.max(...ys), wide = Math.max(x1 - x0, z1 - z0, 46);
  const slab = mat(C.dark, { metal: .3, rough: .5 }), wire = mat(C.steel, { metal: .7, rough: .35 }), thin = mat(C.steel, { metal: .4, rough: .5, alpha: .3 });
  P.forEach((p, i) => g.add(box(W, SLAB, W, slab, p[0], p[1], p[2], { title: `Chip ${i}`, rows: [["Array", words.size], ["Blocks", `${n} of ${words.block}`], ["Sends in all", words.sent], ...(topo.startsWith("torus") || topo === "mesh2d" ? [["Position", coords(i, dims).join(", ")]] : [])] }, n <= 16)));
  // links
  const mid = SLAB / 2, hub = topo === "switch" ? [0, n > 16 ? 26 : 0, 0] : null, segs = [], bends = [];
  if (hub) { const s = Math.max(W * 1.2, side * 1.6 + 4); g.add(box(s, 2, s, mat(C.interposer, { metal: .4, rough: .35 }), hub[0], hub[1], hub[2], { title: "Switch", rows: words.hub })); P.forEach((p) => segs.push([[p[0], p[1] + mid, p[2]], [hub[0], hub[1] + 1, hub[2]]])); labels.push({ title: "Switch", sub: q.algo === "switch" ? "adds or copies the blocks itself" : "passes blocks on", at: [hub[0], hub[1] + 2, hub[2]], dx: 90, dy: -130 }); }
  else if (topo === "full") { for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) segs.push([[P[i][0], mid, P[i][2]], [P[j][0], mid, P[j][2]]]); }
  else for (let i = 0; i < n; i++) dims.forEach((k, a) => { const c = coords(i, dims), up = c[a] + 1 < k; if (!up && !wraps(topo)) return; const e = [...c]; e[a] = (c[a] + 1) % k; const j = index(e, dims), A = [P[i][0], P[i][1] + mid, P[i][2]], B = [P[j][0], P[j][1] + mid, P[j][2]]; if (up || topo === "ring") segs.push([A, B]); else bends.push([A, B]); });
  const lift = (a, b) => { const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); return Math.min(9, 3 + d * .12); };
  g.add(rods(segs, n > 16 ? (topo === "full" ? .06 : .16) : .28, topo === "full" ? thin : wire)); for (const [a, b] of bends) { if (Math.abs(a[1] - b[1]) > 1) { const out = 7, c = new THREE.QuadraticBezierCurve3(new THREE.Vector3(...a), new THREE.Vector3(a[0] - out * 2, (a[1] + b[1]) / 2, a[2] + out), new THREE.Vector3(...b)), t = new THREE.Mesh(new THREE.TubeGeometry(c, 24, n > 16 ? .12 : .22, 6), wire); t.raycast = () => {}; g.add(t); } else g.add(arc(a, b, lift(a, b), n > 16 ? .12 : .22, wire)); }

  // blocks: one instance per chip and block, then the switch's own row
  const rows = hub ? n + 1 : n, unit = new THREE.BoxGeometry(1, 1, 1); unit.translate(0, .5, 0);
  const grey = new THREE.Color(0x5a6474), col = (c, b, v) => (v === 0 ? grey : q.coll === "all_to_all" ? ramp(v === 1 ? c : b, n) : ramp(b, n)), M = new THREE.Matrix4();
  const spot = (c, b) => { const p = c === n ? hub : P[c], y = c === n ? 2 : SLAB; return [p[0] + ((b % side) - (side - 1) / 2) * cell, p[1] + y, p[2] + (Math.floor(b / side) - (side - 1) / 2) * cell]; };
  const tall = (v) => (v === 0 ? .12 : sums ? .35 + (high - .35) * v / n : high * .55), S = states(q);
  const field = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: .5, metalness: .1 }), rows * n); field.castShadow = field.receiveShadow = true; field.frustumCulled = false; field.raycast = () => {}; g.add(field);
  const put = (c, b, v) => { const [x, y, z] = spot(c, b), h = tall(v), w = c === n && v === 0 ? 0 : cell * .84, i = c * n + b; M.makeScale(w, c === n && v === 0 ? 0 : h, w).setPosition(x, y, z); field.setMatrixAt(i, M); field.setColorAt(i, col(c, b, v)); };
  // moving blocks
  const most = Math.max(1, ...steps.map((s) => s.moves.length)), fly = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: .4, metalness: .1, emissive: 0xffffff, emissiveIntensity: .08 }), most); fly.frustumCulled = false; fly.raycast = () => {}; fly.count = 0; g.add(fly);
  let shown = -2, paths = [];
  const start = (k, moving) => {
    shown = moving ? k : -1 - k; const s = S[k], st = steps[k], gone = new Set();
    if (moving && st.part !== "gather" && st.part !== "send") for (const m of st.moves) if (q.coll !== "all_to_all") gone.add(m.s * n + m.b); else if (Math.floor(m.b / n) === m.s) gone.add(m.s * n + (m.b % n));
    for (let c = 0; c < rows; c++) for (let b = 0; b < n; b++) put(c, b, gone.has(c * n + b) ? 0 : s[c * n + b]);
    field.instanceMatrix.needsUpdate = true; field.instanceColor.needsUpdate = true;
    paths = moving ? st.moves.map((m, i) => {
      const a2a = q.coll === "all_to_all", src = Math.floor(m.b / n), dst = m.b % n, A = spot(m.s, a2a ? (m.s === src ? dst : src) : m.b), B = spot(m.d, a2a ? (m.d === dst ? src : dst) : m.b), v = a2a ? 1 : Math.max(1, s[m.s * n + m.b]); fly.setColorAt(i, ramp(a2a ? src : m.b, n));
      return { A, B, w: cell * (m.half ? .5 : .84), h: Math.max(.35, tall(v)), via: hub && m.s < n && m.d < n ? [hub[0] + 4.5 * Math.cos((2 * Math.PI * m.s) / n), hub[1] + 3, hub[2] + 4.5 * Math.sin((2 * Math.PI * m.s) / n)] : null, up: m.s === n || m.d === n ? 1.5 : lift(A, B) };
    }) : []; fly.count = paths.length; if (fly.instanceColor) fly.instanceColor.needsUpdate = true;
  };
  const move = (u) => { const e = u * u * (3 - 2 * u); paths.forEach((p, i) => { let x, y, z; if (p.via) { const f = e < .5 ? e * 2 : e * 2 - 1, a = e < .5 ? p.A : p.via, b = e < .5 ? p.via : p.B; x = a[0] + (b[0] - a[0]) * f; y = a[1] + (b[1] - a[1]) * f + 6 * f * (1 - f); z = a[2] + (b[2] - a[2]) * f; } else { x = p.A[0] + (p.B[0] - p.A[0]) * e; y = p.A[1] + (p.B[1] - p.A[1]) * e + p.up * 4 * e * (1 - e); z = p.A[2] + (p.B[2] - p.A[2]) * e; } M.makeScale(p.w, p.h, p.w).setPosition(x, y, z); fly.setMatrixAt(i, M); }); fly.instanceMatrix.needsUpdate = true; };

  // the schedule as a strip: one bar per step, as long as the step takes
  const cost = steps.map((s) => words.hop + (busiest(q, s) / n) * words.wire), all = cost.reduce((a, b) => a + b, 0), parts = { reduce: C.ctrl, gather: C.array, exchange: C.vector, send: C.array }, names = { reduce: "Adding", gather: "Sharing", exchange: "Exchanging", send: "Sending" };
  const line = strip(steps.map((s, i) => ({ time: cost[i], colour: parts[s.part], name: names[s.part] })), x0, z1 + 7, wide * .72, { title: "Schedule", rows: [["Steps", String(steps.length)], ["Bar length", "time of the step"]] }); g.add(line.group); labels.push(...line.labels);
  const far = topo === "torus3d" ? n - 1 : 0; labels.unshift({ title: `Chip ${far}`, sub: sums ? "taller blocks hold more chips' values" : q.coll === "all_to_all" ? "one colour per sending chip" : "one colour per block", at: [P[far][0], P[far][1] + SLAB + high * .5, P[far][2]], dx: far ? 50 : -60, dy: -70 });

  const total = Math.min(26, Math.max(4.5, steps.length * 1.1)), rest = 1.8; let clock = 0;
  const tick = (dt) => {
    if (!o.play) { const k = Math.min(steps.length, o.at); if (shown !== -1 - k) { start(k, false); line.at(k, 0); } return; }
    clock = (clock + dt) % (total + rest); const T = (clock / total) * all; let k = 0, t = T; while (k < steps.length && t >= cost[k]) t -= cost[k++];
    if (k >= steps.length) { if (shown !== -1 - steps.length) { start(steps.length, false); line.at(steps.length, 0); } return; }
    if (shown !== k) start(k, true); const u = t / cost[k]; move(u); line.at(k, u);
  };
  tick(0);
  // every network is drawn at one size, so the camera can stay where the reader left it
  const ext = Math.max(wide, (z1 - z0) * 1.28, top * 2), k = 64 / ext, all3 = new THREE.Group(), y0 = top ? 0 : 6; g.scale.setScalar(k); g.position.set(0, y0, 0); all3.add(g);
  return { group: all3, labels: labels.map((l) => ({ ...l, at: [l.at[0] * k, l.at[1] * k + y0, l.at[2] * k] })), tick, steps: steps.length, playback: all / total, view: { target: [9, 6, 10], dist: 146, az: 18, el: 36, span: 42 } };
}
