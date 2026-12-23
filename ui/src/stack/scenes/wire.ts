// @ts-nocheck
import { THREE, C, mat, copper, box, many } from "../stage";
const LOW = new THREE.Color(0x3a63b8), MID = new THREE.Color(0xc9ced8), HIGH = new THREE.Color(0xf08a24);
/** 0 is 0 V, 1 is the full level. */
export const shade = (x, out) => (x < .5 ? out.copy(LOW).lerp(MID, Math.max(0, x) * 2) : out.copy(MID).lerp(HIGH, Math.min(1, x) * 2 - 1));
const SPAN = 27, BX = 9, BZ = 7;
/** The metal stack cut open in steps, and one bus wire leaving it. Everything but the wire's length and the repeater markers is on one scale.
 *  node: steps/wire.py; route: one of its wires; sol: wireSolve. */
export function buildWire(node, route, sol, o) {
  const g = new THREE.Group(), top = node.stack.at(-1), H = top[4] + top[3], u = 12 / H, D = node.device, L = node.stack.findIndex(m => m[0] === route.layer), n = sol.nodes / sol.per, S = sol.per - 1;
  const nm = x => (x >= .995 ? `${+x.toFixed(2)} µm` : `${Math.round(x * 1000)} nm`), parity = i => (i - L) % 2 === 0;     // the chosen layer runs along the bus
  const sil = () => mat(C.silicon, { metal: .35, rough: .35 }), bare = Math.min(.5, (D.cell_um * u) / BZ + .03), front = i => BZ / 2 - BZ * (bare + (i / node.stack.length) * (.84 - bare));   // one row of transistors is left uncovered
  g.add(box(BX, 2.4, BZ, sil(), 0, -2.4, 0, { title: "Silicon", rows: [["Drawn", "the top 2.4 units only"], ["Real wafer", "hundreds of µm before thinning"]] }));
  // transistors: gates across rows of n and p devices
  const cpp = D.cpp_um * u, cell = D.cell_um * u, rows = Math.max(1, Math.floor(BZ / cell)), gates = Math.floor((BX - .3) / cpp), one = new THREE.BoxGeometry(1, 1, 1), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), Z = new THREE.Vector3();
  const boxes = (list, m, info) => { const im = new THREE.InstancedMesh(one, m, list.length); list.forEach(([w, h, d, x, y, z], i) => im.setMatrixAt(i, M.compose(P.set(x, y + h / 2, z), Q, Z.set(w, h, d)))); im.castShadow = list.length < 3000; im.receiveShadow = true; im.userData.info = info; g.add(im); return im; };
  const planar = D.kind === "planar", tInfo = { title: planar ? "Planar transistors" : "FinFET transistors", rows: planar ? [["Gate length", nm(D.gate_um)], ["Gate pitch", nm(D.cpp_um)], ["Row height", nm(D.cell_um)], ["Smallest inverter", `${nm(D.wn_um)} and ${nm(D.wp_um)} wide`]] : [["Gate length", nm(D.gate_um)], ["Gate pitch", nm(D.cpp_um)], ["Fin", `${(D.fin_um * 1000).toFixed(1)} nm wide, ${nm(D.fin_h_um)} tall`], ["Fin pitch", nm(D.fin_pitch_um)]] };
  const act = [[], []], poly = [], ct = [], x0 = -(gates - 1) / 2 * cpp, zr = r => BZ / 2 - cell * (r + .5) - (BZ - rows * cell) / 2;
  for (let r = 0; r < rows; r++) {
    for (let t = 0; t < 2; t++) {                                                                       // n toward the viewer, p behind
      const w = planar ? (t ? D.wp_um : D.wn_um) * u : 3 * D.fin_pitch_um * u, z = zr(r) + (t ? -1 : 1) * cell * .24;
      if (planar) act[t].push([gates * cpp, .03 * u, w, 0, 0, z]); else for (let f = -1; f <= 1; f++) act[t].push([gates * cpp, D.fin_h_um * u, D.fin_um * u, 0, 0, z + f * D.fin_pitch_um * u]);
    }
    const gh = planar ? D.poly_h_um * u : D.fin_h_um * 1.7 * u; for (let k = 0; k < gates; k++) { poly.push([D.gate_um * u, gh, cell * .86, x0 + k * cpp, planar ? .032 * u : 0, zr(r)]); if (k < gates - 1) for (const s of [-1, 1]) ct.push([cpp * .32, node.stack[0][4] * u, cpp * .32, x0 + (k + .5) * cpp, 0, zr(r) + s * cell * .24]); }
  }
  boxes(act[0], mat(0x5fa28c, { rough: .5 }), tInfo); boxes(act[1], mat(0xb58a5a, { rough: .5 }), tInfo); boxes(poly, mat(0xb8483f, { rough: .45 }), tInfo); boxes(ct, mat(0x8f98a5, { metal: .7, rough: .35 }), { title: "Contacts", rows: [["Join", "transistors to the first metal"], ["Size", "drawn, not from the kit"]] });
  // metal layers, each cut back a step further than the one below
  node.stack.forEach(([name, w, p, t, z], i) => {
    const along = parity(i), f = front(i), depth = f + BZ / 2, list = [], tone = mat(new THREE.Color(C.copper).lerp(new THREE.Color(i % 2 ? 0xf0cba0 : 0xb8703c), .5).getHex(), { metal: .35, rough: .42 }), W = w * u, pu = p * u, T = t * u;
    if (along) for (let k = 0; ; k++) { const at = f - W / 2 - k * pu; if (at - W / 2 < -BZ / 2) break; list.push([BX, T, W, 0, z * u, at]); }
    else for (let k = 0; ; k++) { const at = -BX / 2 + W / 2 + k * pu; if (at + W / 2 > BX / 2) break; list.push([W, T, depth, at, z * u, f - depth / 2]); }
    boxes(list, tone, { title: / /.test(name) ? "Metal layer, roadmap pitch" : `Metal layer ${name}`, rows: [["Width and pitch", `${nm(w)}, ${nm(p)}`], ["Thickness", nm(t)], ["Above the silicon", nm(z)], ["Drawn", "every track filled"]] });
    if (i) { const below = node.stack[i - 1], bz = (below[4] + below[3]) * u, vh = z * u - bz, v = [], vw = Math.min(w, below[1]) * u, step = Math.max(pu, below[2] * u) * 2; for (let a = -BX / 2 + W / 2; a < BX / 2 - vw; a += step) for (let b = f - W / 2; b > -BZ / 2 + vw; b -= step) v.push([vw, vh, vw, a, bz, b]); if (v.length < 4000) boxes(v, mat(0x9aa3b0, { metal: .75, rough: .35 }), { title: "Vias", rows: [["Width", nm(Math.min(w, below[1]))], ["Placed", "for the drawing, one in two tracks"]] }); }
  });
  // the bus wire
  const R = route, layer = node.stack[L], W = R.width * u, T = layer[3] * u, y = layer[4] * u, pitch = (R.width + R.space) * u, zw = Math.min(front(L) - W / 2, 1), sx = BX / 2 + 1.1, len = SPAN / n, gapx = Math.min(.5, len * .16), slab = Math.max(3.4, pitch * 4.4);
  g.add(box(SPAN + 2.6, 2.4, slab, sil(), sx + SPAN / 2 - .1 + .1, -2.4, zw, null));
  const near = []; for (const k of [-2, -1]) near.push([SPAN, T, W, sx + SPAN / 2, y, zw + k * pitch]); for (const k of [1, 2]) near.push([1.2, T, W, sx + .3, y, zw + k * pitch]); boxes(near, mat(0xc4ab96, { metal: .2, rough: .55 }), { title: "Neighbouring bus wires", rows: [["Drawn", "two behind; two in front, cut short"], ["Gap", nm(R.space)], ["Coupling, each side", `${R.cc.toFixed(0)} fF/mm`]] });
  const secs = new THREE.InstancedMesh(one, new THREE.MeshStandardMaterial({ metalness: .25, roughness: .42 }), n * S), pil = new THREE.InstancedMesh(one, new THREE.MeshStandardMaterial({ metalness: .25, roughness: .42 }), 2 * n), col = new THREE.Color(), rep = [];
  const pw = Math.min(Math.max(W, .16), gapx * .8), usable = len - gapx; secs.frustumCulled = pil.frustumCulled = false; secs.castShadow = true;
  for (let s = 0; s < n; s++) { const a = sx + s * len + gapx / 2; for (let j = 0; j < S; j++) secs.setMatrixAt(s * S + j, M.compose(P.set(a + (j + .5) * usable / S, y + T / 2, zw), Q, Z.set(usable / S * 1.001, T, W))); pil.setMatrixAt(2 * s, M.compose(P.set(a + pw / 2, y / 2 + .1, zw), Q, Z.set(pw, y - .2, pw))); pil.setMatrixAt(2 * s + 1, M.compose(P.set(a + usable - pw / 2, y / 2 + .1, zw), Q, Z.set(pw, y - .2, pw))); rep.push([Math.min(1.1, gapx + 3 * pw), .42, Math.min(1.5, slab * .5), a - gapx / 2, 0, zw]); }
  const ps = sol.delay, wInfo = { title: "Bus wire", rows: [["Width and gap", `${nm(R.width)}, ${nm(R.space)}`], ["Resistance", `${Math.round(R.r).toLocaleString()} Ω/mm`], ["Capacitance", `${(R.cg + 2 * R.cc).toFixed(0)} fF/mm`], ["Delay, this drawing", Number.isFinite(ps) ? `${ps.toFixed(0)} ps` : "never arrives"], ["Length", `${o.mm} mm, not to scale`]] }; secs.userData.info = pil.userData.info = wInfo; g.add(secs, pil);
  boxes(rep, mat(C.array, { rough: .45 }), { title: o.swing ? "Low-swing driver" : n > 1 ? "Repeater" : "Driver", rows: [["Size", `${o.k} times the smallest inverter`], ["Spacing", `${(o.mm / n).toFixed(2)} mm`], ["Drawn", "as a marker, not to scale"]] });
  g.add(box(1.1, .42, Math.min(1.5, slab * .5), mat(C.vector), sx + SPAN + .3, 0, zw, { title: "Receiver", rows: [["Circuit", o.swing ? "clocked comparator" : "smallest inverter, then a flip-flop"]] }));
  const bar = node.stack.length > 6 && H > 5 ? 2 : H > .8 ? .2 : .1; g.add(box(bar * u, .12, .12, mat(C.dark), -BX / 2 + bar * u / 2, -2.4, BZ / 2 + .9, null, false));
  // playback: the solved frames, coloured by voltage
  const total = sol.frames, paint = f => { const b = f * sol.nodes; for (let s = 0; s < n; s++) { const q = b + s * sol.per; for (let j = 0; j < S; j++) secs.setColorAt(s * S + j, shade((sol.v[q + j] + sol.v[q + j + 1]) / 2 / sol.high, col)); pil.setColorAt(2 * s, shade(sol.v[q] / sol.high, col)); pil.setColorAt(2 * s + 1, shade(sol.v[q + S] / sol.high, col)); } secs.instanceColor.needsUpdate = pil.instanceColor.needsUpdate = true; };
  paint(0); let at = 0; const state = { frame: 0, onframe: null }, tick = dt => { at = (at + dt * total / o.seconds) % total; const f = Math.floor(at); if (f !== state.frame) { state.frame = f; paint(f); state.onframe?.(f); } };
  const mid = sx + SPAN / 2, labels = [
    { title: `Transistors, ${planar ? "planar" : "FinFET"}`, sub: `gates every ${nm(D.cpp_um)}`, at: [-BX / 2 + .3, .3, BZ / 2 - .2], dx: -34, dy: -20 },
    { title: `${node.stack.length} metal layers`, sub: `pitch ${nm(node.stack[0][2])} to ${nm(top[2])}`, at: [-BX / 2 + .1, 7.4, -BZ / 2 + .8], dx: -30, dy: -30 },
    { title: / /.test(R.layer) ? `Bus wire, ${nm(R.width + R.space)} pitch` : `Bus wire on ${R.layer}`, sub: `${o.mm} mm long, shortened to fit`, at: [sx + SPAN * .42, y + T, zw], dx: 20, dy: -84 },
    { title: o.swing ? "Low-swing driver" : n > 1 ? `${n} repeaters` : "Driver only", sub: n > 1 ? `one every ${(o.mm / n).toFixed(2)} mm, size ${o.k}` : `size ${o.k}`, at: [sx + (n > 1 ? Math.max(0, Math.round(n * .25) - (n > 8 ? 0 : 1)) * len : 0), .3, zw + .5], dx: 20, dy: 78 },
    { title: nm(bar), sub: "scale of everything but length", at: [-BX / 2 + bar * u / 2, -2.4, BZ / 2 + 1], dx: 14, dy: 34 }];
  const views = { all: { target: [mid - 4.6, -1.8, 0], dist: 68, az: 20, el: 22, span: 26, floor: -2.42 }, stack: { target: [0, 5.2, 0], dist: 33, az: 34, el: 22, span: 26, floor: -2.42 }, gates: { target: [planar ? .3 : 1, -.4, BZ / 2 - D.cell_um * u * .5], dist: planar ? 10 : 15, az: 22, el: 40, span: 26, floor: -2.42 }, wire: { target: [mid, y * .55, zw], dist: 40, az: 8, el: 16, span: 26, floor: -2.42 } };
  return { group: g, labels, view: views[o.focus] ?? views.all, focus: views, tick, state };
}
