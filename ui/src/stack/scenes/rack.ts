// @ts-nocheck
import { THREE, C, mat, copper, box } from "../stage";
import { heat } from "./package";
import { arc, strip } from "./scaleparts";

const S = 1 / 20;                                      // drawing units per millimetre
/** Racks at their real outline. d is the step's own data, r the priced rack, w what to say about each part. */
export function buildRack(d, r, o, w) {
  const g = new THREE.Group(), labels = [], W = d.outline_mm.width * S, H = d.outline_mm.height * S, D = d.outline_mm.depth * S, U = d.unit_mm * S, T = { w: d.tray_mm.width * S, h: d.tray_mm.height * S, d: d.tray_mm.depth * S };
  const chips = o.n, racks = Math.max(1, Math.ceil(chips / 72)), up = r.levels[0], out = r.levels[1], perRack = Math.min(chips, 72), used = Math.ceil(perRack / d.chips_per_tray), switches = up.switches / racks, net = out ? Math.ceil((out.leaves + out.spines) / 40) : 0, pitch = W * 1.12, total = racks + net, rx = (i) => (i - (total - 1) / 2) * pitch;
  // the empty units are split between top and bottom: where they sit is ours
  const units = d.order.reduce((s, q) => s + q[1], 0), spare = Math.floor(H / U) - units, slots = []; let y = H - Math.floor(spare / 2) * U - U; for (const [kind, count] of d.order) for (let i = 0; i < count; i++) { slots.push({ kind, i, y }); y -= U; }
  const comp = slots.filter((q) => q.kind === "compute"), sw = slots.filter((q) => q.kind === "switch"), front = D / 2 - 2, z0 = front - T.d / 2, pull = o.pull * T.d * .82, pulled = [comp[4], sw[4]];
  const hot = Math.max(w.computeTray, w.switchTray, 1), tone = { management: C.vector, power: C.steel, compute: o.power ? heat(w.computeTray / hot) : C.array, switch: o.power ? heat(w.switchTray / hot) : C.ctrl }, off = 0x67717f;
  const cube = new THREE.BoxGeometry(1, 1, 1), M = new THREE.Matrix4(), put = (list, m, info) => { if (!list.length) return null; const im = new THREE.InstancedMesh(cube, m, list.length); list.forEach(([a, b, c, x, yy, z, colour], i) => { M.makeScale(a, b, c).setPosition(x, yy + b / 2, z); im.setMatrixAt(i, M); if (colour !== undefined) im.setColorAt(i, new THREE.Color(colour)); }); im.castShadow = im.receiveShadow = true; if (info) im.userData.info = info; g.add(im); return im; };
  const white = () => new THREE.MeshStandardMaterial({ roughness: .5, metalness: .25 }), kinds = { management: [], power: [], compute: [], switch: [] }, faces = [], frame = [], spine = [], bars = [];
  const lit = (q, rack) => q.kind !== "compute" || q.i + (q.y < sw[8].y ? 10 : 0) < used;
  for (let k = 0; k < total; k++) {
    const x = rx(k), post = 1.6; for (const sx of [-1, 1]) for (const sz of [-1, 1]) frame.push([post, H, post, x + sx * (W / 2 - post / 2), 0, sz * (D / 2 - post / 2)]); for (const yy of [0, H - post]) for (const sx of [-1, 1]) frame.push([post, post, D, x + sx * (W / 2 - post / 2), yy, 0]); for (const yy of [0, H - post]) for (const sz of [-1, 1]) frame.push([W, post, post, x, yy, sz * (D / 2 - post / 2)]);
    if (k >= racks) continue;
    for (const q of slots) { const move = k === 0 && pulled.includes(q) ? pull : 0, active = lit(q, k); kinds[q.kind].push([T.w, T.h, T.d, x, q.y, z0 + move, active ? 0x7d8896 : off]); faces.push([T.w, T.h * .92, .7, x, q.y + T.h * .04, front + .35 + move, active ? tone[q.kind] : off]); if (q.kind === "compute") for (let p = 0; p < 4; p++) faces.push([2.6, .9, .4, x - T.w * .3 + p * 3.4, q.y + .6, front + .75 + move, 0x1c2430]); if (q.kind === "power") for (let p = 0; p < 6; p++) faces.push([2.9, 1.5, .3, x - T.w / 2 + (p + .5) * T.w / 6, q.y + .3, front + .75, 0x3a4350]); }
    const hi = comp[0].y + U, lo = comp[comp.length - 1].y; for (const c of [-1.5, -.5, .5, 1.5]) spine.push([3.4, hi - lo, 2.6, x + c * 4.4, lo, z0 - T.d / 2 - 2.4]); bars.push([1.2, H * .8, 2.4, x + W / 2 - 4, H * .08, z0 - T.d / 2 - 3]);
  }
  put(frame, mat(C.dark, { metal: .5, rough: .5 }), { title: "Rack", rows: w.outline }); for (const k of Object.keys(kinds)) put(kinds[k], white(), w.trays[k]); const face = put(faces, white()); face.raycast = () => {}; put(spine, copper(), { title: "Cable cartridges", rows: w.spine }); put(bars, copper(), { title: "Bus bar", rows: [["Rating", "1,400 A"]] });
  // what is inside the pulled trays
  if (o.pull > .1) {
    const inside = (q, count, make) => { const cx = rx(0), zc = z0 + pull; for (let i = 0; i < count; i++) make(cx, q.y + T.h, zc, i); };
    const side = Math.max(2, w.die_mm * S), pw = side + 24 * S * 1, info = { title: "Our chip", rows: w.chip, go: "package" };
    inside(pulled[0], 4, (x, yy, z, i) => { const px = x + (i % 2 ? 1 : -1) * T.w * .22, pz = z + (i < 2 ? .08 : .34) * T.d; g.add(box(pw + 1, .25, pw + 1, mat(C.organic, { rough: .7 }), px, yy, pz, info), box(side, .3, side, mat(C.array, { metal: .3 }), px, yy + .25, pz, info)); });
    const here = Math.min(6, Math.round(switches / 9 + (4 < (switches % 9) ? .5 : -.49)) || Math.ceil(switches / 9)); inside(pulled[1], here, (x, yy, z, i) => g.add(box(2.6, .4, 2.6, mat(C.ctrl, { metal: .3 }), x + ((i % 3) - 1) * 5.4, yy, z + (Math.floor(i / 3) * .3 + .02) * T.d, w.trays.switch)));
  }
  // leaf and spine switches in racks of their own, and the fibre to them
  if (out) {
    const rowsN = []; for (let i = 0; i < out.leaves + out.spines; i++) rowsN.push([T.w, T.h, T.d * .86, rx(racks + Math.floor(i / 40)), H - (4 + (i % 40)) * U, front - T.d * .43, i < out.leaves ? C.sram : C.vector]); put(rowsN, white(), { title: "Leaf and spine switches", rows: w.fabric });
    for (let k = 0; k < racks; k++) g.add(arc([rx(k), H, -D * .2], [rx(racks + (k % net)), H, -D * .2], 5 + (racks - k) * 1.6, .28, mat(C.glass, { glow: .25 })));
    labels.push({ title: "Leaf and spine switches", sub: `${out.leaves} + ${out.spines}, reached by optics`, at: [rx(racks), H * .86, front], dx: 34, dy: -70 });
  }
  const stripZ = D / 2 + 16 + (o.pull > .1 ? pull * .75 : 0), length = Math.max(total * pitch * .6, 52), line = strip([{ name: "Working", time: r.compute + r.bubble, colour: C.array, sub: w.times[0] }, ...(r.comm ? [{ name: "Network", time: r.comm, colour: C.ctrl, sub: w.times[1] }] : [])], -Math.max(total * pitch / 2, 40), stripZ, length, { title: "One step", rows: [["Bar length", "time"]] }); if (o.back) { const lamp = new THREE.DirectionalLight(0xffffff, 1.6); lamp.position.set(-60, 90, -120); g.add(lamp); } else { g.add(line.group); labels.push(...line.labels); }
  const x9 = rx(racks - 1) + T.w / 2; labels.push({ title: "Compute trays", sub: `${used} of 18 ${racks > 1 ? "in each rack " : ""}used, 4 chips each`, at: [x9, comp[2].y, front], dx: 70, dy: -40 }, { title: "Switch trays", sub: `9 trays, the engine counts ${Math.round(switches)} switch chip${switches > 1 ? "s" : ""}`, at: [x9, sw[4].y, front], dx: 70, dy: -6 }, ...(racks > 1 ? [] : [{ title: "Power shelves", sub: "33 kW each", at: [x9, slots[3].y, front], dx: 70, dy: -70 }]));

  // bytes on the spine: from each working tray to the switch trays and back, only while the network part of the step runs
  const act = comp.filter((q) => lit(q, 0)), n = racks * act.length * 2, fly = new THREE.InstancedMesh(new THREE.SphereGeometry(.75, 8, 6), mat(C.light, { glow: 1.2 }), Math.max(1, n)); fly.count = 0; fly.frustumCulled = false; fly.raycast = () => {}; g.add(fly);
  const span = [2.4, Math.max(1.6, Math.min(8, (2.4 * r.comm) / (r.compute + r.bubble || 1)))], whole = span[0] + span[1]; let clock = 0, was = -1; const zb = z0 - T.d / 2 - 4.4;
  const tick = (dt) => {
    if (!o.play) { if (was !== -2) { was = -2; fly.count = 0; line.at(0, 0); } return; } clock = (clock + dt) % whole; const k = clock < span[0] || !r.comm ? 0 : 1, u = k ? (clock - span[0]) / span[1] : clock / (r.comm ? span[0] : whole);
    if (was !== k) { was = k; fly.count = k ? n : 0; } line.at(k, u); if (!k) return;
    let i = 0; for (let a = 0; a < racks; a++) for (let j = 0; j < act.length; j++) for (let t = 0; t < 2; t++) { const f = (u * 3 + t * .5) % 1, to = sw[(j + t * 4) % 9].y, from = act[j].y, v = f < .5 ? f * 2 : 2 - f * 2; M.makeTranslation(rx(a) + ((j % 4) - 1.5) * 4.4 + (t ? .9 : -.9), from + (to - from) * v + U / 2, zb); fly.setMatrixAt(i++, M); } fly.instanceMatrix.needsUpdate = true;
  };
  tick(0);
  const k = 78 / Math.max(H * 1.12, total * pitch * 1.02), all = new THREE.Group(); g.scale.setScalar(k); all.add(g);
  return { group: all, labels: labels.map((l) => ({ ...l, at: l.at.map((v) => v * k) })), tick, view: { target: [9, 25, 4], dist: 192, az: 30, el: 13, span: 60 }, back: { target: [-9, 27, 0], dist: 188, az: 205, el: 14, span: 60 } };
}
