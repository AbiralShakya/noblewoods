// @ts-nocheck
import { THREE, C, mat, box } from "../stage";
import { ramp, rods, strip } from "./scaleparts";

const TALL = 7, GAP = 4.4, THICK = .55, MOST = 16;
/** One layer's matrices as upright sheets: height is the model's hidden width, length the matrix's other side, both to one
 *  scale. Tensor parallel cuts the length; data parallel copies; expert parallel deals the experts out; a pipeline deals the
 *  layers out. `o.apart` runs from 0 (the whole layer) to 1 (each chip's own part). */
export function buildParallel(m, o, w) {
  // drawn with the sheets along z, then turned a quarter so that their faces meet the reader: (x, z) becomes (z, -x)
  const g = new THREE.Group(), turned = new THREE.Group(), labels = [], { groups, cut, mode } = o, n = groups * cut, h = m.shape.hidden, unit = TALL / h, sheets = m.matrices, experts = sheets.some((s) => s[4] > 1) ? m.shape.experts : 0;
  const cols = Math.min(cut, MOST), rows = Math.min(groups, Math.max(1, Math.floor(MOST / cols))), layers = mode.startsWith("pp"), byExpert = mode === "ep";
  // columns of sheets along x, for one chip: { x, len, op, start(c), size(c) }
  const each = byExpert ? m.shape.experts / groups : experts, dealt = byExpert ? Math.max(1, Math.min(Math.floor(each), Math.max(1, Math.floor(24 / rows)))) : Math.min(experts, 12);
  const cards = [], names = []; let x = 0; const kv = m.shape.kv_heads;
  if (layers) { const per = Math.max(1, Math.round(m.shape.runs / groups)), show = Math.min(per, 12), L = Math.max(...sheets.map((s) => (s[3] === "in" ? s[1] : s[2]))); for (let i = 0; i < show; i++) { cards.push({ x, len: L, op: 0, kind: "out" }); x += 1.1; } names.push({ card: 0, title: `${Math.floor(m.shape.runs / groups)}${m.shape.runs % groups ? ` or ${Math.ceil(m.shape.runs / groups)}` : ""} layers in each stage`, sub: show < per ? `${show} drawn` : "one sheet is one layer" }); }
  else sheets.forEach(([name, ins, outs, kind, copies], k) => {
    const len = kind === "in" ? ins : outs, op = /MLP|Expert/.test(name) ? 1 : 0, card = cards.length; if (copies > 1) { for (let i = 0; i < dealt; i++) { cards.push({ x, len, op, kind, expert: i }); x += byExpert ? 1.15 : .9; } x += GAP - .9; } else { cards.push({ x, len, op, kind }); x += GAP; }
    names.push({ title: name, sub: `${ins.toLocaleString("en-US")} × ${outs.toLocaleString("en-US")}${copies > 1 ? `, ${copies} of them` : ""}`, card });
  });
  const long = Math.max(...cards.map((c) => c.len)) * unit, broad = x, deep = cut > 1 ? long / cut : long, gz = cut > 1 ? Math.max(2.4, deep * .35) : 4, gx = 5, want = Math.sqrt(rows * ((deep + gz) / (broad + gx)) * .8), ncol = cut > 1 ? rows : Array.from({ length: rows }, (_, i) => i + 1).filter((v) => rows % v === 0).reduce((a, b) => (Math.abs(Math.log(b / want)) < Math.abs(Math.log(a / want)) ? b : a)), nrow = cut > 1 ? cols : Math.ceil(rows / ncol);
  // where a chip goes when taken apart, and its share along the length
  const home = (r, c) => (cut > 1 ? [(r - (rows - 1) / 2) * (broad + gx), (c - (cols - 1) / 2) * (deep + gz)] : [((r % ncol) - (ncol - 1) / 2) * (broad + gx), (Math.floor(r / ncol) - (nrow - 1) / 2) * (deep + gz)]);
  const share = (c, kind) => { if (cut === 1) return [0, 1]; if (kind === "kv" && kv < cut) return [Math.floor((c * kv) / cut) / kv, 1 / kv]; return [c / cut, 1 / cut]; };
  const items = [], P = [], e = o.apart; const tone = (r, c) => (mode === "tp" ? ramp(c, cols) : cut > 1 ? ramp(r * cols + c, rows * cols) : ramp(r, rows));
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const [hx, hz] = home(r, c), i = P.length, zc = cut > 1 ? (((c + .5) / cut - .5) * long) : 0, stagger = byExpert || layers ? 0 : r * .09;
    const bx = layers ? (r - (rows - 1) / 2) * (cards.length * 1.1 + .4) : 0; P.push([(hx * e) + (1 - e) * (bx + stagger), hz * e + zc * (1 - e)]);
    for (const q of cards) { const [s0, sz] = share(c, q.kind), l = q.len * unit, z = ((s0 + sz / 2) - .5) * l, whole = [bx + q.x - broad / 2 + stagger, z], part = [hx + q.x - broad / 2, hz]; const ex = byExpert && q.expert !== undefined ? whole[0] + (r - (rows - 1) / 2) * .07 : whole[0] + (q.kind === "kv" && kv < cut ? (c % (cut / kv)) * .12 : 0); items.push({ x: ex + (part[0] - ex) * e, z: whole[1] + (part[1] - whole[1]) * e, d: sz * l * .985, op: q.op, chip: i, c: tone(r, c) }); }
  }
  // chips under their parts
  const base = mat(C.dark, { metal: .3, rough: .5, alpha: .25 + .75 * Math.min(1, e * 1.5) });
  P.forEach(([px, pz], i) => { if (e > .12) g.add(box(broad + 1.6, .7, deep + Math.min(gz * .6, 2), base, px, 0, pz, { title: `Chip ${i}`, rows: w.chip(i, Math.floor(i / cols), i % cols) }, rows * cols <= 16)); });
  const cube = new THREE.BoxGeometry(1, 1, 1); cube.translate(0, .5, 0); const M = new THREE.Matrix4(), im = new THREE.InstancedMesh(cube, new THREE.MeshStandardMaterial({ roughness: .5, metalness: .08 }), items.length); im.castShadow = im.receiveShadow = true; im.frustumCulled = false;
  items.forEach((q, i) => { M.makeScale(THICK, TALL, q.d).setPosition(q.x, .7, q.z); im.setMatrixAt(i, M); }); im.userData.info = { title: "Weight sheets", rows: w.sheets }; g.add(im);
  const dull = new THREE.Color(0x9aa5b5), light = (op) => { items.forEach((q, i) => im.setColorAt(i, op < 0 || layers || q.op === op ? q.c : q.c.clone().lerp(dull, .72))); im.instanceColor.needsUpdate = true; };
  light(-1);

  // who sends to whom in each network stage
  const id = (r, c) => r * cols + c, pairs = { ring: [], all: [], hop: [], group: [] };
  for (let r = 0; r < rows; r++) { if (cols > 1) for (let c = 0; c < cols; c++) pairs.ring.push([id(r, c), id(r, (c + 1) % cols)]); if (rows > 1) for (let c = 0; c < cols; c++) { pairs.group.push([id(r, c), id((r + 1) % rows, c)]); if (r + 1 < rows) pairs.hop.push([id(r, c), id(r + 1, c)]); for (let s = 0; s < rows; s++) if (s !== r) pairs.all.push([id(r, c), id(s, c)]); } }
  const extentX = Math.max(...P.map((p) => Math.abs(p[0]))) + broad / 2 + 1, extentZ = Math.max(...P.map((p) => Math.abs(p[1]))) + (e > .5 ? deep : long) / 2 + 1, top = TALL + 1.4;
  const big = Math.max(...Object.values(pairs).map((v) => v.length), 1), fly = new THREE.InstancedMesh(cube, new THREE.MeshStandardMaterial({ color: C.light, emissive: C.light, emissiveIntensity: .5, roughness: .4 }), big); fly.frustumCulled = false; fly.count = 0; fly.raycast = () => {}; g.add(fly);
  // a switched network is a bar over the chips; a board joins them directly
  const hubY = top + 6, hub = w.hub && P.length > 1 && e > .12, near = ([px, pz]) => [Math.max(-1.2, Math.min(1.2, px)), hubY + .2, pz * .82]; if (hub) { g.add(box(4, 1.2, extentZ * 1.7, mat(C.interposer, { metal: .4, rough: .35 }), 0, hubY, 0, { title: "Switches", rows: w.hub }), rods(P.map((p) => [[p[0], top - 1, p[1]], near(p)]), .09, mat(C.steel, { metal: .6, rough: .35, alpha: .8 }))); }
  else for (const k of new Set(w.stages.filter((s) => s.pairs).map((s) => s.pairs))) { const seg = pairs[k].map(([a, b]) => [[P[a][0], top, P[a][1]], [P[b][0], top, P[b][1]]]); if (seg.length && e > .12) g.add(rods(seg, .13, mat(C.steel, { metal: .6, rough: .35 }))); }
  const line = w.stages.length ? strip(w.stages, -Math.max(extentZ, 16), extentX + 4, Math.max(extentZ * 2, 32) * .62, { title: "One layer", rows: [["Bar length", "time of the part"]] }) : null; if (line) turned.add(line.group);
  const wanted = names.length > 4 ? names.filter((q) => !/Output|down/.test(q.title)) : names, stageLabels = line ? line.labels : [];
  wanted.slice(0, 4).forEach((q, i) => labels.push({ title: q.title, sub: q.sub, at: [items[q.card].z - items[q.card].d * .4, TALL * .8, -items[q.card].x], dx: -46, dy: -30 - i * 26 }));
  labels.push(...stageLabels.filter((l, i, all) => all.findIndex((q) => q.title === l.title) === i).slice(0, 3));

  // play the layer: the pin moves in true proportion but slows down in the short parts so that they can be seen
  const span = w.stages.map((s) => Math.max(s.pairs ? .9 : .7, (6 * s.time) / (w.stages.reduce((a, b) => a + b.time, 0) || 1))), total = span.reduce((a, b) => a + b, 0); let clock = 0, was = -1;
  const tick = (dt) => {
    if (!line || !o.play) { if (was !== -2) { was = -2; fly.count = 0; light(-1); line?.at(0, 0); } return; }
    clock = (clock + dt) % total; let k = 0, t = clock; while (k < span.length - 1 && t >= span[k]) t -= span[k++]; const s = w.stages[k], u = t / span[k];
    if (was !== k) { was = k; light(s.pairs ? -1 : s.op); fly.count = s.pairs && e > .12 ? pairs[s.pairs].length : 0; }
    if (fly.count) {
      const r = s.pairs === "ring" || s.pairs === "group" ? (u * 2) % 1 : u, size = s.pairs === "all" ? .7 : 1.1;
      pairs[s.pairs].forEach((pair, i) => {
        const [a, b0] = s.back ? [pair[1], pair[0]] : pair, b = w.inSwitch && s.pairs === "ring" ? a : b0, A = P[a], B = P[b]; let x, y, z;
        if (hub) { const up = r < .5, f = up ? r * 2 : r * 2 - 1, m = near(up ? A : B), p = up ? A : B, v = up ? f : 1 - f; x = p[0] + (m[0] - p[0]) * v; y = top - 1 + (hubY - top + 1) * v; z = p[1] + (m[2] - p[1]) * v; } else { x = A[0] + (B[0] - A[0]) * r; y = top - .5 + 5 * r * (1 - r); z = A[1] + (B[1] - A[1]) * r; }
        M.makeScale(size, size, size).setPosition(x, y, z); fly.setMatrixAt(i, M);
      });
      fly.instanceMatrix.needsUpdate = true;
    }
    line.at(k, u);
  };
  tick(0);
  g.rotation.y = Math.PI / 2; turned.add(g); const k = 68 / Math.max(extentZ * 2 + extentX * .35, extentX * 2 * 1.45, 32), all = new THREE.Group(); turned.scale.setScalar(k); all.add(turned);
  return { group: all, labels: labels.map((l) => ({ ...l, at: l.at.map((v) => v * k) })), tick, drawn: rows * cols, of: n, view: { target: [7, 1, 9], dist: 138, az: 20, el: 34, span: 46 } };
}
