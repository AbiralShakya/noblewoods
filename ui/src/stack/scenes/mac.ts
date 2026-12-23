// @ts-nocheck
import { THREE, C, mat, box } from "../stage";
const PX = 3.5, PZ = 2.35, ROW = 1.4;
// standard-cell widths in um; every cell is 1.4 um deep. A full adder is drawn as two halves: carry, then sum.
const WIDE = { reg: 3.23, fa: 3.04, ha: 1.9, and: .76, mux: 1.33, xor: 1.14, one: .5, in: .5 };
const NAME = { reg: "Flip-flop", fa: "Full adder", ha: "Half adder", and: "AND gate", mux: "Multiplexer", xor: "XOR gate", one: "Constant or sign bit", in: "Wire" };
const PART = { hold: ["Other registers", 0x8b79d9], a: ["Activation register", 0x8b79d9], w: ["Weight register", 0x8b79d9], decode: ["Exponent decoders", 0x64748c], partial: ["Partial products", 0x3f78dd], tree: ["Adder tree", 0x2fa08d], carry: ["Carry chain", 0x2fa08d], exponent: ["Exponent adder", 0x64748c], shift: ["Shifter", 0x4a9bc4], sign: ["Sign", 0x64748c], before: ["Sum from the cell above", 0x64748c], add: ["Running-sum adder", 0x2fa08d], sum: ["Sum register", 0x8b79d9] };
const OFF = new THREE.Color(0x9aa6b8), DIM = new THREE.Color(0x7d899c), SPARE = new THREE.Color(0xdfa245);
/** The cells of one multiply-add, laid out by bit weight: the ones column on the right, later logic nearer the viewer. m: macBits.mac. */
export function buildMac(m, o) {
  const g = new THREE.Group(), cols = m.width, across = Math.max(cols, o.span, m.rows[0].cells.length + 1 + m.rows[1].cells.length, o.hold ? o.hold.reduce((n, [, b]) => n + b + 1, -1) : 0), X = c => ((across - 1) / 2 - c) * PX, off = o.dark ? DIM : OFF, one = new THREE.BoxGeometry(1, 1, 1), M = new THREE.Matrix4(), P = new THREE.Vector3(), Q = new THREE.Quaternion(), S = new THREE.Vector3(), col = new THREE.Color(), sets = {}, edges = {};
  let z = 0, last = null, order = 0; const add = (part, x, at, w, v, spare, step) => (sets[part] ??= []).push({ x, z: at, w, v, spare, step }), pads = {};
  if (o.hold) { const n = o.hold.length; let c = 0; o.hold.forEach(([, bits], k) => { for (let i = 0; i < bits; i++) add("hold", X(c++), z, WIDE.reg, 0, false, 0); if (k < n - 1) c++; }); z += PZ; }
  const aBits = m.rows[0].cells.length;
  m.rows.forEach((r, i) => {
    if (r.part === "w") { r.cells.forEach(c => add("w", X(c.col + aBits + 1), edges.a[0], WIDE.reg, c.v, false, 0)); edges.w = [edges.a[0], edges.a[0]]; return; }
    if (r.part === "exponent") z -= PZ; else if (last && r.part !== last) z += .9; order++;
    edges[r.part] ??= [z, 0]; edges[r.part][1] = Math.max(edges[r.part][1], z);
    for (const c of r.cells) {
      const w = WIDE[c.kind], spare = (r.part === "add" || r.part === "sum") && c.col >= o.need;
      if (c.carry !== undefined) { add(r.part, X(c.col) - w / 4, z, w / 2 - .06, c.carry, spare, order); add(r.part, X(c.col) + w / 4, z, w / 2 - .06, c.v, spare, order); } else add(r.part, X(c.col), z, w, c.v, spare, order);
    }
    last = r.part; z += PZ;
  });
  const depth = z, mid = depth / 2, meshes = [], drawn = (kinds) => kinds.filter(([, n]) => n).map(([k, n]) => [NAME[k], `${n}`]);
  for (const [part, list] of Object.entries(sets)) {
    const im = new THREE.InstancedMesh(one, new THREE.MeshStandardMaterial({ metalness: .1, roughness: .5 }), list.length), kinds = {}; m.rows.filter(r => r.part === part).forEach(r => r.cells.forEach(c => { kinds[c.kind] = (kinds[c.kind] ?? 0) + 1; }));
    const spare = list.filter(c => c.spare).length; im.userData.info = { title: PART[part][0], rows: [...(part === "hold" ? o.hold.map(([t, n]) => [t, `${n} flip-flops`]) : drawn(Object.entries(kinds))), ...(spare && o.need < cols ? [["Bits never needed", `${cols - o.need} of ${cols}`]] : [])] };
    im.castShadow = im.receiveShadow = true; im.frustumCulled = false; g.add(im); meshes.push({ im, list, on: new THREE.Color(PART[part][1]), flat: part === "before" });
  }
  const steps = order, paint = at => { for (const { im, list, on, flat } of meshes) { list.forEach((c, i) => { const lit = c.v && c.step <= at, h = flat ? (lit ? .7 : .25) : lit ? 2.1 : .5; im.setMatrixAt(i, M.compose(P.set(c.x, .12 + h / 2, c.z - mid), Q, S.set(c.w, h, ROW))); col.copy(lit ? on : off); if (c.spare) col.lerp(SPARE, lit ? .75 : .55); im.setColorAt(i, col); }); im.instanceMatrix.needsUpdate = true; im.instanceColor.needsUpdate = true; } };
  g.add(box(across * PX + 4, 1, depth + 3, mat(o.dark ? 0x323b4a : C.silicon, { metal: .3, rough: .5 }), 0, -1, -PZ / 2, null));
  // a lighter pad under each part, so the parts read as blocks
  for (const [part, list] of Object.entries(sets)) { const key = part === "carry" ? "tree" : part === "w" || part === "hold" ? "a" : part, q = (pads[key] ??= [1e9, -1e9, 1e9, -1e9]); for (const c of list) { q[0] = Math.min(q[0], c.x - c.w / 2); q[1] = Math.max(q[1], c.x + c.w / 2); q[2] = Math.min(q[2], c.z); q[3] = Math.max(q[3], c.z); } }
  for (const q of Object.values(pads)) g.add(box(q[1] - q[0] + 1.6, .12, q[3] - q[2] + ROW + .9, mat(o.dark ? 0x4a5568 : 0xd3dae4, { metal: .05, rough: .8 }), (q[0] + q[1]) / 2, 0, (q[2] + q[3]) / 2 - mid, null, false));
  paint(1e9); let t = steps * .2, shown = 1e9; const tick = dt => { t += dt; const k = Math.floor(t / .2) % (steps + 28), at = k > steps ? 1e9 : k; if (at !== shown) { shown = at; paint(at); } };
  const L = (part, x, title, sub, dx, dy) => edges[part] && { title, sub, at: [x, 1.2, (edges[part][0] + edges[part][1]) / 2 - mid], dx, dy };
  const labels = [L("a", X(4), "Activation", o.aText, 60, -44), L("w", X(aBits + 1 + m.rows[1].cells.length / 2), "Weight", o.wText, ...(o.hold ? [10, -44] : [-30, 26])), L("partial", X(o.span - 3), "Partial products", o.partials, -110, -10), L("tree", X(o.span - 1), "Adder tree", `${m.levels} levels, then a carry chain`, -130, -10), L("sum", X(cols - 3), "Sum register", o.sumText, 20, 60), o.need < cols && L("add", X(cols - 1 - (cols - o.need) / 2), "Spare bits", `${cols - o.need} of ${cols} can never be needed`, -6, -120)].filter(Boolean);
  // every format fills the same width, so the camera need not move
  const wide = 112, fit = wide / (across * PX); g.scale.setScalar(fit); for (const l of labels) l.at = l.at.map(v => v * fit);
  return { group: g, labels, tick, view: { target: [0, 0, wide * .17], dist: wide * 1.72, az: 0, el: 54, span: wide * .75, floor: -1.05 }, mac: m };
}
