// @ts-nocheck
import { THREE, C, mat, box, tube } from "../stage";
import { HIGH, LOW, at, player, volt } from "./vlsi";

export const leakOf = (d, node, flavour, T) => { const r = d.leak.filter((x) => x.node === node && x.flavour === flavour), f = (k) => { const ts = r.map((x) => x.temp); let i = 0; while (i < ts.length - 2 && T > ts[i + 1]) i++; const u = (T - ts[i]) / (ts[i + 1] - ts[i]); return Math.exp(Math.log(r[i][k]) * (1 - u) + Math.log(r[i + 1][k]) * u); }; return { channel: f("channel"), gate_off: f("gate_off"), body: f("body"), gate_on: f("gate_on") }; };
const arrow = (g, pts, r, color, info) => { const m = mat(color, { rough: .4, glow: .12 }), t = tube(pts, r, m, 40); t.userData.info = info; g.add(t); const a = new THREE.Vector3(...pts[pts.length - 2]), b = new THREE.Vector3(...pts[pts.length - 1]), c = new THREE.Mesh(new THREE.ConeGeometry(r * 2.1, r * 4, 18), m), dir = b.clone().sub(a).normalize(); c.position.copy(b).addScaledVector(dir, r * 1.6); c.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir); c.userData.info = info; g.add(c); };
const amp = (x) => (x >= 1e-6 ? `${(x * 1e6).toFixed(1)} µA` : x >= 1e-9 ? `${(x * 1e9).toFixed(1)} nA` : x >= 1e-12 ? `${(x * 1e12).toFixed(1)} pA` : `${(x * 1e15).toFixed(1)} fA`);
export { amp };

/** One transistor that is off, cut open, with the three ways current gets through. Arrow width follows the log of the current. */
function device(d, o) {
  const g = new THREE.Group(), k = leakOf(d, o.node, o.flavour, o.temp), L = [], per = o.node === 45 ? "per µm of width" : "per fin", R = (x) => Math.max(.12, .28 * (Math.log10(x) + 14)) * .62, info = (t, x) => ({ title: t, rows: [["Current", `${amp(x)}`], ["Per", o.node === 45 ? "µm of gate width" : "fin"]] });
  if (o.node === 45) {
    // to scale along the channel: 50 nm gate, one unit is 5 nm
    g.add(box(44, 12, 16, mat(0x8fa3b8, { rough: .7, alpha: .32 }), 0, 0, 0, { title: "Silicon body", rows: [["Tied to", "ground"]] })); for (const x of [-13.5, 13.5]) g.add(box(17, 5, 15.8, mat(x < 0 ? LOW : HIGH, { rough: .5, alpha: .75 }), x, 7.02, 0, { title: x < 0 ? "Source" : "Drain", rows: [["Voltage", x < 0 ? "0 V" : "1.1 V"]] }));
    g.add(box(10, .5, 16, mat(C.oxide, { rough: .2 }), 0, 12, 0, { title: "Gate oxide", rows: [["Drawn", "thicker than it is"]] }), box(10, 9, 16, mat(LOW, { rough: .45, alpha: .8 }), 0, 12.5, 0, { title: "Gate", rows: [["Voltage", "0 V, off"], ["Length", "50 nm"]] })); for (const x of [-6.6, 6.6]) g.add(box(3, 8, 16, mat(0xd6cfae, { rough: .8 }), x, 12, 0, { title: "Spacer" })); for (const x of [-15, 15]) g.add(box(5, 7, 5, mat(C.copper, { metal: .8, rough: .35 }), x, 12, 0, { title: "Contact" }));
    arrow(g, [[8, 10.2, 8.4], [3, 9.7, 8.8], [-3, 9.7, 8.8], [-7, 10.2, 8.4]], R(k.channel), 0xd0452f, info("Channel leakage", k.channel)); arrow(g, [[9, 10.9, 8.6], [6.4, 13.8, 9.2], [3.4, 15.8, 8.8]], R(k.gate_off), 0xdfa245, info("Gate tunnelling, off", k.gate_off)); arrow(g, [[17, 8.4, 8.6], [16.4, 5, 9], [15.6, 2.4, 8.8]], R(k.body), 0x8b79d9, info("Junction leakage", k.body));
    L.push({ title: "Channel", sub: `${amp(k.channel)} ${per}`, at: [0, 9.7, 9], dx: -190, dy: 60 }, { title: "Gate oxide", sub: `${amp(k.gate_off)} off, ${amp(k.gate_on)} on`, at: [5, 15, 9], dx: 70, dy: -90 }, { title: "Drain junction", sub: `${amp(k.body)} ${per}`, at: [16, 4, 9], dx: 60, dy: 40 });
  } else {
    // one fin, one unit is 2 nm: 6.5 nm wide, 32 nm tall, 20 nm gate
    g.add(box(46, 4, 30, mat(0x8fa3b8, { rough: .7, alpha: .5 }), 0, -4, 0, { title: "Silicon body" }), box(46, 5, 30, mat(C.oxide, { rough: .4, alpha: .45 }), 0, 0, 0, { title: "Isolation oxide" })); g.add(box(17, 21, 3.25, mat(LOW, { rough: .45 }), -13.5, 0, 0, { title: "Source side of the fin", rows: [["Voltage", "0 V"]] }), box(17, 21, 3.25, mat(HIGH, { rough: .45 }), 13.5, 0, 0, { title: "Drain side of the fin", rows: [["Voltage", "0.7 V"]] }), box(10, 21, 3.25, mat(C.silicon), 0, 0, 0, { title: "Channel", rows: [["Fin", "6.5 nm wide, 32 nm tall"]] }));
    g.add(box(10, 23, 13, mat(LOW, { rough: .4, alpha: .42 }), 0, 5, 0, { title: "Gate, wraps three sides", rows: [["Length", "20 nm"], ["Voltage", "0 V, off"]] }));
    arrow(g, [[8.5, 12, 2.6], [3, 12, 3], [-3, 12, 3], [-7, 12, 2.6]], R(k.channel), 0xd0452f, info("Channel leakage", k.channel)); arrow(g, [[10.5, 17.5, 2.4], [8.4, 19.5, 5.6], [5.4, 20.5, 7.2]], R(k.gate_off), 0xdfa245, info("Gate tunnelling, off", k.gate_off)); arrow(g, [[17, 9, 2.8], [17, 4, 3.6], [16.4, -.5, 3.6]], R(k.body), 0x8b79d9, info("Junction and band-to-band leakage", k.body));
    L.push({ title: "Channel", sub: `${amp(k.channel)} ${per}`, at: [0, 12, 3], dx: -200, dy: 70 }, { title: "Gate oxide", sub: `${amp(k.gate_off)} off, ${amp(k.gate_on)} on`, at: [7, 20, 7], dx: 70, dy: -80 }, { title: "Drain to body", sub: `${amp(k.body)} ${per}`, at: [17, 3, 3], dx: 60, dy: 40 });
  }
  return { group: g, labels: L, view: { target: [0, o.node === 45 ? 3 : 7, 0], dist: o.node === 45 ? 92 : 112, az: 24, el: 24, span: 40, floor: o.node === 45 ? 0 : -4.01 } };
}

/** A sleeping array behind its header: rail voltage and supply current follow the solved transient. */
function header(d, o) {
  const g = new THREE.Group(), w = d.wake.find((x) => x.temp === (o.temp > 56 ? 85 : 27)), L = [], n = 32, V = w.supply, rail = new THREE.MeshStandardMaterial({ metalness: .5, roughness: .4 }), gate = new THREE.MeshStandardMaterial({ roughness: .45 }), cellM = new THREE.MeshStandardMaterial({ roughness: .6 });
  // 64 x 64 int8 array, 3.37 mm on a side; one drawn tile is 2 x 2 elements. 1 unit is 0.1 mm.
  const S = 33.7, p = S / n, im = new THREE.InstancedMesh(new THREE.BoxGeometry(p * .84, .7, p * .84), cellM, n * n), M = new THREE.Matrix4(); for (let i = 0; i < n * n; i++) im.setMatrixAt(i, M.makeTranslation(((i % n) - (n - 1) / 2) * p, .5, (Math.floor(i / n) - (n - 1) / 2) * p)); im.receiveShadow = true; im.userData.info = { title: "Matrix array, 64 × 64", rows: [["Side", "3.37 mm"], ["Each tile", "4 multiply-add elements"], ["Leakage when on", `${(w.p_on_w * 1000).toFixed(1)} mW`], ["Leakage when gated", `${(w.p_off_w * 1e6).toFixed(1)} µW`], ["Rail capacitance", `${(d.gate.c_rail * 1e9).toFixed(1)} nF`]] }; g.add(im);
  const z = -S / 2 - 3; for (let i = 0; i <= 8; i++) g.add(box(.35, .35, S + 1.5, rail, -S / 2 + i * S / 8, 1.1, -.6, { title: "Virtual rail", rows: [["Feeds", "the array, through the header"]] }, false)); g.add(box(S + 1, .5, .9, rail, 0, 1, z + 1.4, { title: "Virtual rail" }, false));
  g.add(box(S + 1, .5, 1.6, mat(HIGH, { metal: .4 }), 0, 1, z - 4.6, { title: "Supply", rows: [["Voltage", `${V} V`]] }, false)); const hi = { title: "Power-gate header", rows: [["Type", "p-type, L = 50 nm"], ["Total width", `${d.gate.w_header.toFixed(0)} µm`], ["Drop when on", "55 mV, 5%"], ["Drawn", "enlarged"]] };
  for (let i = 0; i < 12; i++) { const x = (i - 5.5) * S / 12; g.add(box(1.5, .5, 1.6, mat(HIGH, { metal: .3 }), x, .8, z - 3, hi), box(1.9, .9, .7, gate, x, .8, z - 1.75, hi), box(1.5, .5, 1.4, rail, x, .8, z - .5, hi)); }
  g.add(box(S + 1, .3, .3, gate, 0, 1.75, z - 1.75, { title: "Sleep signal", rows: [["High", "header off"], ["Low", "header on"]] }, false));
  const t = w.t, pl = player(o, t.length, 16), scene: any = { group: g }, T = (y) => { const k = pl.k, i = Math.min(t.length - 2, Math.floor(k)); return y[i] + (y[i + 1] - y[i]) * (k - i); }, set = () => { const r = T(w.rail) / V; volt(rail.color, r); volt(cellM.color, r); volt(gate.color, T(w.gate) / V); }; set(); scene.now = () => T(t); scene.tick = (dt) => pl.step(dt, () => { set(); scene.paint?.(); }); scene.w = w;
  L.push({ title: "Header", sub: `${d.gate.w_header.toFixed(0)} µm of p-type width, 12 fingers drawn`, at: [-S / 3, 1.5, z - 1.7], dx: -40, dy: -70 }, { title: "Virtual rail", sub: `falls to ${(w.rail[59] * 1000).toFixed(0)} mV asleep`, at: [S / 2, 1.2, z + 2], dx: 30, dy: -60 }, { title: "Matrix array", sub: `${(w.p_on_w * 1000).toFixed(0)} mW of leakage when on`, at: [-S / 2 + 3, 1, S / 2 - 3], dx: -40, dy: 60 });
  return Object.assign(scene, { labels: L, view: { target: [0, 0, 7], dist: 92, az: 20, el: 48, span: 30 } });
}

/** Energy of one gate in one clock cycle at each supply: it switches with chance `busy`, and leaks for the whole cycle, `depth` gate delays long. */
export function energyAt(r, depth, busy) { const cyc = depth * r.fo4_ps * 1e-12; return { dyn: busy * r.energy_j / 2, leak: r.leak_w * cyc, cyc }; }
export const supplyRows = (d, node, T) => d.supply.filter((x) => x.node === node && x.temp === (T > 55 ? 85 : 25));
function supply(d, o) {
  const g = new THREE.Group(), rows = supplyRows(d, o.node, o.temp), nom = o.node === 45 ? 1.1 : .7, E = rows.map((r) => energyAt(r, o.depth, o.busy)), ref = E[rows.findIndex((r) => r.v === nom)], H = 15 / Math.max(...E.map((e) => e.dyn + e.leak)), L = [], P = 3.6, X = (i) => (i - (rows.length - 1) / 2) * P, tot = E.map((e) => e.dyn + e.leak), best = tot.indexOf(Math.min(...tot)), D = (e) => 2 + 8 * Math.log10(e.cyc / Math.min(...E.map((x) => x.cyc)));
  g.add(box(rows.length * P + 3, .3, 26, mat(0x9aa5b4, { rough: .85 }), 0, -.3, -5, undefined, false));
  rows.forEach((r, i) => { const e = E[i], info = { title: `${r.v} V`, rows: [["Switching", `${(e.dyn * 1e15).toFixed(3)} fJ`], ["Leakage over the cycle", `${(e.leak * 1e15).toPrecision(3)} fJ`], ["Cycle", e.cyc > 1e-8 ? `${(e.cyc * 1e9).toFixed(0)} ns` : `${(e.cyc * 1e9).toFixed(2)} ns`], ["Against nominal energy", `${(100 * (e.dyn + e.leak) / (ref.dyn + ref.leak)).toFixed(0)}%`]] }, on = i === best || r.v === nom; g.add(box(2.2, Math.max(.02, e.dyn * H), 2.6, mat(on ? 0x2f66c9 : C.array, { rough: .5 }), X(i), 0, 3, info), box(2.2, Math.max(.02, e.leak * H), 2.6, mat(0xd0452f, { rough: .5 }), X(i), e.dyn * H, 3, info), box(2.2, .5, D(e), mat(C.ctrl, { rough: .5 }), X(i), 0, -1 - D(e) / 2, info)); });
  const lab = (i, title, dx, dy) => L.push({ title, sub: `${rows[i].v} V, ${(100 * tot[i] / (ref.dyn + ref.leak)).toFixed(0)}% of the energy, ${(E[i].cyc / ref.cyc).toFixed(1)} × the time`, at: [X(i), tot[i] * H, 3], dx, dy }); lab(best, "Least energy", -60, -90); L.push({ title: "Nominal", sub: `${nom} V`, at: [X(rows.findIndex((r) => r.v === nom)), (ref.dyn + ref.leak) * H, 3], dx: -30, dy: -90 }, { title: "Cycle time", sub: "bars run back, log scale", at: [X(0), .5, -1 - D(E[0])], dx: -40, dy: -60 });
  return { group: g, labels: L, view: { target: [0, 3, 0], dist: 92, az: 20, el: 30, span: 34 } };
}

/** Where the power wires go: above the transistors with the signals, or on the back of the wafer. Layer order is right; thickness is not to scale. */
function backside(d, o) {
  const g = new THREE.Group(), L = [], cu = mat(C.copper, { metal: .85, rough: .35 }), pw = mat(0xc23b2e, { metal: .6, rough: .4 }), pg = mat(0x31415c, { metal: .6, rough: .4 }), si = mat(C.silicon, { rough: .6 });
  const one = (x0, kind) => {
    let y = 0; const W = 15, D = 14, back = kind !== "front", info = (t, r = []) => ({ title: t, rows: r }), layer = (y, n, w, h, along, f) => { for (let i = 0; i < n; i++) { const u = (i - (n - 1) / 2) * (along ? D : W) / n; g.add(box(along ? W : w, h, along ? w : D, f(i), x0 + (along ? 0 : u), y, along ? u : 0, info(f(i) === cu ? "Signal wire" : f(i) === pw ? "Supply wire" : "Ground wire"), false)); } };
    if (back) { layer(0, 3, 3.2, 1.6, true, (i) => (i % 2 ? pg : pw)); layer(2.2, 5, 1.7, 1.1, false, (i) => (i % 2 ? pg : pw)); y = 3.7; const via = []; for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) via.push([(i - 2) * W / 5, (j - 1.5) * D / 4, i]); const h = kind === "via" ? 2.5 : 1.15; for (const [u, v, i] of via) g.add(box(kind === "via" ? .34 : .6, h, kind === "via" ? .34 : .9, i % 2 ? pg : pw, x0 + u + (kind === "via" ? 1.05 : 0), y - .4, v, info(kind === "via" ? "Via through the thinned silicon" : "Contact to the source or drain from below"), false)); g.add(box(W, .7, D, mat(C.silicon, { alpha: .45 }), x0, y, 0, info("Thinned silicon"))); y += .7; }
    else { g.add(box(W, 3.4, D, si, x0, .3, 0, info("Silicon wafer"))); y = 3.7; }
    for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) { const u = (i - 2) * W / 5, v = (j - 1.5) * D / 4; for (let k = 0; k < 3; k++) g.add(box(1.5, .16, .8, mat(0x4f82dc), x0 + u, y + .15 + k * .32, v, info("Transistor, stacked sheets"), false)); g.add(box(.4, 1.25, 1.2, mat(C.ctrl), x0 + u, y + .05, v, info("Gate"), false)); } y += 1.6;
    if (back) { g.add(box(.001, .001, .001, cu)); layer(y, 15, .42, .4, false, () => cu); y += .8; layer(y, 13, .5, .4, true, () => cu); y += .8; layer(y, 11, .62, .5, false, () => cu); y += .95; layer(y, 8, .9, .6, true, () => cu); }
    else { layer(y, 15, .42, .4, false, (i) => (i % 7 === 0 ? pw : i % 7 === 3 ? pg : cu)); y += .8; layer(y, 13, .5, .4, true, (i) => (i % 6 === 0 ? pw : i % 6 === 3 ? pg : cu)); y += .8; layer(y, 11, .62, .5, false, (i) => (i % 5 === 0 ? pw : i % 5 === 2 ? pg : cu)); y += .95; layer(y, 8, .9, .6, true, (i) => (i % 4 === 0 ? pw : i % 4 === 2 ? pg : cu)); y += 1.1; layer(y, 5, 1.7, 1.1, false, (i) => (i % 2 ? pg : pw)); y += 1.6; layer(y, 3, 3.2, 1.6, true, (i) => (i % 2 ? pg : pw)); }
  };
  one(-19, "front"); one(0, "via"); one(19, "contact");
  L.push({ title: "Power from the front", sub: "shares every layer with the signals", at: [-19, 13.4, -4], dx: -60, dy: -60 }, { title: "Power via, Intel 18A", sub: "vias beside the cells reach the first metal", at: [0, 10, -4], dx: -70, dy: -120 }, { title: "Backside contact, TSMC A16", sub: "touches the source or drain, announced", at: [19, 10, -4], dx: -90, dy: -90 }, { title: "Power wires", sub: "red supply, dark ground", at: [-5, .5, 7], dx: -190, dy: 60 });
  return { group: g, labels: L, view: { target: [0, 3, 0], dist: 104, az: 22, el: 24, span: 36 } };
}
export const build = (d, o) => ({ leak: device, header, supply, back: backside }[o.view])(d, o);
void at;
