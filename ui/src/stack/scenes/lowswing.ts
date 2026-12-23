// @ts-nocheck
import { THREE, C, mat, box } from "../stage";
import { Plate, at, player, unpack } from "./vlsi";

const NODES = ["din", "up", "dn_gate", "near", "mid", "far", "vref", "clk", "clkb", "tail", "dp", "dn", "op", "on", "q"];
export const pick = (d, node, L, vs, m) => { const [hops, hop] = d.hops[node][String(L)]; return { hops, hop, link: d.links.find((x) => x.node === node && Math.abs(x.hop - hop) < 1e-3 && x.vs === vs && x.m === m), offset: d.offsets.find((x) => x.node === node && x.vs === vs && x.m === m), full: d.full.find((x) => x.node === node && x.length === L) }; };
const cache = new WeakMap();
export function waves(d, r) { if (!cache.has(r)) cache.set(r, unpack(r.wave, r.nodes ? r.nodes.length : NODES.length)); const w = cache.get(r); return Object.fromEntries((r.nodes ?? NODES).map((n, i) => [n, w[i]])); }

/** Drawn width per um of gate width. Fins count as 70.5 nm each. */
const SCALE = { 45: .62, 7: .36 }, FIN = .0705;
export function build(d, o) {
  const p = new Plate("ls"), g = p.g, node = Number(o.node), v = d.supply[node], { hops, link, full } = pick(d, node, o.length, o.swing, o.size), W = (w, m = 1) => (node === 45 ? w * m : Math.max(1, Math.round(w * m)) * FIN) * SCALE[node], um = (w, m = 1) => (node === 45 ? `${(w * m).toFixed(2)} µm / 50 nm` : `${Math.max(1, Math.round(w * m))} fins / 20 nm`), SA = d.latch[node], t = d.t[node], bond = o.length === 0, L = [];
  const dev = (title, w, m, extra = []) => ({ title, rows: [["Width / length", um(w, m)], ...extra] });
  for (const z of [-26.5, -10.2]) g.add(box(66, .3, .5, p.mat(z < -20 ? "vdd" : "0"), 0, 0, z, { title: z < -20 ? "Supply rail" : "Ground rail" }, false));

  // ---- back row: full swing, a chain of inverters
  const n = full.repeaters, fz = -18.4, inv = (x, m, a, y, ttl) => { const wn = node === 45 ? .415 : 3, wp = node === 45 ? .63 : 3, s = p.stack(x, [[a, W(wp, m), dev(`${ttl}, p-type`, wp, m)]], [[a, W(wn, m), dev(`${ttl}, n-type`, wn, m)]], y, fz - 3, fz + 3); p.wire(a, [[s.p[0].gate[0], fz - 3], [s.p[0].gate[0] - .5, fz - 3], [s.p[0].gate[0] - .5, fz + 3], [s.n[0].gate[0], fz + 3]]); return s.p[0].gate[0] - .5; };
  const x0 = -29, x1 = 28, step = (x1 - x0) / n, info = { title: bond ? "Bond pad, full swing" : "Repeated wire", rows: [["Repeaters", String(n)], ["Wire", bond ? "9 µm hybrid bond" : `${o.length} mm of ${d.wire[node].layer}`]] };
  for (let i = 0; i < n; i++) {
    const x = x0 + i * step, a = i ? `f:r${i - 1}_6` : "f:in", y = `f:r${i}_0`, end = bond ? y : `f:r${i}_6`, gx = inv(x, bond ? 2 : 6, a, y, i ? "Repeater" : "Driver"); if (!i) p.wire(a, [[gx - 3, fz], [gx, fz]], .55, .3);
    const a0 = x + .3, a1 = x + step - (i === n - 1 ? 3 : 2.2), k = 6; for (let j = 0; j < k; j++) { const nm = bond ? y : `f:r${i}:${j}`; p.wire(nm, [[a0 + (a1 - a0) * j / k, fz], [a0 + (a1 - a0) * (j + 1) / k, fz]], .5, .62, info); }
    if (i === n - 1) { const g2 = inv(x1 + 1.5, 1, end, "f:out", "Receiver"); p.wire(end, [[a1, fz], [g2, fz]], .55, .3); }
  }

  // ---- front row: low swing. Two pre-drivers, two n-type devices, the wire between its shields, the latch.
  const z0 = 9, tx = d.tx[node], up = bond ? (node === 45 ? .415 : 3) : tx.up;
  const M1 = p.fet(-26, z0 - 4, W(up), "n", "vs", "up", "near", dev("Pull-up, n-type", up, 1, [["Its supply", `${o.swing * 1000} mV`]])), M2 = p.fet(-26, z0 + 4, W(up), "n", "near", "dn_gate", "0", dev("Pull-down, n-type", up)); p.wire("near", [M1.bottom, M2.top], .55, .3);
  const small = (x, z, a, y, ttl) => { const wn = node === 45 ? .415 : 3, wp = node === 45 ? .63 : 3, k = bond ? 1 : tx.gate, q = p.fet(x, z - 1.7, W(wp, k), "p", "vdd", a, y, dev(`${ttl}, p-type`, wp, k)), r = p.fet(x, z + 1.7, W(wn, k), "n", y, a, "0", dev(`${ttl}, n-type`, wn, k)); p.wire(y, [q.bottom, r.top], .55, .24); p.wire(a, [q.gate, [q.gate[0] - .4, z - 1.7], [q.gate[0] - .4, z + 1.7], r.gate]); return q.gate[0] - .4; };
  const u1 = small(-31, z0 - 5.4, "din_b", "up", "Gate driver"), u2 = small(-31, z0 + 5.4, "din", "dn_gate", "Gate driver"); p.wire("up", [[-31, z0 - 5.4], [-28.6, z0 - 5.4], [-28.6, z0 - 4], M1.gate]); p.wire("dn_gate", [[-31, z0 + 5.4], [-28.6, z0 + 5.4], [-28.6, z0 + 4], M2.gate]); p.wire("din", [[u2 - 3, z0 + 5.4], [u2, z0 + 5.4]], .55, .3); p.wire("din_b", [[u1 - 1.4, z0 - 5.4], [u1, z0 - 5.4]], .55, .3);
  const wa = -25.6, wb = -6, K = 14, wi = { title: bond ? "Bond pad, low swing" : "Low-swing wire", rows: [["Swing", `${o.swing * 1000} mV`], ["One stage", bond ? "9 µm bond" : `${link.hop.toFixed(2)} mm`], ["Stages in a row", String(hops)]] };
  for (let i = 0; i < K; i++) p.wire(bond ? "near" : `w:${i}`, [[wa + (wb - wa) * i / K, z0], [wa + (wb - wa) * (i + 1) / K, z0]], .5, .62, wi);
  if (!bond) for (const dz of [-1.7, 1.7]) g.add(box(wb - wa - 3, .5, .62, mat(0x6d7683, { metal: .7, rough: .35 }), (wa + wb) / 2 + 1.5, .5, z0 + dz, { title: "Shield", rows: [["Held at", "ground, both ends"], ["Why", "it takes the coupling from the next lane"]] }, false));

  // the comparator: tail, input pair, two cross-coupled pairs, four resets
  const cx = 9.5, sx = 5.4, m = o.size, zt = -5.2, f = (x, z, w, k, a, b, c, nm, mm = m, side = -1) => p.fet(x, z, W(w, mm), k, a, b, c, dev(nm, w, mm), .5, side);
  const tail = f(cx, zt, SA.tail, "p", "vdd", "clkb", "tail", "Tail switch, p-type"), zi = zt + 5, ip = f(cx - sx, zi, SA.inp, "p", "tail", "far", "dp", "Input, signal side"), iq = f(cx + sx, zi, SA.inp, "p", "tail", "vref", "dn", "Input, reference side", m, 1), zc = zi + 5, cp = f(cx - sx, zc, SA.ccp, "p", "dp", "on", "op", "Cross-coupled, p-type", m, 1), cq = f(cx + sx, zc, SA.ccp, "p", "dn", "op", "on", "Cross-coupled, p-type"), zn = zc + 6.4, np = f(cx - sx, zn, SA.ccn, "n", "op", "on", "0", "Cross-coupled, n-type", m, 1), nq = f(cx + sx, zn, SA.ccn, "n", "on", "op", "0", "Cross-coupled, n-type");
  p.wire("tail", [tail.bottom, [cx, zi - 2.2], [cx - sx, zi - 2.2], ip.top]); p.wire("tail", [[cx, zi - 2.2], [cx + sx, zi - 2.2], iq.top]); p.wire("dp", [ip.bottom, cp.top], .55, .3); p.wire("dn", [iq.bottom, cq.top], .55, .3); p.wire("op", [cp.bottom, np.top], .55, .3); p.wire("on", [cq.bottom, nq.top], .55, .3);
  const zx = (zc + zn) / 2; p.wire("on", [[cx + sx, zx + .7], [cp.gate[0], zx + .7]], 1.0, .24); p.wire("on", [cp.gate, [cp.gate[0], zn], np.gate], 1.0, .24); p.wire("op", [[cx - sx, zx - .7], [cq.gate[0], zx - .7]], 1.5, .24); p.wire("op", [cq.gate, [cq.gate[0], zn], nq.gate], 1.5, .24);
  const rs = (x, z, a, sd) => { const r = p.fet(x, z, W(SA.pre), "n", a, "clkb", "0", dev("Reset, n-type", SA.pre), .5, sd), q = sd < 0 ? cx - sx : cx + sx; p.wire(a, [r.top, [q, r.top[1]]], .55, .2); return r; }, ox = sx + Math.max(4.2, W(SA.inp, m) / 2 + 2.4); const R = [rs(cx - ox, zi + 4.1, "dp", -1), rs(cx + ox, zi + 4.1, "dn", 1), rs(cx - ox, zn - 1.2, "op", -1), rs(cx + ox, zn - 1.2, "on", 1)];
  p.wire("far", [[wb, z0], [wb, zi], ip.gate], .55, .36); p.wire("vref", [iq.gate, [cx + ox + 3, zi]], .55, .24);
  // the strobe: an inverter drives the tail and the resets
  const cbx = cx - 12.8, cbz = zt - .2, cb = small(cbx, cbz, "clk", "clkb", "Strobe buffer"); p.wire("clk", [[cb - 2.4, cbz], [cb, cbz]], .55, .3); p.wire("clkb", [[cbx, cbz], tail.gate], .55, .3);
  p.wire("clkb", [[cbx + 1.8, cbz], [cbx + 1.8, zn + 3.6], [cx + ox + 1.4, zn + 3.6]], .25, .16); for (const r of R) { const e = r.x < cx ? cbx + 1.8 : cx + ox + 1.4; p.wire("clkb", [r.gate, [e, r.z]], .25, .16); } p.wire("clkb", [[cx + ox + 1.4, zn + 3.6], [cx + ox + 1.4, zi + 4.1]], .25, .16);
  // set-reset latch, two NOR gates
  const lx = cx + ox + 7.5, nor = (z, a, b, y, ttl) => { const wn = node === 45 ? .415 : 1, wp = node === 45 ? 1.26 : 2, i = (k, w) => dev(`${ttl}, ${k}-type`, w); const a1 = p.fet(lx, z - 5.2, W(wp), "p", "vdd", a, `${y}_x`, i("p", wp)), a2 = p.fet(lx, z - 2.1, W(wp), "p", `${y}_x`, b, y, i("p", wp), .5, 1), b1 = p.fet(lx - 1.7, z + 1.6, W(wn), "n", y, a, "0", i("n", wn)), b2 = p.fet(lx + 1.7, z + 1.6, W(wn), "n", y, b, "0", i("n", wn), .5, 1); p.wire(y, [a2.bottom, [lx, z - .2]], .55, .22); p.wire(y, [[lx - 1.7, z - .2], [lx + 1.7, z - .2]], .55, .22); p.wire(y, [[lx + 1.7, z - .2], [lx + 4.6, z - .2]], .55, .22); p.wire(a, [a1.gate, [lx - 3.1, z - 5.2], [lx - 3.1, z + 1.6], b1.gate]); p.wire(b, [a2.gate, [lx + 3, z - 2.1], [lx + 3, z + 1.6], b2.gate], 1.0, .2); return [lx - 3.1, z - 1]; };
  const q1 = nor(zi + 1.4, "on", "q", "qn", "Hold latch"), q2 = nor(zi + 12.6, "op", "qn", "q", "Hold latch"); p.wire("on", [[cx + sx, zx + 2], [q1[0] - .8, zx + 2], [q1[0] - .8, q1[1]], q1], 1.3, .24); p.wire("op", [[cx - sx, zx + 2.9], [q2[0] - .4, zx + 2.9], [q2[0] - .4, q2[1]], q2], 1.8, .24); p.wire("q", [[lx + 4.6, zi + 12.4], [lx + 7, zi + 12.4]], .55, .36);

  // ---- voltages
  const wl = waves(d, link), wf = waves(d, full), T = (s, k) => { const i = Math.min(t.length - 2, Math.floor(k)); return s[i] + (s[i + 1] - s[i]) * (k - i); }, pl = player(o, t.length, 22), scene: any = { group: g };
  const scale = o.colour === "swing" ? o.swing : v, low = new Set(["near", "far", "vref", "vs"]);
  const value = (k) => (net) => {
    if (net.startsWith("f:")) { const q = net.slice(2); if (q === "in") return 1 - T(wf.din, k) / v; if (q === "out") return T(wf.out, k) / v; if (q.includes(":")) { const [r, j] = q.split(":"), a = T(wf[`${r}_0`], k), b = T(wf[`${r}_6`], k), u = (Number(j) + .5) / 6; return (a + (b - a) * (1 - (1 - u) ** 2)) / v; } return T(wf[q], k) / v; }
    if (net.startsWith("w:")) { const u = (Number(net.slice(2)) + .5) / K, a = T(wl.near, k), b = T(wl.mid, k), c = T(wl.far, k); return (u < .5 ? a + (b - a) * u * 2 : b + (c - b) * (u - .5) * 2) / scale; }
    if (net === "din_b") return 1 - T(wl.din, k) / v; if (net === "vs") return o.swing / scale; if (net === "qn") return 1 - T(wl.q, k) / v; if (!wl[net]) return undefined;
    return T(wl[net], k) / (low.has(net) ? scale : v);
  };
  const set = () => p.paint(value(pl.k)); set(); scene.now = () => { const i = Math.min(t.length - 2, Math.floor(pl.k)); return t[i] + (t[i + 1] - t[i]) * (pl.k - i); }; scene.tick = (dt) => pl.step(dt, () => { set(); scene.paint?.(); });
  L.push({ title: "Full swing", sub: bond ? "inverter, bond, inverter" : `${n} repeater${n > 1 ? "s" : ""}, 0 to ${v} V`, at: [x0 + 7, 1, fz], dx: -20, dy: -104 }, { title: "Low-swing driver", sub: `two n-type devices, 0 to ${o.swing} V`, at: [-26, 1, z0 + 5], dx: -30, dy: 60 }, { title: bond ? "Hybrid bond" : "Shielded wire", sub: bond ? `${d.bond_ff.toFixed(1)} fF with ESD cells` : `${link.hop.toFixed(2)} mm, ${hops} stage${hops > 1 ? "s" : ""} in a row`, at: [-12, 1, z0], dx: -10, dy: 84 }, { title: "Clocked comparator", sub: "StrongARM latch", at: [cx, 1, zt - .5], dx: 50, dy: -46 }, { title: "Hold latch", sub: "keeps the bit until the next strobe", at: [lx, 1, zi - 4], dx: 10, dy: -40 });
  const V = { all: { target: [0, 0, 3.5], dist: 118, az: 0, el: 62, span: 60 }, driver: { target: [-25, 0, z0 + 4], dist: 46, az: 0, el: 62, span: 60 }, latch: { target: [cx + 3, 0, zi + 11], dist: 66, az: 0, el: 64, span: 60 } };
  return Object.assign(scene, { labels: L, focus: V, view: V[o.focus] ?? V.all, waves: { wl, wf, t, v } });
}
void THREE; void C; void at;
