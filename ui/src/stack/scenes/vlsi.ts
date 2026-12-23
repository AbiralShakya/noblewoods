// @ts-nocheck
import { THREE, C, mat, box } from "../stage";

/** Shared by the lowswing, clock and gating steps: circuits drawn as a plate of devices whose nodes are coloured by a solved voltage. */
export const LOW = 0x35568c, MID = 0xb9c0cb, HIGH = 0xdd7a2c;
const lo = new THREE.Color(LOW), md = new THREE.Color(MID), hi = new THREE.Color(HIGH);
/** Colour of a node at a share x of the supply. */
export function volt(out, x) { const t = Math.max(0, Math.min(1, x)); return t < .5 ? out.copy(lo).lerp(md, t * 2) : out.copy(md).lerp(hi, t * 2 - 1); }

/** Base64 int16 millivolts to one Float32Array of volts per node. */
export function unpack(b64, rows) {
  const s = atob(b64), n = s.length / 2 / rows, out = []; let k = 0;
  for (let r = 0; r < rows; r++) { const a = new Float32Array(n); for (let i = 0; i < n; i++, k += 2) { let v = s.charCodeAt(k) | (s.charCodeAt(k + 1) << 8); if (v > 32767) v -= 65536; a[i] = v / 1000; } out.push(a); }
  return out;
}
export const bytes = (b64, T) => { const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return new T(a.buffer); };
/** Value of a waveform at time x on the grid t. */
export function at(t, y, x) { let a = 0, b = t.length - 1; if (x <= t[0]) return y[0]; if (x >= t[b]) return y[b]; while (b - a > 1) { const m = (a + b) >> 1; if (t[m] <= x) a = m; else b = m; } return y[a] + (y[b] - y[a]) * (x - t[a]) / (t[b] - t[a]); }

const pool = new Map();
/** A plate of devices. Every part belongs to a named node; paint() colours all parts of a node at once. */
export class Plate {
  constructor(id) { this.id = id; this.g = new THREE.Group(); this.nets = new Map(); this.fixed = new Set(["vdd", "0"]); }
  mat(net) {
    if (this.nets.has(net)) return this.nets.get(net);
    const k = `${this.id}:${net}`; if (!pool.has(k)) pool.set(k, new THREE.MeshStandardMaterial({ metalness: .25, roughness: .45 }));
    const m = pool.get(k); volt(m.color, net === "vdd" ? 1 : 0); this.nets.set(net, m); return m;
  }
  /** A transistor seen from above: two diffusion pads with the gate across them. Current runs along z. w in drawn units; L is the drawn gate length. */
  fet(x, z, w, kind, top, gate, bottom, info, L = .5, side = -1) {
    const pad = 1.05, g = this.g, W = Math.max(.16, w), y = .25;
    g.add(box(W + .9, .22, 2 * pad + L + .7, mat(kind === "p" ? 0x8d8aa8 : 0x7f95a0, { rough: .8 }), x, 0, z, info, false));
    g.add(box(W, .3, pad, this.mat(top), x, y, z - (pad + L) / 2, info), box(W, .3, pad, this.mat(bottom), x, y, z + (pad + L) / 2, info));
    g.add(box(W + .5, .55, L, this.mat(gate), x + side * .12, y, z, info));
    return { x, z, top: [x, z - pad - L / 2], bottom: [x, z + pad + L / 2], gate: [x + side * (W / 2 + .3), z], w: W };
  }
  /** A Manhattan wire through [x, z] points at height y. */
  wire(net, pts, y = .55, w = .2, info) {
    const m = this.mat(net); for (let i = 1; i < pts.length; i++) { const [a, b] = [pts[i - 1], pts[i]], dx = Math.abs(a[0] - b[0]), dz = Math.abs(a[1] - b[1]); if (dx + dz < 1e-6) continue; this.g.add(box(dx + w, w * .8, dz + w, m, (a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2, info ?? { title: `Node ${net}` }, false)); }
  }
  post(net, x, z, y0, y1, w = .24) { if (y1 > y0) this.g.add(box(w, y1 - y0, w, this.mat(net), x, y0, z, undefined, false)); }
  /** A stack between the rails: p-type from the top, n-type to the bottom, output in the middle. gates: [net, drawn width]. */
  stack(x, p, n, out, zp, zn, info, scale = 1) {
    const pitch = 3.1, r = { p: [], n: [] };
    p.forEach(([g, w, i], k) => { const z = zp - (p.length - 1 - k) * pitch, a = k === 0 ? "vdd" : `${out}_p${k}`, b = k === p.length - 1 ? out : `${out}_p${k + 1}`; r.p.push({ net: g, ...this.fet(x, z, w * scale, "p", a, g, b, i ?? info, .5, k % 2 ? 1 : -1) }); });
    n.forEach(([g, w, i], k) => { const z = zn + k * pitch, a = k === 0 ? out : `${out}_n${k}`, b = k === n.length - 1 ? "0" : `${out}_n${k + 1}`; r.n.push({ net: g, ...this.fet(x, z, w * scale, "n", a, g, b, i ?? info, .5, k % 2 ? 1 : -1) }); });
    if (p.length && n.length) this.wire(out, [[x, zp + 1.3], [x, zn - 1.3]], .55, .24);
    return r;
  }
  /** Colour every node: get(net) is a share of the supply, or undefined for a node that was not kept. */
  paint(get) { for (const [net, m] of this.nets) { if (net === "vdd" || net === "0") continue; const x = get(net); if (x !== undefined && x === x) volt(m.color, x); else m.color.setHex(0x8b93a0); } }
}

/** Lines with a moving time cursor. series: [name, t, y, css colour]. */
export function traces(c, w, h, css, series, x0, x1, y1, now, unit, marks: any[] = []) {
  c.clearRect(0, 0, w, h); const L = 30, R = w - 8, T = 18, B = h - 18, X = (x) => L + (x - x0) / (x1 - x0) * (R - L), Y = (v) => B - v / y1 * (B - T);
  c.strokeStyle = css("--rule"); c.fillStyle = css("--ink-3"); c.lineWidth = 1; c.textAlign = "right"; for (const v of [0, y1 / 2, y1]) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.fillText(v.toFixed(v ? 2 : 0), L - 4, Y(v) + 3.5); }
  c.textAlign = "center"; const st = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].find((s) => (x1 - x0) / s < 7) ?? 2e4; for (let x = Math.ceil(x0 / st) * st; x <= x1; x += st) c.fillText(st >= 1000 ? (x / 1000).toFixed(0) : String(x), X(x), h - 5); c.textAlign = "right"; c.fillText(st >= 1000 && unit === "ps" ? "ns" : unit, R, B - 5);
  for (const [x, label] of marks) { c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(x), T); c.lineTo(X(x), B); c.stroke(); c.setLineDash([]); c.textAlign = "left"; if (label) c.fillText(label, X(x) + 3, B - 4); }
  c.save(); c.beginPath(); c.rect(L, 0, R - L + 1, B + 2); c.clip(); c.lineWidth = 1.6; for (const [, t, y, col] of series) { c.strokeStyle = css(col); c.beginPath(); for (let i = 0; i < t.length; i++) { const px = X(t[i]), py = Y(y[i]); i ? c.lineTo(px, py) : c.moveTo(px, py); } c.stroke(); }
  if (now != null) { c.strokeStyle = css("--ink"); c.lineWidth = 1; c.beginPath(); c.moveTo(X(now), T - 4); c.lineTo(X(now), B); c.stroke(); } c.restore();
  c.textAlign = "left"; let lx = L; for (const [name, , , col] of series) { c.fillStyle = css(col); c.fillRect(lx, 5, 8, 8); c.fillStyle = css("--ink-2"); c.fillText(name, lx + 11, 12.5); lx += c.measureText(name).width + 24; }
}
/** One x-y chart with axes, for solved curves. curves: [name, x[], y[], colour, dashed?]. */
export function chart(c, w, h, css, curves, { x0, x1, y0, y1, xl, yl, log = false, xt, yt, marks = [], dots = [] }: any) {
  c.clearRect(0, 0, w, h); const L = 40, R = w - 10, T = 20, B = h - 30, f = (v) => (log ? Math.log10(Math.max(v, 1e-30)) : v), X = (x) => L + (x - x0) / (x1 - x0) * (R - L), Y = (v) => B - (f(v) - f(y0)) / (f(y1) - f(y0)) * (B - T);
  c.lineWidth = 1; c.fillStyle = css("--ink-3"); c.strokeStyle = css("--rule"); for (const [v, s] of yt) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.textAlign = "right"; c.fillText(s, L - 4, Y(v) + 3.5); } c.textAlign = "center"; for (const [v, s] of xt) c.fillText(s, X(v), B + 13); c.textAlign = "right"; c.fillText(xl, R, h - 3); c.textAlign = "left"; 
  for (const [x, s] of marks) { c.setLineDash([3, 3]); c.strokeStyle = css("--ink-3"); c.beginPath(); c.moveTo(X(x), T); c.lineTo(X(x), B); c.stroke(); c.setLineDash([]); if (s) { const m = c.measureText(s).width; c.fillText(s, Math.min(R - m, X(x) + 3), B - 4); } }
  c.save(); c.beginPath(); c.rect(L, T - 6, R - L + 2, B - T + 8); c.clip(); c.lineWidth = 1.7; for (const [, xs, ys, col, dash] of curves) { c.strokeStyle = css(col); c.setLineDash(dash ? [5, 4] : []); c.beginPath(); let on = false; xs.forEach((x, i) => { const v = ys[i]; if (v == null) { on = false; return; } on ? c.lineTo(X(x), Y(v)) : c.moveTo(X(x), Y(v)); on = true; }); c.stroke(); } c.setLineDash([]); for (const [x, y, col] of dots) { c.fillStyle = css(col); c.beginPath(); c.arc(X(x), Y(y), 4, 0, 7); c.fill(); } c.restore();
  let lx = L; c.textAlign = "left"; c.fillStyle = css("--ink-3"); c.fillText(yl, 2, 11); lx = Math.max(L, c.measureText(yl).width + 14); for (const [name, , , col] of curves) { if (!name) continue; c.fillStyle = css(col); c.fillRect(lx, 4, 8, 8); c.fillStyle = css("--ink-2"); c.fillText(name, lx + 11, 11.5); lx += c.measureText(name).width + 24; }
}
/** Shared play state: a position along a time grid that moves on its own, or is set by the slider. */
export function player(o, n, seconds) { let k = o.at * (n - 1), last = 0; return { get k() { return k; }, step(dt, paint) { if (o.play) { k += dt * (n - 1) / seconds; if (k > n - 1) k = 0; } last += dt; if (last > .05 || !o.play) { last = 0; paint?.(); } } }; }
/** Inverse of the two-sided normal tail: how many sigma leave a share p outside. */
export function sigmas(p) { let a = 0, b = 12; for (let i = 0; i < 60; i++) { const z = (a + b) / 2; tail(z) > p ? (a = z) : (b = z); } return (a + b) / 2; }
export function tail(z) { if (z < 0) return 1; const x = z / Math.SQRT2, t = 1 / (1 + .5 * x); return t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (.37409196 + t * (.09678418 + t * (-.18628806 + t * (.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-.82215223 + t * .17087277))))))))); }
void C;
