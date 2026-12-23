// @ts-nocheck
import { rng } from "./links";
const at = (a, i) => (i <= 0 ? 0 : i >= a.length - 1 ? a[a.length - 1] : a[i | 0] + (a[(i | 0) + 1] - a[i | 0]) * (i - (i | 0)));
/** The two neighbours' data for one victim stream. */
export function patterns(mode, n, seed = 11) { const r = rng(seed), v = Array.from({ length: n }, () => (r() < .5 ? 0 : 1)); const o = (k) => { const q = rng(seed * 31 + k); return v.map((b) => (mode === "quiet" ? 0 : mode === "same" ? b : mode === "opposite" ? 1 - b : q() < .5 ? 0 : 1)); }; return { v, a: o(1), b: o(2) }; }
/** Far-end voltage of the victim at time t (in bits) by adding the solved step responses of every edge. */
export function voltage(lane, p, ui, k) { let s = 0; const span = Math.min(k | 0, Math.ceil(2495 / ui)); for (let j = (k | 0) - span; j <= (k | 0); j++) { if (j < 1) { if (j === 0) s += p.v[0] * at(lane.own, k * ui / 5) + (p.a[0] + p.b[0]) / 2 * at(lane.both, k * ui / 5); continue; } const x = ((k - j) * ui) / 5, d = p.v[j] - p.v[j - 1], e = (p.a[j] - p.a[j - 1] + p.b[j] - p.b[j - 1]) / 2; if (d) s += d * at(lane.own, x); if (e) s += e * at(lane.both, x); } const first = (k | 0) - span; if (first > 0) s += p.v[first - 1]; return s; }
