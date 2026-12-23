// @ts-nocheck
import { gauss, rng } from "./links";
const LV = [-1, -1 / 3, 1 / 3, 1];
export const symbols = (n, seed = 7) => { const r = rng(seed); return Array.from({ length: n }, () => LV[Math.floor(r() * 4)]); };
/** What each equaliser stage passes on: the pulse to draw and the decision-feedback taps that apply to it. */
export function stage(d, c, eq) { const k = eq === "all" ? "ffe" : eq, h = c.waves_mv[k]; return { h, main: h[-d.first_symbol * d.samples_per_symbol], dfe: eq === "all" ? c.dfe : [] }; }
/** Eye traces: every drawn symbol of a random PAM4 stream through the pulse, minus what decision feedback removes, plus the stated noise and jitter. */
export function traces(d, c, eq, noisy, count = 240) {
  const { h, main, dfe } = stage(d, c, eq), S = d.samples_per_symbol, a = symbols(count + 100), r = rng(97), s = c.sigma_mv, late = eq === "all" ? 1 : eq === "ffe" ? 1 : 0;
  const sg = noisy && late ? Math.hypot(s.receiver, s.transmitter, s.crosstalk, s.quantiser) / main : 0, out = [];
  const read = (i) => (i <= 0 || i >= h.length - 1 ? 0 : h[i | 0] + (h[(i | 0) + 1] - h[i | 0]) * (i - (i | 0)));
  for (let n = 50; n < 50 + count; n++) { const jit = noisy && late ? gauss(r) * .01 + (r() < .5 ? -.02 : .02) : 0, e = [gauss(r), gauss(r), gauss(r)], row = []; for (let i = 0; i <= 32; i++) { const t = i / 16 - 1; let v = 0; for (let k = d.first_symbol; k <= d.last_symbol; k++) v += a[n - k] * read((t + jit + k - d.first_symbol) * S); for (const [k, w] of dfe) { const m = Math.round(t); v -= w * main * a[n + m - k]; } const f = i / 16, j = f | 0; row.push(v / main + sg * (e[j] * (1 - (f - j)) + (e[Math.min(2, j + 1)] ?? 0) * (f - j)) / Math.hypot(1 - (f - j), f - j)); } out.push(row); }
  return out;
}
