// @ts-nocheck
/** Base64 int16 millivolts to one Float32Array of volts per node. */
export function unpack(b64, rows) {
  const s = atob(b64), n = s.length / 2 / rows, out = []; let k = 0;
  for (let r = 0; r < rows; r++) { const a = new Float32Array(n); for (let i = 0; i < n; i++, k += 2) { let v = s.charCodeAt(k) | (s.charCodeAt(k + 1) << 8); if (v > 32767) v -= 65536; a[i] = v / 1000; } out.push(a); }
  return out;
}
export const bytes = (b64, T) => { const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return new T(a.buffer); };
/** Inverse of the two-sided normal tail: how many sigma leave a share p outside. */
export function sigmas(p) { let a = 0, b = 12; for (let i = 0; i < 60; i++) { const z = (a + b) / 2; tail(z) > p ? (a = z) : (b = z); } return (a + b) / 2; }
export function tail(z) { if (z < 0) return 1; const x = z / Math.SQRT2, t = 1 / (1 + .5 * x); return t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (.37409196 + t * (.09678418 + t * (-.18628806 + t * (.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-.82215223 + t * .17087277))))))))); }
