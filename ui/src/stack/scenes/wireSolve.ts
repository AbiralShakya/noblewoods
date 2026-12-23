/** One bus wire, solved: a distributed RC ladder in each segment, and inverters whose current is read from a table that ngspice
 *  computed on the process's transistor cards. Implicit (BDF2) in time. No drawing here, so tests run it under node.
 *  Units: ohm, fF, ps, V, uA. */
export interface Inverter { vdd: number; c_gate_ff: number; c_drain_ff: number; n: number[][]; p: number[][] }
/** r in ohm/mm, c in fF/mm. n segments, each driven by an inverter k times the unit size. swing: a low-swing wire driven between 0 and that voltage by NMOS alone. */
export interface Wire { r: number; c: number; mm: number; n: number; k: number; swing?: number; sections?: number; edgePs?: number }
export interface Solved {
  /** ps between stored frames, frames, nodes per frame (all segments, driver end first). */
  dt: number; frames: number; nodes: number; per: number; v: Float32Array;
  /** Frames where the input rises and falls start. */
  half: number; high: number; input: Float32Array;
  /** Half-swing delays, ps. */
  rise: number; fall: number; delay: number;
  /** Supply energy of one rise and one fall over 4: a random bit. A low-swing rail is taken from the main supply by a linear regulator. */
  fjPerBit: number;
}
const R_FLOOR = 1e-6;
/** Bilinear read of a current table [gate][drain], both 0 to vdd. */
function read(t: number[][], vdd: number, g: number, d: number): number {
  const n = t.length - 1, x = Math.min(n - 1e-9, Math.max(0, (g / vdd) * n)), y = Math.min(n - 1e-9, Math.max(0, (d / vdd) * n)), i = x | 0, j = y | 0, a = x - i, b = y - j;
  const back = d < 0 ? (d / vdd) * n * t[i][1] : 0;                                                   // a drain pushed past its source conducts back
  return (1 - a) * ((1 - b) * t[i][j] + b * t[i][j + 1]) + a * ((1 - b) * t[i + 1][j] + b * t[i + 1][j + 1]) + back;
}
/** Current into the wire (uA) and from the supply, for a driver of size k. */
function drive(q: Inverter, w: Wire, vin: number, vout: number): [number, number] {
  if (w.swing) { const up = w.k * read(q.n, q.vdd, q.vdd - vin - vout, w.swing - vout); return [up - w.k * read(q.n, q.vdd, vin, vout), up]; }
  const up = w.k * read(q.p, q.vdd, q.vdd - vin, q.vdd - vout); return [up - w.k * read(q.n, q.vdd, vin, vout), up];
}
/** The Elmore estimate, only to choose how long to simulate. */
export function estimate(q: Inverter, w: Wire): number {
  const l = w.mm / w.n, r0 = q.vdd / (q.n[q.n.length - 1][q.n.length >> 1] * 1e-6) / 1.4, next = w.n > 1 ? w.k * q.c_gate_ff : q.c_gate_ff;
  return w.n * (0.69 * (r0 / w.k) * (q.c_drain_ff * w.k + w.c * l + next) + 0.38 * w.r * l * w.c * l + 0.69 * w.r * l * next) * 1e-3;
}
export function solve(q: Inverter, w: Wire, frames = 240): Solved {
  const S = w.sections ?? Math.max(6, Math.min(24, Math.ceil(64 / w.n))), N = w.n, per = S + 1, top = w.swing ?? q.vdd, edge = w.edgePs ?? 20, est = estimate(q, w);
  // Long enough for the slowest node to reach its level; enough steps for every repeater's own edge.
  const hold = N === 1 ? 7 * est + 4 * edge : (1.8 + 6 / N) * est + 4 * edge, steps = Math.max(1400, 70 * N), h = hold / steps, l = w.mm / N, g = 1e3 / Math.max(R_FLOOR, (w.r * l) / S);
  const G = g, cs = (w.c * l) / S;                                                                       // conductance in mS, so mS x V x 1e3 = uA; C dV/dt: fF V / ps = mA
  const C = new Float64Array(per).fill(cs); C[0] = cs / 2 + q.c_drain_ff * w.k; const Cend = cs / 2;
  const v = new Float64Array(N * per), v1 = new Float64Array(N * per), v2 = new Float64Array(N * per), out = new Float32Array(2 * frames * N * per), input = new Float32Array(2 * frames);
  const inv = (x: number) => !(x % 2), rest = (seg: number, high: boolean) => (inv(seg) ? !high : high);   // segment 0 carries the input inverted
  for (let s = 0; s < N; s++) for (let j = 0; j < per; j++) v[s * per + j] = rest(s, false) ? top : 0;
  v1.set(v); v2.set(v); const d = new Float64Array(per), b = new Float64Array(per); let charge = 0; const cross: number[] = [];
  const gate = (s: number) => (s < N - 1 ? w.k : 1) * q.c_gate_ff;
  for (let phase = 0; phase < 2; phase++) for (let i = 1; i <= steps; i++) {
    const time = i * h, ramp = Math.min(1, time / edge), vin0 = q.vdd * (phase ? 1 - ramp : ramp), first = i === 1, a0 = (first ? 1 : 1.5) / h, before = v[N * per - 1];
    v2.set(v1); v1.set(v);
    let vin = vin0;
    for (let s = 0; s < N; s++) {
      const o = s * per, hist = (j: number) => (first ? v1[o + j] : 2 * v1[o + j] - 0.5 * v2[o + j]) / h;
      // eliminate from the far end towards the driver
      const ce = Cend + gate(s); d[S] = ce * a0 + G; b[S] = ce * hist(S);
      for (let j = S - 1; j >= 1; j--) { const m = G / d[j + 1]; d[j] = C[j] * a0 + 2 * G - m * G; b[j] = C[j] * hist(j) + m * b[j + 1]; }
      const m = G / d[1], d0 = C[0] * a0 + G - m * G, b0 = C[0] * hist(0) + m * b[1];
      let x = v1[o]; for (let it = 0; it < 8; it++) { const f = drive(q, w, vin, x)[0] * 1e-3, df = (drive(q, w, vin, x + 1e-4)[0] * 1e-3 - f) / 1e-4, dx = (b0 + f - d0 * x) / (d0 - df); x += dx; if (Math.abs(dx) < 1e-7) break; }
      v[o] = x; charge += drive(q, w, vin, x)[1] * 1e-3 * h;
      for (let j = 1; j < per; j++) v[o + j] = (b[j] + G * v[o + j - 1]) / d[j];
      // the next inverter's gate; a low-swing wire has none (its receiver is a clocked comparator)
      vin = v[o + S];
    }
    const now = v[N * per - 1], mid = top / 2; if (cross.length === phase && (before - mid) * (now - mid) <= 0 && before !== now) cross.push(time - h + (h * (mid - before)) / (now - before));
    const f0 = Math.floor(((i - 1) * frames) / steps), f1 = Math.floor((i * frames) / steps); if (f1 > f0) { const f = phase * frames + f1 - 1; out.set(v as unknown as ArrayLike<number>, f * N * per); input[f] = vin0; }
  }
  const at = (c?: number) => (c === undefined ? Infinity : c - edge / 2), rise = at(cross[0]), fall = at(cross[1]);
  return { dt: hold / frames, frames: 2 * frames, nodes: N * per, per, v: out, half: frames, high: top, input, rise, fall, delay: (rise + fall) / 2, fjPerBit: (charge * q.vdd) / 4 };
}
/** The distributed wire alone: 50% delay of an ideal step into an open line, in ps. */
export const lineDelay = (r: number, c: number, mm: number): number => 0.38 * r * c * mm * mm * 1e-3;
