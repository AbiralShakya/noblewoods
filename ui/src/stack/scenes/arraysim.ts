/**
 * A systolic array, register by register. No drawing here, so tests run it under node.
 *
 * Weight-stationary: rows hold K, columns hold N, one row of A enters per cycle, sums move down.
 * Output-stationary: rows hold M, columns hold N, A moves right and B moves down, sums stay.
 * Every PE forwards what it holds to the next PE once per cycle, so PE (i, j) works i hops and j hops after PE (0, 0).
 */
export type Flow = "weight_stationary" | "output_stationary";
export type Buffer = "pipelined" | "double" | "single";
/** wave: the weight bus is delayed row by row and column by column, like the data. flat: a whole row of cells is written at once. */
export type Loader = "wave" | "flat";
export interface ArrayCfg {
  rows: number; cols: number; flow: Flow; buffer: Buffer; loader: Loader;
  /** Rows of weights written per cycle. */
  load: number;
  /** Cycles a sum spends in one PE: 1 for int8, 3 for bf16 (two pipeline registers). */
  hop: number;
  /** Weight bytes per cycle the bus brings to this array; Infinity ignores it. */
  busBytes: number;
  /** SRAM bytes per cycle for this array's partial sums; Infinity ignores it. */
  sumBytes: number;
  bytesPerWeight: number;
}
/** One array's share of a matrix product: m rows of A, k inner, n columns. */
export interface Job { m: number; k: number; n: number; /** the same product again with other data, one after the other */ copies?: number }
export interface Block { k0: number; rows: number; n0: number; cols: number; m0: number; m: number; k: number; /** more blocks add into the same sums */ folds: number; fold: number }

const ceil = Math.ceil;
/** Hops from PE (0, 0) to the last PE: the time a block needs to pass through. */
export const fill = (c: ArrayCfg) => (c.rows - 1) * (c.flow === "output_stationary" ? 1 : c.hop) + c.cols - 1;

/** The product cut into blocks the array can hold, in the order they run. Generated on demand: large products have many. */
export function blockCount(c: ArrayCfg, j: Job) { return (j.copies ?? 1) * ceil((c.flow === "output_stationary" ? j.m : j.k) / c.rows) * ceil(j.n / c.cols); }
export function block(c: ArrayCfg, j: Job, b: number): Block {
  b %= blockCount(c, { ...j, copies: 1 });
  if (c.flow === "output_stationary") { const pm = ceil(j.m / c.rows), mi = b % pm, ni = Math.floor(b / pm); return { k0: 0, rows: Math.min(c.rows, j.m - mi * c.rows), n0: ni * c.cols, cols: Math.min(c.cols, j.n - ni * c.cols), m0: mi * c.rows, m: Math.min(c.rows, j.m - mi * c.rows), k: j.k, folds: 1, fold: 0 }; }
  const pk = ceil(j.k / c.rows), ki = b % pk, ni = Math.floor(b / pk);
  return { k0: ki * c.rows, rows: Math.min(c.rows, j.k - ki * c.rows), n0: ni * c.cols, cols: Math.min(c.cols, j.n - ni * c.cols), m0: 0, m: j.m, k: Math.min(c.rows, j.k - ki * c.rows), folds: pk, fold: ki };
}

export interface Interval { cycles: number; parts: Array<[label: string, cycles: number]>; why: string }
/** Cycles from the start of one block to the start of the next, and which limit sets it. */
export function interval(c: ArrayCfg, j: Job): Interval {
  const F = fill(c);
  if (c.flow === "output_stationary") {
    const parts: Interval["parts"] = [["Multiplying", j.k], ["Shifting sums out", c.rows * c.hop]], T = Math.max(j.k, c.rows * c.hop);
    return { cycles: T, parts, why: T === j.k ? "multiplying" : "shifting finished sums out" };
  }
  const load = ceil(c.rows / c.load), bus = ceil((c.rows * c.cols * c.bytesPerWeight) / c.busBytes), feed = Math.max(load, bus);
  if (c.buffer === "single") return { cycles: feed + j.m + F, parts: [["Loading weights", feed], ["Multiplying", j.m], ["Draining", F]], why: F > j.m && F > feed ? "draining between blocks" : j.m >= feed ? "multiplying" : "loading weights" };
  if (c.buffer === "double") { const T = Math.max(j.m + F, feed); return { cycles: T, parts: [["Multiplying", j.m], ["Draining", F], ["Loading weights (hidden)", feed]], why: T === feed ? "loading weights" : F > j.m ? "draining between blocks" : "multiplying" }; }
  // flat: a whole group of rows is written at once, so the slowest cell of the group must have moved on, and the first must not have started
  const swap = c.loader === "flat" ? (c.load - 1) * c.hop + c.cols : 1, T = Math.max(j.m, feed, swap);
  return { cycles: T, parts: [["Multiplying", j.m], ["Loading weights", load], ...(Number.isFinite(c.busBytes) ? [["Weights over the bus", (c.rows * c.cols * c.bytesPerWeight) / c.busBytes] as [string, number]] : []), ...(c.loader === "flat" ? [["Waiting to overwrite weights", swap] as [string, number]] : [])], why: T === j.m ? "multiplying" : T === swap && swap > feed ? "weights still in use" : T === bus && bus > load ? "weights over the bus" : "loading weights" };
}

export interface Plan { interval: Interval; blocks: number; /** array cycles, first weight to last multiply */ cycles: number; /** the same with waits for the SRAM that holds the sums */ wall: number; sumsLimit: number; busy: number; macs: number; first: number; fill: number }
/** Closed form. `cycles` equals the simulation below. `wall` is the engine's rule, the larger of the two times, which assumes the sums wait in a buffer: with none, a short product waits longer. */
export function plan(c: ArrayCfg, j: Job): Plan {
  const iv = interval(c, j), B = blockCount(c, j), F = fill(c), os = c.flow === "output_stationary";
  const first = os ? 0 : c.buffer === "single" ? iv.parts[0][1] : ceil(c.rows / c.load), stream = os ? j.k : j.m;
  const last = c.buffer === "single" && !os ? first + (B - 1) * iv.cycles : first + (B - 1) * iv.cycles;
  const cycles = last + stream + F, macs = j.m * j.k * j.n * (j.copies ?? 1), folds = os ? 1 : ceil(j.k / c.rows);
  const sums = folds > 1 ? (8 * j.m * j.n * (j.copies ?? 1) * folds) / c.sumBytes : 0;
  return { interval: iv, blocks: B, cycles, wall: Math.max(cycles, sums), sumsLimit: sums, busy: macs / (c.rows * c.cols * Math.max(cycles, sums)), macs, first, fill: F };
}

export const WAIT = 0, BUSY = 1, LOADED = 2;
/**
 * The array one clock edge at a time. Each operand carries the block and row it belongs to, and a PE that multiplies
 * operands which do not belong together counts an error. With matrices it also carries values, and `out` is A x B.
 */
export class ArraySim {
  readonly c: ArrayCfg; readonly j: Job; readonly T: number; readonly blocks: number; readonly start0: number; readonly end: number;
  cycle = 0; wall = 0; errors = 0; macs = 0; credit = 0; stalled = false; busyNow = 0;
  /** What each PE did in this cycle, and for which block. */
  readonly state: Uint8Array; readonly tag: Int32Array;
  /** 1 where the spare weight register was written in this cycle. */
  readonly wrote: Uint8Array;
  out: Float64Array | null = null;
  private aB: Int32Array; private aM: Int32Array; private bB: Int32Array; private bM: Int32Array; private pB: Int32Array; private pM: Int32Array;
  private act: Int32Array; private shadow: Int32Array; private held: Int32Array; private heldM: Int32Array; private heldV?: Float64Array;
  private aV?: Float64Array; private bV?: Float64Array; private pV?: Float64Array; private wV?: Float64Array; private sV?: Float64Array; private bank?: Float64Array;
  private A?: ArrayLike<number>; private W?: ArrayLike<number>;
  private readonly os: boolean; private readonly loadCycles: number;
  constructor(c: ArrayCfg, j: Job, data?: { A: ArrayLike<number>; B: ArrayLike<number> }, T = interval(c, j).cycles) {
    this.c = c; this.j = j; this.T = T; this.blocks = blockCount(c, j); this.os = c.flow === "output_stationary";
    const N = c.rows * c.cols, h = this.os ? 1 : c.hop, i32 = (n = N) => new Int32Array(n).fill(-1);
    this.loadCycles = ceil(c.rows / c.load); this.start0 = plan(c, j).first; this.end = this.start0 + (this.blocks - 1) * T + (this.os ? j.k : j.m) + fill(c);
    this.state = new Uint8Array(N); this.wrote = new Uint8Array(N); this.tag = i32();
    this.aB = i32(); this.aM = i32(); this.bB = i32(); this.bM = i32(); this.pB = i32(N * h); this.pM = i32(N * h); this.act = i32(); this.shadow = i32(); this.held = i32(); this.heldM = i32();
    if (data) { const f = (n = N) => new Float64Array(n); this.A = data.A; this.W = data.B; this.aV = f(); this.bV = f(); this.pV = f(N * h); this.wV = f(); this.sV = f(); this.bank = f(); this.heldV = f(); this.out = f(j.m * j.n); }
    this.fillCache();
  }
  private cache = new Map<number, Block>();
  private blk(b: number) { let x = this.cache.get(b); if (!x) { x = block(this.c, this.j, b); if (this.cache.size > 4096) this.cache.clear(); this.cache.set(b, x); } return x; }
  private fillCache() { for (let b = 0; b < Math.min(this.blocks, 64); b++) this.blk(b); }
  startOf(b: number) { return this.start0 + b * this.T; }
  /** The block and row whose operand enters row or column `skew` hops from the corner at cycle t; block -1 when none does. */
  entering(t: number, skew: number, length: number): [number, number] { const x = t - this.start0 - skew; if (x < 0) return [-1, -1]; const b = Math.floor(x / this.T), r = x - b * this.T; return b < this.blocks && r < length ? [b, r] : [-1, -1]; }
  /** Bytes the accumulator reads and writes for the sums leaving in this cycle. */
  sumsLeaving(t: number) { if (this.os || !Number.isFinite(this.c.sumBytes)) return 0; const { rows: R, cols: C, hop } = this.c; let n = 0; const top = t - this.start0 - (R - 1) * hop; for (let j = 0; j < C; j++) { const x = top - j; if (x < 0) break; const b = Math.floor(x / this.T); if (b < this.blocks && x - b * this.T < this.j.m) { const k = this.blk(b); if (k.folds > 1 && j < k.cols) n += 8; } } return n; }
  get done() { return this.cycle >= this.end; }
  /** One clock. Returns false when the array had to wait for the SRAM. */
  tick(): boolean {
    this.wall++; const need = this.sumsLeaving(this.cycle), rate = this.c.sumBytes;
    if (need) { this.credit = Math.min(this.credit + rate, need + rate); if (this.credit < need) { this.stalled = true; return false; } this.credit -= need; }
    else this.credit = Math.min(this.credit + (Number.isFinite(rate) ? rate : 0), 16 * this.c.cols);
    this.stalled = false; if (this.os) this.edgeOS(); else this.edgeWS(); this.cycle++; return true;
  }
  private edgeWS() {
    const { rows: R, cols: C, hop } = this.c, t = this.cycle, N = R * C, { aB, aM, pB, pM, act, shadow, state, tag } = this, val = !!this.A, j = this.j; this.busyNow = 0;
    // the last stage of every PE leaves it now: to the PE below, or out of the bottom row
    const L = (hop - 1) * N, held = this.held, heldM = this.heldM, heldV = this.heldV; held.set(pB.subarray(L, L + N)); heldM.set(pM.subarray(L, L + N)); if (val) heldV!.set(this.pV!.subarray(L, L + N));
    if (val) for (let c = 0; c < C; c++) { const q = (R - 1) * C + c, b = held[q]; if (b >= 0) { const k = this.blk(b); if (c < k.cols) this.out![heldM[q] * j.n + k.n0 + c] += heldV![q]; } }
    for (let h = hop - 1; h > 0; h--) { pB.copyWithin(h * N, (h - 1) * N, h * N); pM.copyWithin(h * N, (h - 1) * N, h * N); this.pV?.copyWithin(h * N, (h - 1) * N, h * N); }
    for (let r = R - 1; r >= 0; r--) { const o = r * C; aB.copyWithin(o + 1, o, o + C - 1); aM.copyWithin(o + 1, o, o + C - 1); this.aV?.copyWithin(o + 1, o, o + C - 1); const [b, m] = this.entering(t, r * hop, j.m); aB[o] = b; aM[o] = m; if (val) this.aV![o] = b >= 0 && r < this.blk(b).rows ? this.A![m * j.k + this.blk(b).k0 + r] : 0; }
    for (let r = R - 1; r >= 0; r--) for (let c = 0; c < C; c++) {
      const q = r * C + c, b = aB[q];
      let sb: number, sm: number, sv = 0;
      if (r === 0) { [sb, sm] = this.entering(t, c, j.m); } else { sb = held[q - C]; sm = heldM[q - C]; if (val) sv = heldV![q - C]; }
      if (b < 0) { state[q] = WAIT; if (sb >= 0) this.errors++; pB[q] = -1; pM[q] = -1; if (val) this.pV![q] = 0; continue; }
      if (act[q] !== b) { act[q] = shadow[q]; if (val) this.wV![q] = this.sV![q]; }
      const k = this.blk(b); if (act[q] !== b || sb !== b || sm !== aM[q]) this.errors++;
      const real = r < k.rows && c < k.cols; state[q] = real ? BUSY : WAIT; tag[q] = b; if (real) { this.busyNow++; this.macs++; }
      pB[q] = b; pM[q] = aM[q]; if (val) this.pV![q] = sv + (real ? this.aV![q] * this.wV![q] : 0);
    }
    this.loads(t);
  }
  /** Weight writes at the end of cycle t. */
  private loads(t: number) {
    const { rows: R, cols: C, load: n, hop, loader } = this.c, G = this.loadCycles, single = this.c.buffer === "single"; this.wrote.fill(0);
    const put = (r: number, c: number, b: number) => { const q = r * C + c; this.shadow[q] = b; this.wrote[q] = 1; if (this.state[q] !== BUSY) { this.state[q] = LOADED; this.tag[q] = b; } if (this.sV) { const k = this.blk(b); this.sV[q] = r < k.rows && c < k.cols ? this.W![(k.k0 + r) * this.j.n + k.n0 + c] : 0; } };
    if (loader === "wave" && !single) {
      for (let r = 0; r < R; r++) { const g = Math.floor(r / n); for (let c = 0; c < C; c++) { const x = t - (this.start0 - G + g + r * hop + c); if (x < 0) break; if (x % this.T === 0 && x / this.T < this.blocks) put(r, c, x / this.T); } }
    } else for (let g = 0; g < G; g++) { // written just before the first cell of the group needs it; with one register, after the last block has drained
      const x = t - (single ? this.start0 - G + g : this.start0 + g * n * hop - 1); if (x < 0 || x % this.T || x / this.T >= this.blocks) continue;
      for (let r = g * n; r < Math.min(R, (g + 1) * n); r++) for (let c = 0; c < C; c++) put(r, c, x / this.T);
    }
  }
  private edgeOS() {
    const { rows: R, cols: C } = this.c, t = this.cycle, { aB, aM, bB, bM, state, tag } = this, val = !!this.A, j = this.j; this.busyNow = 0;
    for (let r = 0; r < R; r++) { const o = r * C; aB.copyWithin(o + 1, o, o + C - 1); aM.copyWithin(o + 1, o, o + C - 1); this.aV?.copyWithin(o + 1, o, o + C - 1); const [b, k] = this.entering(t, r, j.k); aB[o] = b; aM[o] = k; if (val) this.aV![o] = b >= 0 && r < this.blk(b).rows ? this.A![(this.blk(b).m0 + r) * j.k + k] : 0; }
    bB.copyWithin(C, 0, (R - 1) * C); bM.copyWithin(C, 0, (R - 1) * C); this.bV?.copyWithin(C, 0, (R - 1) * C);
    for (let c = 0; c < C; c++) { const [b, k] = this.entering(t, c, j.k); bB[c] = b; bM[c] = k; if (val) this.bV![c] = b >= 0 && c < this.blk(b).cols ? this.W![k * j.n + this.blk(b).n0 + c] : 0; }
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const q = r * C + c, b = aB[q]; if (b < 0) { state[q] = this.act[q] >= 0 && t - this.startOf(this.act[q]) - r - c - j.k < R ? LOADED : WAIT; if (bB[q] >= 0) this.errors++; continue; }
      if (bB[q] !== b || bM[q] !== aM[q]) this.errors++;
      const k = this.blk(b), real = r < k.rows && c < k.cols; if (this.act[q] !== b) { this.act[q] = b; if (val) this.bank![q] = 0; }
      state[q] = real ? BUSY : WAIT; tag[q] = b; if (real) { this.busyNow++; this.macs++; if (val) { this.bank![q] += this.aV![q] * this.bV![q]; if (aM[q] === j.k - 1) this.out![(k.m0 + r) * j.n + k.n0 + c] = this.bank![q]; } }
    }
  }
  /** Run to the end (tests). */
  run() { while (!this.done) this.tick(); if (!this.os && this.A) for (let x = 0; x < this.c.rows * this.c.hop + this.c.cols; x++) this.edgeWS(), this.cycle++; return this; }
}

/** Registers a delayed weight bus needs, in bits: column j waits j cycles, and row i of a group waits for its hops. */
export function skewBits(c: ArrayCfg) { const w = 8 * c.bytesPerWeight; let rows = 0; for (let i = 0; i < c.rows; i++) rows += i * c.hop - Math.floor(i / c.load); return ((c.cols * (c.cols - 1)) / 2) * c.load * w + Math.max(0, rows) * c.cols * w; }
