/** Collectives as step-by-step schedules. No drawing here: tests/test_stack_scale.py runs this file on its own.
 *
 *  One array is cut into n blocks, one per chip. A move carries one block over one link in one step. All-gather is
 *  written out; reduce-scatter is the same schedule run backwards with every arrow turned round and the values added on
 *  arrival; all-reduce is one after the other. */

export type Topo = "ring" | "mesh2d" | "torus2d" | "torus3d" | "full" | "switch";
export type Coll = "all_gather" | "reduce_scatter" | "all_reduce" | "all_to_all" | "broadcast";
export type Algo = "both" | "one" | "direct" | "ring" | "tree" | "switch";
/** half: 0 the whole block, 1 or 2 one half of it. The in-switch steps use chip number n for the switch. */
export interface Move { s: number; d: number; b: number; half: 0 | 1 | 2 }
export interface Step { part: "reduce" | "gather" | "exchange" | "send"; moves: Move[] }
export interface Schedule { topo: Topo; coll: Coll; algo: Algo; n: number; dims: number[]; steps: Step[] }

const NDIM: Record<Topo, number> = { ring: 1, mesh2d: 2, torus2d: 2, torus3d: 3, full: 1, switch: 1 };
export const wraps = (t: Topo) => t === "ring" || t === "torus2d" || t === "torus3d";
export const grid = (t: Topo) => t !== "full" && t !== "switch";

/** The most square shape with every side at least 2 (the rule of vlsr/backends/astrasim.py default_dims). */
export function dimsOf(topo: Topo, n: number): number[] | null {
  const nd = NDIM[topo]; if (nd === 1) return [n];
  let best: number[] | null = null;
  const rec = (rem: number, k: number, lo: number, acc: number[]) => {
    if (k === 1) { if (rem >= lo) { const c = [...acc, rem]; if (!best || Math.max(...c) < Math.max(...best) || (Math.max(...c) === Math.max(...best) && Math.min(...c) > Math.min(...best))) best = c; } return; }
    for (let f = lo; f * f <= rem; f++) if (rem % f === 0) rec(rem / f, k - 1, f, [...acc, f]);
  };
  rec(n, nd, 2, []); return best;
}
export const coords = (i: number, dims: number[]) => { const c: number[] = []; for (let a = dims.length - 1; a >= 0; a--) { c[a] = i % dims[a]; i = Math.floor(i / dims[a]); } return c; };
export const index = (c: number[], dims: number[]) => c.reduce((s, x, a) => s * dims[a] + x, 0);

export function algorithms(topo: Topo, coll: Coll): Algo[] {
  if (coll === "all_to_all") return ["direct"];
  if (topo === "full") return ["direct"];
  if (topo === "switch") return coll === "all_reduce" ? ["ring", "tree", "switch"] : ["ring", "switch"];
  if (coll === "broadcast" || topo === "mesh2d") return ["both"];
  return ["both", "one"];
}

/** All-gather along each axis in turn; what an axis moved, the next one carries on. */
function gatherAxes(n: number, dims: number[], wrap: boolean, both: boolean): Step[] {
  const steps: Step[] = [], C = Array.from({ length: n }, (_, i) => coords(i, dims)), done: number[] = [];
  for (let a = dims.length - 1; a >= 0; a--) {
    const k = dims[a];
    // the blocks of the chip at position x of this axis: its own and those it gathered on earlier axes
    const held = (i: number, x: number) => { let list = [C[i].map((v, q) => (q === a ? x : v))]; for (const q of done) list = list.flatMap((c) => Array.from({ length: dims[q] }, (_, v) => c.map((w, z) => (z === q ? v : w)))); return list.map((c) => index(c, dims)); };
    const at = (i: number, x: number) => index(C[i].map((v, q) => (q === a ? x : v)), dims);
    const count = wrap && both ? Math.floor(k / 2) : k - 1;
    for (let t = 0; t < count; t++) {
      const moves: Move[] = [], split = wrap && both && k % 2 === 0 && t === k / 2 - 1;
      for (let i = 0; i < n; i++) {
        const x = C[i][a];
        if (wrap) {
          for (const b of held(i, (x - t + k) % k)) moves.push({ s: i, d: at(i, (x + 1) % k), b, half: split ? 1 : 0 });
          if (both) for (const b of held(i, (x + t) % k)) moves.push({ s: i, d: at(i, (x - 1 + k) % k), b, half: split ? 2 : 0 });
        } else {
          if (x - t >= 0 && x + 1 < k) for (const b of held(i, x - t)) moves.push({ s: i, d: at(i, x + 1), b, half: 0 });
          if (x + t < k && x - 1 >= 0) for (const b of held(i, x + t)) moves.push({ s: i, d: at(i, x - 1), b, half: 0 });
        }
      }
      steps.push({ part: "gather", moves });
    }
    done.push(a);
  }
  return steps;
}
const everyPair = (n: number, block: (s: number, d: number) => number, part: Step["part"]): Step => { const moves: Move[] = []; for (let s = 0; s < n; s++) for (let d = 0; d < n; d++) if (s !== d) moves.push({ s, d, b: block(s, d), half: 0 }); return { part, moves }; };
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const backwards = (steps: Step[]): Step[] => [...steps].reverse().map((q) => ({ part: "reduce", moves: q.moves.map((m) => ({ ...m, s: m.d, d: m.s })) }));

function gather(topo: Topo, n: number, dims: number[], algo: Algo): Step[] {
  if (topo === "full") return [everyPair(n, (s) => s, "gather")];
  if (algo === "switch") return [{ part: "gather", moves: range(n).map((i) => ({ s: i, d: n, b: i, half: 0 as const })) }, { part: "gather", moves: range(n).flatMap((d) => range(n).filter((b) => b !== d).map((b) => ({ s: n, d, b, half: 0 as const }))) }];
  return gatherAxes(n, dims, topo !== "mesh2d", algo === "both");
}

/** The parent of each rank in NCCL's binary tree (src/graph/trees.cc, ncclGetBtree); -1 at the root. */
export function btree(n: number): number[] {
  return range(n).map((r) => { if (r === 0) return -1; let bit = 1; while (!(bit & r)) bit <<= 1; const up = (r ^ bit) | (bit << 1); return up >= n ? r ^ bit : up; });
}
/** NCCL's double binary tree for an even n: even blocks use one tree, odd blocks its mirror image. */
function trees(n: number): Step[] {
  const p = btree(n), depth = (r: number): number => (p[r] < 0 ? 0 : 1 + depth(p[r])), deep = Math.max(...range(n).map(depth)), up: Step[] = [];
  for (let t = deep; t > 0; t--) { const moves: Move[] = []; for (let r = 0; r < n; r++) if (depth(r) === t) for (let b = 0; b < n; b++) { const m = (x: number) => (b % 2 ? n - 1 - x : x); moves.push({ s: m(r), d: m(p[r]), b, half: 0 }); } up.push({ part: "reduce", moves }); }
  return [...up, ...[...up].reverse().map((q) => ({ part: "gather" as const, moves: q.moves.map((m) => ({ ...m, s: m.d, d: m.s })) }))];
}

/** The next chip on a shortest way from i to d: one axis at a time; half way round a ring, even sources go up and odd ones down. */
function next(i: number, src: number, d: number, dims: number[], wrap: boolean): number {
  const c = coords(i, dims), e = coords(d, dims), a = c.findIndex((x, q) => x !== e[q]), k = dims[a], up = (e[a] - c[a] + k) % k;
  const start = coords(src, dims)[a], full = (e[a] - start + k) % k;
  const forward = !wrap ? e[a] > c[a] : full * 2 === k ? start % 2 === 0 : up * 2 < k;
  c[a] = (c[a] + (forward ? 1 : -1) + k) % k; return index(c, dims);
}
/** Every chip sends a different block to every other. Block number: source n + destination. On a grid each link carries one
 *  block a step and the block with farthest to go leaves first. */
function exchange(topo: Topo, n: number, dims: number[]): Step[] {
  if (topo === "full") return [everyPair(n, (s, d) => s * n + d, "exchange")];
  if (topo === "switch") return range(n - 1).map((t) => ({ part: "exchange", moves: range(n).map((s) => { const d = (s + t + 1) % n; return { s, d, b: s * n + d, half: 0 as const }; }) }));
  const wrap = topo !== "mesh2d", far = (i: number, d: number) => { const c = coords(i, dims), e = coords(d, dims); return c.reduce((s, x, a) => { const g = Math.abs(x - e[a]); return s + (wrap ? Math.min(g, dims[a] - g) : g); }, 0); };
  let live = range(n * n).filter((b) => Math.floor(b / n) !== b % n).map((b) => ({ b, at: Math.floor(b / n), src: Math.floor(b / n), d: b % n })); const steps: Step[] = [];
  while (live.length) {
    const used = new Set<number>(), moves: Move[] = [];
    for (const q of [...live].sort((x, y) => far(y.at, y.d) - far(x.at, x.d) || x.b - y.b)) { const to = next(q.at, q.src, q.d, dims, wrap), key = (q.at * n + to) * 2; let link = key; if (used.has(link) && wrap && dims.some((k, a) => k === 2 && coords(q.at, dims)[a] !== coords(to, dims)[a])) link = key + 1; if (used.has(link)) continue; used.add(link); moves.push({ s: q.at, d: to, b: q.b, half: 0 }); q.at = to; }
    steps.push({ part: "exchange", moves }); live = live.filter((q) => q.at !== q.d);
  }
  return steps;
}
/** Chip 0's array goes down a tree of shortest ways, block after block, so every link of the tree is busy at once. */
function broadcast(topo: Topo, n: number, dims: number[], algo: Algo): Step[] {
  if (topo === "full") return [{ part: "send", moves: range(n).slice(1).map((d) => ({ s: 0, d, b: d, half: 0 as const })) }, { part: "gather", moves: [...everyPair(n, (s) => s, "gather").moves.filter((m) => m.d !== 0)] }];
  if (algo === "switch") return [{ part: "send", moves: range(n).map((b) => ({ s: 0, d: n, b, half: 0 as const })) }, { part: "send", moves: range(n).slice(1).flatMap((d) => range(n).map((b) => ({ s: n, d, b, half: 0 as const }))) }];
  const parent = topo === "switch" ? range(n).map((i) => i - 1) : range(n).map((d) => { let i = 0, last = -1; while (i !== d) { last = i; i = next(i, 0, d, dims, topo !== "mesh2d"); } return last; });
  const depth = (r: number): number => (parent[r] < 0 ? 0 : 1 + depth(parent[r])), deep = Math.max(...range(n).map(depth));
  return range(n + deep - 1).map((t) => ({ part: "send", moves: range(n).filter((r) => parent[r] >= 0 && t - depth(r) + 1 >= 0 && t - depth(r) + 1 < n).map((r) => ({ s: parent[r], d: r, b: t - depth(r) + 1, half: 0 as const })) }));
}

export function schedule(topo: Topo, n: number, coll: Coll, algo: Algo): Schedule | null {
  const dims = dimsOf(topo, n); if (!dims) return null;
  let steps: Step[];
  if (coll === "all_to_all") steps = exchange(topo, n, dims);
  else if (coll === "broadcast") steps = broadcast(topo, n, dims, algo);
  else if (coll === "all_reduce" && algo === "tree") steps = trees(n);
  else if (coll === "all_reduce" && algo === "switch") steps = [{ part: "reduce", moves: range(n).flatMap((s) => range(n).map((b) => ({ s, d: n, b, half: 0 as const }))) }, { part: "gather", moves: range(n).flatMap((d) => range(n).map((b) => ({ s: n, d, b, half: 0 as const }))) }];
  else { const g = gather(topo, n, dims, algo); steps = coll === "all_gather" ? g : coll === "reduce_scatter" ? backwards(g) : [...backwards(g), ...g]; }
  return { topo, coll, algo, n, dims, steps };
}

/** Blocks on the busiest link in one step (a chip's port, on a switch). */
export function busiest(q: Schedule, step: Step): number {
  const load = new Map<string, number>(), add = (k: string, x: number) => load.set(k, (load.get(k) ?? 0) + x), port = q.topo === "switch", seen = new Set<string>();
  for (const m of step.moves) {
    const x = m.half ? 0.5 : 1;
    if (port) { if (m.s < q.n) add(`o${m.s}`, x); if (m.d < q.n) add(`i${m.d}`, x); continue; }
    // a side of 2 has two links between the same two chips, one each way round
    const two = wraps(q.topo) && (() => { const a = coords(m.s, q.dims), b = coords(m.d, q.dims); return a.some((v, i) => v !== b[i] && q.dims[i] === 2); })();
    let way = 0; if (two && (m.half === 2 || (q.coll === "all_to_all" && seen.has(`${m.s},${m.d}`)))) way = 1; seen.add(`${m.s},${m.d}`); add(`${m.s},${m.d},${way}`, x);
  }
  return Math.max(0, ...load.values());
}

/** What each chip holds after every step: filled[step][chip n + block] is how many chips' values are in that block (0: none).
 *  Row n is the switch, for the in-switch schedules.
 *  For an all-to-all, slot j of chip c holds the block for j until it leaves (1) and then the block from j (2). */
export function states(q: Schedule): Uint8Array[] {
  const { n } = q, a2a = q.coll === "all_to_all", now = new Float32Array((n + 1) * n), sums = q.coll === "all_reduce" || q.coll === "reduce_scatter", out: Uint8Array[] = [];
  if (a2a) for (let c = 0; c < n; c++) for (let j = 0; j < n; j++) now[c * n + j] = c === j ? 2 : 1;
  else if (sums) now.fill(1, 0, n * n);
  else if (q.coll === "all_gather") for (let c = 0; c < n; c++) now[c * n + c] = 1;
  else now.fill(1, 0, n);
  const keep = () => out.push(Uint8Array.from(now, (x) => Math.round(x)));
  keep();
  for (const st of q.steps) {
    const was = now.slice();
    if (a2a) for (const m of st.moves) { const src = Math.floor(m.b / n), dst = m.b % n; if (m.s === src) now[src * n + dst] = now[src * n + dst] === 2 ? 2 : 0; }
    for (const m of st.moves) {
      const w = m.half ? 0.5 : 1;
      if (a2a) { const src = Math.floor(m.b / n), dst = m.b % n; if (m.d === dst) now[dst * n + src] = 2; }
      else if (st.part === "reduce") { now[m.d * n + m.b] += was[m.s * n + m.b] * w; now[m.s * n + m.b] -= was[m.s * n + m.b] * w; }
      else if (m.half) now[m.d * n + m.b] += was[m.s * n + m.b] * w;
      else now[m.d * n + m.b] = was[m.s * n + m.b];
    }
    keep();
  }
  return out;
}

/** Links crossed on the longest way, and links cut when the chips are split into two equal halves (one direction). */
export function shape(topo: Topo, n: number, dims: number[]) {
  if (topo === "full") return { hops: 1, cut: Math.floor(n / 2) * Math.ceil(n / 2), links: n - 1 };
  if (topo === "switch") return { hops: 2, cut: Math.floor(n / 2), links: 1 };
  const w = topo !== "mesh2d", k = Math.max(...dims);
  return { hops: dims.reduce((s, x) => s + (w ? Math.floor(x / 2) : x - 1), 0), cut: (w ? 2 : 1) * (n / k), links: (w ? 2 : 1) * dims.length };
}

/** Time of a collective on links of B bytes/s each way and a seconds per hop: the closed forms of
 *  vlsr/backends/astrasim.py (tested against its 10,032 stored ASTRA-sim runs). S is the array on one chip. */
export function textbook(topo: Topo, n: number, dims: number[], coll: Coll, algo: Algo, S: number, B: number, a: number): { latency: number; bytes: number } {
  const passes = coll === "all_reduce" ? 2 : 1, w = topo !== "mesh2d";
  if (coll === "broadcast") { const { hops } = shape(topo, n, dims); return topo === "full" ? { latency: 2 * a, bytes: (2 * S) / n / B } : { latency: hops * a, bytes: S / B }; }
  if (topo === "full") return { latency: (coll === "all_to_all" ? 1 : passes) * a, bytes: ((coll === "all_to_all" ? 1 : passes) * S) / n / B };
  if (coll === "all_to_all") { const per = w ? 2 : 1; return { latency: shape(topo, n, dims).hops * a, bytes: Math.max(...dims.map((k) => (S * Math.floor((k * k) / 4)) / (per * k)), ((n - 1) / n) * S / (per * dims.length)) / B }; }
  const r = w && algo === "both" ? 2 : 1; let bytes = 0, size = S;
  for (const k of dims) { bytes += ((k - 1) / k) * size / r / B; size /= k; }
  return { latency: passes * a * dims.reduce((s, k) => s + (r === 2 ? Math.floor(k / 2) : k - 1), 0), bytes: passes * bytes };
}
