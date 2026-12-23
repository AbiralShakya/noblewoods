import type { Control, Opt, StackView } from "../types";
import { createElement } from "react";
import { CollectiveSheet, compare } from "../sheets/collectives";
import { type Algo, type Coll, type Topo, algorithms, dimsOf, schedule, shape, textbook } from "../scenes/schedule";
import { bytesText, flat, levels, published, si } from "../scenes/scale";

const TOPOS: Array<[Topo, string]> = [["switch", "Switch"], ["full", "Every pair linked"], ["ring", "Ring"], ["mesh2d", "2D mesh"], ["torus2d", "2D torus"], ["torus3d", "3D torus"]];
const COLLS: Array<[Coll, string]> = [["all_reduce", "All-reduce"], ["all_gather", "All-gather"], ["reduce_scatter", "Reduce-scatter"], ["all_to_all", "All-to-all"], ["broadcast", "Broadcast"]];
const ALGOS: Record<Algo, string> = { both: "Ring, both ways round", one: "Ring, one way round", direct: "Direct", ring: "Ring", tree: "Two trees", switch: "In the switch" };
const DOES: Record<Coll, string> = {
  all_reduce: "All-reduce: every chip starts with its own array and ends with the sum of all of them. Tensor parallel layers and gradient sums use it.",
  all_gather: "All-gather: every chip starts with one block and ends with all of them.",
  reduce_scatter: "Reduce-scatter: every chip starts with a whole array and ends with one block of the sum. It is all-gather run backwards.",
  all_to_all: "All-to-all: every chip sends a different block to every other. Expert parallel layers use it twice.",
  broadcast: "Broadcast: chip 0's array is copied to every chip.",
};
const name = <T,>(list: Array<[T, string]>, k: T) => list.find(([v]) => v === k)![1];

/** The options as they apply: a choice the shape does not have falls back to its first. */
function chosen(o: Opt) {
  let n = Number(o.n); const topo = o.topo as Topo, coll = o.coll as Coll; if (!dimsOf(topo, n)) n = 8;
  const list = algorithms(topo, coll), algo: Algo = list.includes(o.algo) ? o.algo : list[0], net: string = topo === "full" && n === 4 && coll !== "broadcast" ? o.net : o.net === "a100" ? "port" : o.net;
  return { n, topo, coll, algo, list, net, S: 2 ** Number(o.size), dims: dimsOf(topo, n)! };
}
type Pick = ReturnType<typeof chosen>;
const byEngine = (p: Pick) => p.coll !== "broadcast" && (p.topo === "switch" || (p.topo === "full" && p.net === "a100"));
function link(K: any, p: Pick) { const L = K.links, per = shape(p.topo, p.n, p.dims).links; return p.net === "tpu" ? { B: L.tpu.link_bytes_per_s, a: L.tpu.hop_s } : { B: L.port.port_bytes_per_s / per, a: L.port.hop_s }; }
function time(K: any, p: Pick, S: number) {
  if (byEngine(p)) { const lv = levels(K, p.topo === "switch" ? "nvl72" : "nv4_a100", p.n)[0], r = flat(K, p.coll as any, S, p.n, lv, p.algo === "direct" ? "ring" : p.algo); return { latency: r.latency, bytes: r.bandwidth, extrapolated: r.extrapolated }; }
  const { B, a } = link(K, p); return { ...textbook(p.topo, p.n, p.dims, p.coll, p.algo, S, B, a), extrapolated: false };
}
/** Bytes one chip sends in all. */
const sent = (p: Pick) => (p.algo === "switch" ? 1 : p.coll === "broadcast" ? 1 : ((p.coll === "all_reduce" ? 2 : 1) * (p.n - 1)) / p.n) * p.S;
/** A torus splits the array over all its axes at once and uses each axis both ways, so no link is idle: vlsr/torus.py at_once, How to Scale Your Model part 3. */
const allAxes = (topo: string, p: Pick, dims: number[], b: number, t: { latency: number; bytes: number }) => (/^torus/.test(topo) && p.coll !== "all_to_all" && p.coll !== "broadcast" ? { ...t, bytes: sent(p) / (b * 2 * dims.filter((d) => d > 1).length) } : t);
const measured = (K: any, p: Pick, S: number) => (p.topo === "switch" && S <= 2 ** 25 && (p.coll === "all_reduce" || p.coll === "all_to_all") ? published(K, p.coll, S, p.n, p.algo) : null);
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const s3 = (x: number) => si(x, "s");

export const view: StackView = {
  id: "collectives", order: 90, title: "Chips and collectives", about: "Chips exchanging one array. Everything is computed from the exchange's own schedule, and the time axis is to scale.",
  options: { topo: "ring", n: 8, coll: "all_reduce", algo: "one", size: 16, net: "port" },
  sheet: (ctx, o) => {
    const p = chosen(o), K = ctx.data, q = schedule(p.topo, p.n, p.coll, p.algo)!, t = time(K, p, p.S), { B, a } = link(K, p), port = K.links.port.port_bytes_per_s, hop = K.links.port.hop_s;
    return createElement(CollectiveSheet, { q, S: p.S, hop: byEngine(p) ? t.latency / q.steps.length : a, wire: byEngine(p) ? p.S / 9e11 : p.S / B, follow: 0, rows: compare(p.n, p.coll, p.S, port, hop, (topo, dims, b) => allAxes(topo, p, dims, b, textbook(topo, p.n, dims, p.coll, algorithms(topo, p.coll)[0], p.S, b, hop))) });
  },
  controls: (_, o, set) => {
    const p = chosen(o), sizes = [4, 8, 16, 32, 64].filter((n) => dimsOf(p.topo, n)), a100 = p.topo === "full" && p.n === 4 && p.coll !== "broadcast";
    return [
      pick("Network", TOPOS, p.topo, (topo) => set({ topo})), pick("Chips", sizes.map((n) => [n, `${n}${dimsOf(p.topo, n)!.length > 1 ? ` (${dimsOf(p.topo, n)!.join(" × ")})` : ""}`]), p.n, (n) => set({ n: Number(n)})),
      pick("Collective", COLLS, p.coll, (coll) => set({ coll})), pick("Algorithm", p.list.map((a) => [a, ALGOS[a]]), p.algo, (algo) => set({ algo})),
      { type: "slider", label: "Array on each chip", min: 10, max: 30, step: 1, value: Number(o.size), format: (v) => bytesText(2 ** v), set: (size) => set({ size }) },
      ...(p.topo === "switch" ? [] : [pick("Link numbers", [["port", "900 GB/s per chip, shared out"], ["tpu", "45 GB/s per link (TPU v5e)"], ...(a100 ? [["a100", "Four A100s, fitted"] as [string, string]] : [])], p.net, (net) => set({ net }))]),
    ];
  },
  facts: (ctx, o) => {
    const K = ctx.data, p = chosen(o), t = time(K, p, p.S), sum = t.latency + t.bytes, sc = shape(p.topo, p.n, p.dims), { B, a } = link(K, p), real = measured(K, p, p.S), engine = byEngine(p), unit = time(K, p, 1), T = K.terms[p.coll];
    const equations = engine
      ? [p.algo === "switch" ? `t = a0 + a1${p.coll === "all_reduce" ? "" : " / 2"} + S / (η B)` : p.algo === "tree" ? "t = a0 + a1 log2(n) + 2 (n-1)/n S / (η B)" : `t = a0 + a1 (n-1) + ${p.coll === "all_reduce" ? "2 " : ""}(n-1)/n S / (η B)`, `a0 ${T.latency_us} µs, a1 ${T.latency_per_peer_us} µs, η ${T.bandwidth_efficiency}`, `B ${p.topo === "switch" ? "900 GB/s" : `${p.n - 1} × 100 GB/s`} each way, S ${bytesText(p.S)}`]
      : ["t = hops × a + bytes on the busiest link / B", `a ${s3(a)}, B ${si(B, "B/s")} per link each way`, `${s3(sum)} = ${s3(t.latency)} + ${s3(t.bytes)}`];
    const notes = [DOES[p.coll]];
    if (engine) notes.push(p.topo === "switch" ? `The engine prices this network. Its terms are fitted on 2 and 4 A100s joined directly${t.extrapolated ? `, so ${p.n} chips is an extrapolation` : ""}, and no switch was measured by us.` : "The engine prices this board, and its terms were fitted on it.");
    else notes.push(`This is the textbook formula only: the engine's rack model prices switched networks and one board of four chips, not ${p.topo === "switch" ? "a broadcast" : p.topo === "full" ? "this one" : "a ring, mesh or torus"}. It has no software time, so do not set it beside the switch's time.`);
    if (real) notes.push(p.coll === "all_to_all" ? "The published time is an assumption: the paper has no all-to-all, and this is its all-reduce where every chip writes the same bytes to every other." : p.algo === "switch" ? "The published time is the paper's fastest all-reduce that lets the switch copy data. Its GPUs do the adding; ours adds in the switch." : "The published time was measured on GB200 with NCCL. Our terms come from older software and are slower.");
    if (p.algo === "tree") notes.push("Drawn: one array through NCCL's two trees. NCCL sends many small pieces at once, so each chip sends as much as in a ring. That is what the time assumes.");
    if (p.algo === "switch") notes.push("Going up and coming down are drawn one after the other. In the time they overlap.");
    if ((p.topo === "torus2d" || p.topo === "torus3d") && p.coll !== "all_to_all" && p.coll !== "broadcast") notes.push(`One axis is finished before the next. Google's scaling book instead splits the array over all ${p.dims.length} axes at once, and then the bytes take ${s3((sent(p) / B) / (p.dims.length * (p.algo === "both" ? 2 : 1)))}.`);
    if (p.coll === "broadcast" && p.topo !== "switch" && p.topo !== "full") notes.push(`Drawn with ${p.n} blocks. The formula is for many small ones.`);
    notes.push(`State of the art. ${K.published.map((r: any) => `${r.what}: ${r.value}`).join(". ")}.`);
    
    return {
      rows: [["Time", s3(sum)], ["Latency", s3(t.latency)], ["Moving bytes", s3(t.bytes)], ["Each chip sends", bytesText(sent(p))], ["Steps", String(schedule(p.topo, p.n, p.coll, p.algo)!.steps.length)], ["Longest way", `${sc.hops} link${sc.hops > 1 ? "s" : ""}`], ["Across the middle", si(sc.cut * (p.topo === "switch" ? 9e11 : p.net === "a100" ? K.domains.nv4_a100.pair_bytes_per_s : B), "B/s")], ["Latency equals bytes at", bytesText(t.latency / unit.bytes)],
        ...(real ? [["Published for GB200", s3(real)], ["Ours / published", `${(sum / real).toFixed(2)}×`]] as Array<[string, string]> : [])],
      equations, notes, sources: [...K.published.map((r: any) => `${r.what}: ${r.source}. ${r.url}`), "Terms: vlsr/rack.py, fitted on our own nccl-tests runs", "Textbook forms: vlsr/backends/astrasim.py, equal to its stored ASTRA-sim 2.0 runs within 0.1%", "TPU v5e link and 1 µs a hop: J. Austin et al., How to Scale Your Model, 2025, jax-ml.github.io/scaling-book", "0.21 µs a hop: an upper bound derived from a measured H100 load, vlsr/backends/astrasim_data", "Two trees: NCCL, src/graph/trees.cc"],
    };
  },
  plot: {
    title: (_, o) => `${name(COLLS, chosen(o).coll)} on ${chosen(o).n} chips: time against array size`, height: 170,
    note: (_, o) => { const p = chosen(o); return byEngine(p) ? "Solid: this choice. Thin: the other algorithms. Dashed: published for GB200, to 32 MiB." : "Solid: this network. Thin: the other shapes with the same link numbers. All textbook."; },
    draw: (c, w, h, ctx, o, _, css) => {
      const K = ctx.data, p = chosen(o), L = 44, R = 8, T = 6, B = 24, xs = Array.from({ length: 21 }, (_, i) => 10 + i), lines: Array<{ y: number[]; kind: string; tag?: string }> = [], total = (q: Pick, S: number) => { const t = time(K, q, S); return t.latency + t.bytes; };
      if (byEngine(p)) for (const algo of p.list) lines.push({ y: xs.map((x) => total({ ...p, algo }, 2 ** x)), kind: algo === p.algo ? "main" : "other", tag: ALGOS[algo] });
      else for (const [topo] of TOPOS) { const dims = dimsOf(topo, p.n); if (topo === "switch" || !dims) continue; const list = algorithms(topo, p.coll), q: Pick = { ...p, topo, dims, algo: list.includes(p.algo) ? p.algo : list[0], net: p.net === "a100" ? "port" : p.net }; lines.push({ y: xs.map((x) => total(q, 2 ** x)), kind: topo === p.topo ? "main" : "other", tag: name(TOPOS, topo) }); }
      if (measured(K, p, 1024)) lines.push({ y: xs.filter((x) => x <= 25).map((x) => measured(K, p, 2 ** x)!), kind: "real" });
      const all = lines.flatMap((l) => l.y), lo = Math.floor(Math.log10(Math.min(...all))), hi = Math.ceil(Math.log10(Math.max(...all))), X = (x: number) => L + ((x - 10) / 20) * (w - L - R), Y = (t: number) => h - B - ((Math.log10(t) - lo) / (hi - lo)) * (h - B - T);
      c.lineWidth = 1; c.fillStyle = css("--ink-3"); c.strokeStyle = css("--rule"); c.textAlign = "right"; for (let e = lo; e <= hi; e++) { c.beginPath(); c.moveTo(L, Y(10 ** e)); c.lineTo(w - R, Y(10 ** e)); c.stroke(); c.fillText(si(10 ** e, "s"), L - 6, Y(10 ** e) + 4); } c.textAlign = "center"; for (const x of [10, 15, 20, 25, 30]) c.fillText(bytesText(2 ** x), Math.min(w - 20, X(x)), h - 7);
      for (const l of [...lines].sort((a, b) => (a.kind === "main" ? 1 : 0) - (b.kind === "main" ? 1 : 0))) { c.setLineDash(l.kind === "real" ? [4, 3] : []); c.strokeStyle = css(l.kind === "main" ? "--s1" : l.kind === "real" ? "--s2" : "--ink-3"); c.globalAlpha = l.kind === "other" ? 0.55 : 1; c.lineWidth = l.kind === "main" ? 2 : 1.25; c.beginPath(); l.y.forEach((y, i) => (i ? c.lineTo(X(xs[i]), Y(y)) : c.moveTo(X(xs[i]), Y(y)))); c.stroke(); }
      c.setLineDash([]); c.globalAlpha = 1; c.fillStyle = css("--s1"); c.beginPath(); c.arc(X(Number(o.size)), Y(total(p, p.S)), 4, 0, 7); c.fill();
    },
  },
};
