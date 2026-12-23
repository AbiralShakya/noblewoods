// @ts-nocheck
import { THREE, C, mat, box, many, tube } from "../stage";

/** The boundaries of the chip, in the order a byte meets them: engine name, words, colour, and the step that explains it. */
export const BOUNDS = [
  ["compute:mxu", "Matrix arrays", C.array, "array"], ["compute:vpu", "Vector units", C.vector, "die"], ["memory:local", "SRAM beside the arrays", C.sram, "hierarchy"],
  ["memory:sram", "Shared SRAM", 0x9ccdb9, "hierarchy"], ["link:logic_controller_to_bank", "On-die bus", C.ctrl, "lowswing"], ["link:hbm_attachment", "Wires to HBM", C.copper, "interposer"], ["memory:hbm", "HBM", C.hbm2, "cells"],
] as const;
/** The boundary an operation waits on: "compute:vpu:mul" is the vector units. */
export const bound = (name) => BOUNDS.find((b) => String(name).startsWith(b[0])) ?? [String(name), String(name).replace(/^.*:/, "").replace(/_/g, " "), C.steel, undefined];
export const FAMILY = { attention: C.array, latent: C.vector, sparse: C.ctrl, recurrent: C.sram, none: C.steel };

const SI = [[1e18, "E"], [1e15, "P"], [1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"]];
export const si = (v, unit) => { if (v == null || !isFinite(v)) return "not known"; const s = SI.find(([k]) => Math.abs(v) >= k); const x = s ? v / s[0] : v; return `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ${s ? s[1] : ""}${unit}`; };
export const secs = (s) => (s == null ? "not known" : s >= 1 ? `${s.toFixed(2)} s` : s >= 1e-3 ? `${(s * 1e3).toPrecision(3)} ms` : `${(s * 1e6).toPrecision(3)} µs`);
export const joules = (j) => (j == null ? "not known" : j >= 1 ? `${j.toPrecision(3)} J` : j >= 1e-3 ? `${(j * 1e3).toPrecision(3)} mJ` : `${(j * 1e6).toPrecision(3)} µJ`);
/** A table entry at a length: exact at the table's lengths, a straight line between them. */
export function at(v, lengths, s) {
  if (!Array.isArray(v)) return v; if (s <= lengths[0]) return v[0]; const n = lengths.length; if (s >= lengths[n - 1]) return v[n - 1];
  const i = lengths.findIndex((x) => x >= s), f = (s - lengths[i - 1]) / (lengths[i] - lengths[i - 1]); return v[i - 1] + f * (v[i] - v[i - 1]);
}
export const tableName = (op) => op.replace(/^L\d+\./, "").replace(/\d+/g, "#").replace(/\.(gemm_epilogue|rest)$/, "");
const plain = { "mlp.gate_up": "feed-forward, up", "mlp.down": "feed-forward, down", lm_head: "output head", q_proj: "query projection", k_proj: "key projection", v_proj: "value projection", o_proj: "output projection", state_fused: "recurrent state update", "experts.select": "fetch chosen experts", "experts.gate_up": "experts, up", "experts.down": "experts, down", in_proj_qkv: "query, key, value projection", in_proj_z: "gate projection", out_proj: "output projection", kv_append: "store key and value", rope: "rotary position", qk_norm: "query, key norm", embed: "embedding lookup", "conv#d": "short convolution", conv1d: "short convolution" };
export const words = (op) => { const k = tableName(op); return plain[k] ?? plain[op] ?? k.replace(/[._]/g, " ").replace(/ hc /, " stream ").replace(/#/g, ""); };

/** Mid-sentence form. Names keep their capitals. */
export const lower = (s) => (/^[A-Z][a-z]/.test(s) && !/^(Gated Delta|Kimi|Mamba)/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
const upper = (s) => s[0].toUpperCase() + s.slice(1);
/** The arrays' peak in each number format a run used. The run reports one, and the total time with every product at its own format's peak; with
 *  attention in one format and products with weights in the other, that total gives the second. */
export function arrayPeaks(unit, attention) {
  const P = unit?.peak_flops_per_s, F = unit?.flops_per_step, t = unit?.time_floor_s; if (!P) return []; if (!F || !t || !attention || Math.abs(F / P / t - 1) < 1e-3) return [{ p: P, of: "" }];
  const near = (q) => q > 0 && [2, .5].some((r) => Math.abs(q / P / r - 1) < .05), weights = (F - attention) / (t - attention / P), other = attention / (t - (F - attention) / P), two = near(weights) ? [P, weights] : near(other) ? [other, P] : null;
  return two ? [{ p: two[0], of: ", attention" }, { p: two[1], of: ", weights" }].sort((a, b) => a.p - b.p) : [{ p: P, of: "" }];
}
const flat = (o) => mat(o, { rough: .6 });
/** The layers as drawers, the chosen one pulled out, and its operations in front. */
export function buildLayers(s) {
  const g = new THREE.Group(), L = [], n = s.layers.length, W = 9, D = 5, H = 9.5, p = H / (n + 2), th = p * .78, y = (i) => p * (i + 1), pull = 6.4, sel = s.sel, half = W / 2 - .15;
  g.add(box(W, th, D, flat(C.steel), 0, 0, 0, { title: "Embedding", rows: [["Table", `${s.vocab.toLocaleString()} × ${s.d.toLocaleString()}`], ["Used per token", "1 row"]] }));
  g.add(box(W, th, D, flat(C.steel), 0, y(n), 0, { title: "Output head", rows: [["Matrix", `${s.d.toLocaleString()} × ${s.vocab.toLocaleString()}`], ["Weights", s.tied ? "the embedding table" : "its own"], ...(s.headTime ? [["Time", secs(s.headTime)]] : [])] }));
  const longest = Math.max(1e-12, ...s.layers.map((l) => l.time ?? 0));
  s.layers.forEach((l, i) => {
    const z = i === sel ? pull : 0, info = { title: `Layer ${i}`, rows: [["Token mixer", l.mixer.label], ...l.mixer.rows.map(([a, b]) => [a, String(b)]), ["Feed-forward", l.mlp.label], ...l.mlp.rows.map(([a, b]) => [a, String(b)]), ...(l.time ? [["Time", secs(l.time)], ["Energy", joules(l.energy)], ["HBM traffic", si(l.hbm, "B")]] : [])] };
    if (l.mixer.family !== "none") g.add(box(half, th, D, flat(FAMILY[l.mixer.family]), -W / 4, y(i), z, info, n < 60));
    if (l.mlp.kind !== "none") g.add(box(half, th, D, flat(l.mlp.kind === "moe" ? C.hbm2 : C.interposer), W / 4, y(i), z, info, n < 60));
    if (l.time) g.add(box(Math.max(.02, 4 * l.time / longest), th * .8, .5, flat(i === sel ? C.light : C.silicon), -W / 2 - .4 - 2 * l.time / longest, y(i), D / 2 - .4, info, false));
  });
  const streams = s.streams.n; for (let k = 0; k < streams; k++) { const x = (k - (streams - 1) / 2) * .55; g.add(tube([[x, -.1, -D / 2 - .5], [x, H * .5, -D / 2 - .5], [x, H + .6, -D / 2 - .5]], .11, flat(C.copper), 8)); }
  const l = s.layers[sel], top = y(sel) + th;
  if (l) {
    const m = l.mixer, hs = Math.min(64, m.heads ?? 0), kv = Math.min(hs, m.kv || 0);
    if (hs) {
      const cols = Math.ceil(Math.sqrt(hs * half / D)), rows = Math.ceil(hs / cols), cw = (half - .5) / cols, cd = (D - .6) / rows, a = Math.min(cw, cd) * .62, pts = [], kvs = [];
      for (let i = 0; i < hs; i++) pts.push([-W / 4 - (half - .5) / 2 + ((i % cols) + .5) * cw, top + a / 2 + .02, pull - (D - .6) / 2 + (Math.floor(i / cols) + .5) * cd]);
      for (let i = 0; i < kv; i++) { const at0 = pts[Math.floor(i * hs / kv)]; kvs.push([at0[0], at0[1] + a * .85, at0[2]]); }
      g.add(many(new THREE.BoxGeometry(a, a, a), flat(0xdfe6f0), pts, { title: m.label, rows: [["Heads drawn", String(hs)], ...m.rows.map(([x, v]) => [x, String(v)])] }));
      if (kv && kv < hs) g.add(many(new THREE.BoxGeometry(a * .7, a * .7, a * .7), flat(C.sram), kvs, { title: "Key-value heads", rows: [["Number", String(m.kv)], ["Query heads sharing each", String(m.heads / m.kv)]] }));
    }
    if (l.mlp.kind === "moe") {
      const E = l.mlp.experts, cols = Math.ceil(Math.sqrt(E * half / D)), rows = Math.ceil(E / cols), cw = (half - .4) / cols, cd = (D - .5) / rows, a = Math.min(cw, cd) * .7, off = [], on = [];
const picked = new Set(Array.from({ length: l.mlp.top }, (_, i) => (i * Math.round(E * .382) + 5 + sel * 7) % E));
      for (let i = 0; i < E; i++) { const used = picked.has(i), h = used ? a * 1.6 : a * .5; (used ? on : off).push([W / 4 - (half - .4) / 2 + ((i % cols) + .5) * cw, top + h / 2 + .01, pull - (D - .5) / 2 + (Math.floor(i / cols) + .5) * cd]); }
      g.add(many(new THREE.BoxGeometry(a, a * .5, a), flat(C.silicon), off, { title: "Experts not used by this token", rows: [["Experts", String(E)]] }), many(new THREE.BoxGeometry(a, a * 1.6, a), flat(C.light), on, { title: "Experts used by one token", rows: [["Used", `${l.mlp.top} of ${E}`], ["Which ones", "for illustration"]] }));
    }
    L.push({ title: `Layer ${sel}, ${lower(m.family === "none" ? l.mlp.label : m.label)}`, sub: m.family === "none" ? "" : l.mlp.kind === "none" ? "" : lower(l.mlp.label) + (l.mlp.experts ? `, ${l.mlp.top} of ${l.mlp.experts} used` : ""), at: [W / 2, top, pull], dx: 40, dy: -30 });
  }
  // The chosen layer's operations, in order. Length is time and height is power, so the front face is energy.
  if (s.ops?.length) {
    const total = s.ops.reduce((a, o) => a + o.time, 0), X = 22, z = 13.5, w = (o) => X * o.time / total, power = Math.max(...s.ops.map((o) => o.energy / o.time)); let x = -X / 2;
    g.add(box(X + .4, .08, 2.6, flat(C.silicon), 0, -.1, z)); const big = [...s.ops].sort((a, b) => b.time - a.time).slice(0, 2);
    for (const o of s.ops) { const b = bound(o.bound), h = Math.max(.05, 2.6 * (o.energy / o.time) / power), W1 = w(o), chosen = o === s.op; g.add(box(Math.max(.012, W1 * .985), h, chosen ? 2.4 : 1.8, flat(b[2]), x + W1 / 2, 0, z, { title: words(o.name), rows: o.rows, go: b[3] }, W1 > .1)); if (big.includes(o)) L.push({ title: upper(words(o.name)), sub: `${secs(o.time)}, waits on ${lower(b[1])}`, ...(x + W1 / 2 > 3.5 ? { at: [x + W1 / 2, h, z], dx: 46, dy: -40 } : { at: [x + W1 / 2, 0, z + .9], dx: -10, dy: 44 }) }); x += W1; }
  }
  L.push({ title: streams > 1 ? `${streams} residual streams` : "Residual stream", sub: streams > 1 ? lower(s.streams.label) : s.streams.label === "Attention residuals" ? "with attention over earlier blocks" : "each block adds to it", at: [0, H + .6, -D / 2 - .5], dx: 60, dy: -22 });
  if (s.waiting) L.push({ title: s.waiting, at: [0, 0, D / 2], dx: -120, dy: 60 });
  if (s.layers.some((l) => l.time)) L.push({ title: "Time of each layer", sub: `up to ${secs(longest)}`, at: [-W / 2 - 2.4, y(n - 1), D / 2], dx: -80, dy: 60 });
  return { kind: "Layers", group: g, labels: L, view: { target: [2, .2, 6], dist: 50, az: 20, el: 27, span: 15, floor: -.1 } };
}

/** One training step in time: the layers forward and back, and what each keeps in memory between. */
export function buildTraining(s) {
  const g = new THREE.Group(), L = [], X = 26, D = 7, k = X / s.total, n = s.n, dz = D / (n + 2), zz = (i) => D / 2 - (i + 1) * dz, x0 = -X / 2, H = 9, ky = H / Math.max(1, s.peak);
  g.add(box(X + .6, .1, D + .6, flat(C.silicon), 0, -.1, 0));
  for (const r of s.rows) { const w = Math.max(.03, (r.t1 - r.t0) * k); g.add(box(w, .55, dz * .86, flat(r.pass === "forward" ? C.array : C.vector), x0 + r.t0 * k + w / 2, 0, zz(r.row), { title: `${r.title}, ${r.pass}`, rows: r.rows }, w > .12)); }
  let y = 0; for (const m of s.kept) { const w = (m.t1 - m.t0) * k, h = m.bytes * ky; if (w <= 0) continue; g.add(box(w, h * .94, .8, flat(m.head ? C.light : y % 2 < 1 ? C.sram : 0x7cc3a8), x0 + m.t0 * k + w / 2, y, -D / 2 - 1.6, { title: `Kept for ${m.title}`, rows: [["Bytes", si(m.bytes, "B")], ["Written at", secs(m.t0)], ["Released at", secs(m.t1)]], go: "cells" }, h > .1)); y += h; }
  const cur = box(.05, H + 1, D + 3.4, mat(C.light, { alpha: .45, glow: .5 }), x0, 0, -1, undefined, false); g.add(cur);
  const mid = x0 + s.turn * k; L.push({ title: "Forward", sub: secs(s.turn), at: [x0 + s.turn * k * .5, .55, zz(n / 2)], dx: -70, dy: 70 });
  if (s.back) L.push({ title: "Backward", sub: secs(s.total - s.turn), at: [mid + (s.total - s.turn) * k * .5, .55, zz(n / 2)], dx: 40, dy: 70 });
  if (s.kept.length) L.push({ title: "Activations kept in memory", sub: `${si(s.peak, "B")} at the turn`, at: [mid, y, -D / 2 - 1.6], dx: 90, dy: -30 });
  const head = s.kept.find((m) => m.head); if (head) L.push({ title: "Output head's scores", sub: `${si(head.bytes, "B")} of it`, at: [mid, y - head.bytes * ky / 2, -D / 2 - 1.2], dx: 90, dy: 24 });
  return { kind: "Training", group: g, labels: L, view: { target: [.6, .4, 0], dist: 53, az: 12, el: 24, span: 16, floor: -.1 }, tick: (_, t) => { cur.position.x = x0 + X * ((t / 9) % 1); } };
}

/** The measured A100 steps, one lane each: forward, backward, optimizer. */
export function buildA100(s) {
  const g = new THREE.Group(), L = [], X = 24, max = Math.max(...s.rows.map((r) => r.forward[0] + r.backward[0] + r[s.optimizer][0])), k = X / max, dz = 2.1;
  s.rows.forEach((r, i) => { const z = (i - (s.rows.length - 1) / 2) * dz; let x = -X / 2, q = -X / 2;
    for (const [key, name, c] of [["forward", "Forward", C.array], ["backward", "Backward", C.vector], [s.optimizer, s.optimizer === "muon" ? "Muon, 5 iterations" : "AdamW", C.copper]]) { const [m, p] = r[key], w = m * k, v = p * k, rows = [["Measured", `${m} ms`], ["Our prediction", `${p} ms`], ["Difference", `${((p / m - 1) * 100).toFixed(0)}%`]], info = { title: `${name}, ${r.name}`, rows: [["Batch × tokens", `${r.batch} × ${r.tokens.toLocaleString()}`], ...rows] };
      g.add(box(w * .99, 1, .8, flat(c), x + w / 2, 0, z - .25, info), box(v * .99, .4, .5, mat(c, { alpha: .7 }), q + v / 2, 0, z + .5, info)); if (i === s.rows.length - 1 && key !== "forward") L.push({ title: name, sub: `${m} ms measured`, at: key === "backward" ? [x + w / 2, 0, z + .8] : [x + w / 2, 1, z - .25], dx: 20, dy: key === "backward" ? 40 : -50 }); x += w; q += v; }
    if (i % 3 === 0) L.push({ title: r.name, sub: "three batch and token sizes", at: [-X / 2, 1, z], dx: -30, dy: -50 }); });
  L.push({ title: "Low bars are our predictions", at: [-X / 2 + 2, 0, (s.rows.length - 1) / 2 * dz + .8], dx: -10, dy: 44 });
  g.add(box(X + 1, .1, s.rows.length * dz + 1, flat(C.silicon), 0, -.1, 0));
  return { kind: "A100", group: g, labels: L, view: { target: [.5, -2.5, 3], dist: 50, az: 12, el: 38, span: 15, floor: -.1 } };
}

/** For each mixer, two cubes whose volumes are the bytes and the FLOPs of one token in one layer. */
export function buildMixers(s) {
  const g = new THREE.Group(), L = [], keys = Object.keys(s.mixers), side = (v, max) => 6 * Math.cbrt(v / max), last = s.lengths.length - 1, get = (v, i) => (Array.isArray(v) ? v[i] : v), maxB = Math.max(...keys.map((k) => get(s.mixers[k].context_bytes, last))), maxF = Math.max(...keys.map((k) => get(s.mixers[k].flops, last)));
  keys.forEach((k, i) => { const m = s.mixers[k], x = (i % 3 - 1) * 12.5, z = i < 3 ? -4.5 : 5, b = get(m.context_bytes, s.i), f = get(m.flops, s.i), e = get(m.elements, s.i), a = side(b, maxB), c = side(f, maxF);
    const info = { title: m.label, rows: [["Context", si(b, "B")], ["Matrix", si(f, "FLOP")], ["Vector", si(e, "FLOP")], ["FLOPs per byte", (f / b).toFixed(1)], ["Weights", si(m.weight_bytes, "B")]] };
    g.add(box(11.6, .1, 8.6, flat(C.silicon), x, -.1, z, info), box(a, a, a, flat(C.hbm2), x - 3, 0, z, info), box(c, c, c, flat(C.array), x + 3, 0, z, info));
    L.push({ title: m.label, sub: `${si(b, "B")}, ${si(f, "FLOP")}`, at: i < 3 ? [x - 3, a, z] : [x - 3, 0, z + 4.2], dx: i < 3 ? 6 : -10, dy: i < 3 ? -66 : 26 }); });
  return { kind: "Mixers", group: g, labels: L, view: { target: [0, -3.4, 5], dist: 80, az: 0, el: 40, span: 21, floor: -.1 } };
}
