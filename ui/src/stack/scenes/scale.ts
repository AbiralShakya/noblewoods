/** The arithmetic of vlsr/rack.py and vlsr/arch_scale.py on the page, so that a slider answers at once. The constants come
 *  from vlsr/stack/steps/collectives.py, which reads them from the engine. tests/test_stack_scale.py holds every function
 *  here to the engine's own answer. No drawing here. */
import type { Ctx, PointResult } from "../types";

export type Kind = "all_reduce" | "reduce_scatter" | "all_gather" | "all_to_all" | "p2p";
export type Strategy = "tp" | "ep" | "pp" | "dp";
export interface Level { name: string; gpus: number; rate: number; direct: boolean; pj: number; switches: number; switchW: number; ports: number; radix: number; nics: number; nicW: number; idleBits: number; idlePj: number; leaves?: number; spines?: number }
export interface Part { seconds: number; latency: number; bandwidth: number; overlapped: number; bytes: number; extrapolated: boolean }
export interface Shape { hidden: number; layers: number; runs: number; moe_runs: number; hop_vectors: number[]; experts: number; top_k: number; heads: number; kv_heads: number }
export interface Chip { step: number; tokens: number; energy: number; static_w: number; phase: string }
export interface Net { topology: string; port?: number; latency?: "a100" | "gb200"; switchFactor?: number }
export interface RackAnswer { compute: number; comm: number; bubble: number; step: number; tokens_per_s: number; efficiency: number; share: number; ops: Array<[Kind, number, number]>; levels: Level[]; parts: Part[]; energy: Record<string, number>; j_per_token: number; watts: number; tok_s_mw: number; busy: number[] }

/** The collective's fitted terms: a0 + a1 (g - 1) + bytes / (eta B). */
export const terms = (K: any, kind: Kind, level?: string): [number, number, number] => { const t = K.terms[kind === "p2p" ? "all_to_all" : kind], [f, e] = level === "nvl72" && K.nvlink5 ? K.nvlink5 : [1, 1]; return [t.latency_us * 1e-6 * f, t.latency_per_peer_us * 1e-6 * e, t.bandwidth_efficiency]; };

/** The network's constants with the options of the chip file on screen (vlsr/accuracy.py NETWORK), as vlsr/rack.py reads them. */
export function networkOf(ctx: Ctx): any {
  const K = ctx.all.collectives, on = ctx.get<Record<string, string>>("accuracy", {}), A = K?.options; if (!A || !["switch_chips", "copper_loss", "optics", "nvlink5_latency"].some((k) => on[k])) return K;
  const out = { ...K }; if (on.switch_chips) { out.nvswitch = A.switch_chips.nvswitch; out.nvswitch_w = A.switch_chips.nvswitch_w; out.domains = { ...K.domains, nvl72: { ...K.domains.nvl72, switches: A.switch_chips.switches } }; }
  if (on.copper_loss) out.rack_copper_pj = A.copper_loss[String(out.nvswitch.lane_gbps)].pj;
  if (on.optics) out.optical_pj = A.optics[on.optics];
  if (on.nvlink5_latency) { const r = K.terms.all_reduce, a = A.nvlink5_latency; out.nvlink5 = [a.latency_us / r.latency_us, a.latency_per_peer_us / r.latency_per_peer_us]; }
  return out;
}

export function levels(K: any, topology: string, gpus: number, port = 1): Level[] {
  const D = K.domains[topology], cu = topology === "nvl72" ? K.rack_copper_pj ?? K.copper_pj : K.copper_pj;
  if (D.kind === "direct") {
    if (gpus > D.gpus) throw new Error(`${topology}: holds at most ${D.gpus} GPUs in its scale-up domain`);
    return [{ name: topology, gpus, rate: D.pair_bytes_per_s, direct: true, pj: cu, switches: 0, switchW: 0, ports: 0, radix: 0, nics: 0, nicW: 0, idleBits: 0, idlePj: 0 }];
  }
  const sw = K.nvswitch, full = D.per_gpu_full_duplex_bytes_per_s / 2, rate = full * port, size = Math.min(gpus, D.gpus), each = sw.full_duplex_bytes_per_s / sw.radix / 2, ports = Math.ceil(rate / each);
  const switches = D.switches ? Math.ceil((D.switches * size) / D.gpus * ports / Math.ceil(full / each)) : Math.ceil((size * ports) / sw.radix), lanes = Math.floor((ports * sw.lanes) / sw.radix);
  const up: Level = { name: topology, gpus: size, rate, direct: false, pj: 2 * cu, switches, switchW: K.nvswitch_w, ports: size * ports, radix: sw.radix, nics: 0, nicW: 0, idleBits: size * lanes * sw.lane_gbps * 1e9, idlePj: cu };
  if (gpus === 1) return [{ ...up, switches: 0, ports: 0, idleBits: 0 }];
  if (gpus <= D.gpus) return [up];
  if (gpus % D.gpus) throw new Error(`${gpus} GPUs: a multiple of the ${D.gpus}-GPU domain`);
  const m = gpus / D.gpus, so = K.scale_out, near = so.gpu_to_leaf_m <= K.reach_m ? K.copper_pj : K.optical_pj, far = so.leaf_to_spine_m <= K.reach_m ? K.copper_pj : K.optical_pj, nics = gpus * so.nics_per_gpu, over = so.oversubscription, r = so.radix;
  let cables = near === K.optical_pj ? nics : 0, leaves = 1, spines = 0, pj = 2 * near, used = nics;
  if (nics > r) { const down = Math.floor((r * over) / (1 + over)); leaves = Math.ceil(nics / down); spines = Math.ceil((leaves * (r - down)) / r); pj += 2 * far; used = nics + 2 * leaves * (r - down); if (far === K.optical_pj) cables += leaves * (r - down); }
  return [{ ...up, switches: up.switches * m, ports: up.ports * m, idleBits: up.idleBits * m },
    { name: "scale_out", gpus: m, rate: (so.nic_gbps * 1e9) / 8 / (nics > r ? over : 1), direct: false, pj, switches: leaves + spines, leaves, spines, switchW: so.switch_w, ports: used, radix: r, nics, nicW: so.nic_w, idleBits: cables * 2 * so.nic_gbps * 1e9, idlePj: K.optical_pj }];
}

/** Microseconds of a published GB200 curve (vlsr/arch_scale.py _curve). */
function curve(K: any, name: string, size: number, g: number): number {
  const sizes: number[] = K.gb200.bytes, rows = K.gb200.all_reduce_us[name] as Record<string, number[]>, L = Math.log2;
  const at = (r: number[]) => { if (size >= sizes[sizes.length - 1]) return (r[r.length - 1] * size) / sizes[sizes.length - 1]; const x = Math.max(L(Math.max(size, 1)) - L(sizes[0]), 0), i = Math.min(Math.floor(x), r.length - 2); return r[i] * (r[i + 1] / r[i]) ** (x - i); };
  const N = Object.keys(rows).map(Number).sort((a, b) => a - b); let hi = N.findIndex((n) => n >= g); if (hi < 0) hi = N.length - 1; const lo = N[hi] !== g ? Math.max(hi - 1, 0) : hi, a = at(rows[N[lo]]), b = at(rows[N[hi]]);
  return lo === hi ? a : a * (b / a) ** ((L(g) - L(N[lo])) / (L(N[hi]) - L(N[lo])));
}
/** Published seconds at a full 900 GB/s port, or null where the paper has none. */
export function published(K: any, kind: Kind, size: number, g: number, algo: string): number | null {
  if (kind === "all_reduce") return Math.min(...(algo === "switch" ? K.gb200.in_switch : [algo]).map((n: string) => curve(K, n, size, g))) * 1e-6;
  if (kind === "all_to_all") return Math.min(...K.gb200.unicast.map((n: string) => curve(K, n, size / g, g))) * 1e-6;
  if (kind === "p2p") return K.gb200.one_way_us * 1e-6 + size / K.gb200.port_bytes_per_s;
  return null;
}

/** One collective over g chips of one level (vlsr/rack.py flat). */
export function flat(K: any, kind: Kind, size: number, g: number, lv: Level, algo: string, net?: Net): Part {
  if (g < 2) return { seconds: 0, latency: 0, bandwidth: 0, overlapped: 0, bytes: 0, extrapolated: false };
  const [a0, a1, eta] = terms(K, kind, lv.name); let latency = a0 + a1, bytes = size, rate = lv.rate, grows = false;
  if (kind !== "p2p") {
    latency = a0 + a1 * (g - 1); bytes = ((kind === "all_reduce" ? 2 : 1) * (g - 1) * size) / g; rate = lv.direct ? lv.rate * (g - 1) : lv.rate; grows = true;
    if (algo === "tree" && kind === "all_reduce") latency = a0 + Math.ceil(Math.log2(g)) * a1;
    else if (algo === "switch" && kind !== "all_to_all") { if (lv.direct) throw new Error(`${lv.name}: its switch does not reduce in the network`); latency = a0 + (kind === "all_reduce" ? a1 : a1 / 2); bytes = size; grows = false; }
  }
  const bandwidth = bytes / (eta * rate); let extrapolated = grows && g - 1 > K.measured_peers;
  if (net?.latency === "gb200" && !lv.direct && lv.name !== "scale_out") { const s = published(K, kind, size, g, algo); if (s !== null) { latency = Math.max(s - (bandwidth * lv.rate) / K.gb200.port_bytes_per_s, 0); extrapolated = g > 64; } }
  return { seconds: latency + bandwidth, latency, bandwidth, overlapped: 0, bytes, extrapolated };
}
const plus = (a: Part, b: Part): Part => ({ seconds: a.seconds + b.seconds, latency: a.latency + b.latency, bandwidth: a.bandwidth + b.bandwidth, overlapped: a.overlapped + b.overlapped, bytes: a.bytes + b.bytes, extrapolated: a.extrapolated || b.extrapolated });
const times = (a: Part, k: number): Part => ({ ...a, seconds: a.seconds * k, latency: a.latency * k, bandwidth: a.bandwidth * k, overlapped: a.overlapped * k, bytes: a.bytes * k });

/** A collective over the whole rack, one part per level (vlsr/rack.py _hierarchical). */
export function collective(K: any, kind: Kind, size: number, gpus: number, lv: Level[], algo: string, net?: Net): Part[] {
  const [up, out] = lv; if (!out) return [flat(K, kind, size, gpus, up, algo, net)];
  const d = up.gpus, m = out.gpus;
  if (kind === "all_to_all") {
    const [a0, a1, eta] = terms(K, kind, up.name), i = (size * (d - 1)) / gpus, x = (size * (gpus - d)) / gpus, ti = i / (eta * up.rate), tx = x / (eta * out.rate), li = a0 + a1 * (d - 1), lx = a1 * (gpus - d), hid = Math.min(ti, tx);
    return [{ seconds: li + ti, latency: li, bandwidth: ti, overlapped: ti < tx ? hid : 0, bytes: i, extrapolated: true }, { seconds: lx + tx, latency: lx, bandwidth: tx, overlapped: tx <= ti ? hid : 0, bytes: x, extrapolated: true }];
  }
  if (kind === "p2p") { const c = (m - 1) / gpus; return [times(flat(K, kind, size, 2, up, "ring", net), 1 - c), times(flat(K, kind, size, 2, out, "ring", net), c)]; }
  const inner = algo === "switch" ? "switch" : "ring"; let a = flat(K, kind === "all_gather" ? "all_gather" : "reduce_scatter", size, d, up, inner, net); if (kind === "all_reduce") a = plus(a, flat(K, "all_gather", size, d, up, inner, net));
  return [a, flat(K, kind, size / d, m, out, algo, net)];
}
export const elapsed = (p: Part[]) => p.reduce((s, x) => s + x.seconds - x.overlapped, 0);

/** Why the engine would refuse this split, or null (vlsr/rack.py traffic). */
export function refusal(s: Shape, strategy: Strategy, n: number): string | null {
  if (strategy === "tp") {
    if (n > s.heads) return `${n} chips are more than the model's ${s.heads} attention heads.`;
    if (s.heads % n) return `${s.heads} attention heads cannot be split over ${n} chips.`;
    if (s.kv_heads % n && n % s.kv_heads) return `${s.kv_heads} key and value heads cannot be split over ${n} chips.`;
  }
  if (strategy === "ep") { if (!s.experts) return "This model has no experts to split."; if (n > s.experts) return `${n} chips are more than the model's ${s.experts} experts.`; }
  if (strategy === "pp" && n > s.runs) return `${n} stages are more than the model's ${s.runs} layers.`;
  return null;
}
/** Python's round: halves go to the even number. */
const round = (x: number) => { const f = Math.floor(x), r = x - f; return r > 0.5 || (r === 0.5 && f % 2 === 1) ? f + 1 : f; };

/** Collectives per step: kind, bytes in each chip's buffer, count. `width` is bytes per activation, `grad` the gradient bytes the chips sum. */
export function traffic(s: Shape, strategy: Strategy, n: number, tokens: number, phase: string, width: number, grad = 0): { ops: Array<[Kind, number, number]>; share: number; mult: number; bubble: number } {
  const act = tokens * s.hidden * width, training = phase.startsWith("train"); let ops: Array<[Kind, number, number]> = [], share = 1, mult = n, bubble = 0;
  if (strategy === "tp") { ops = [["all_reduce", act, 2 * s.runs + (training ? 1 : 0)]]; share = 1 / n; mult = 1; }
  else if (strategy === "ep") ops = [["all_to_all", act * s.top_k, 2 * s.moe_runs]];
  else if (strategy === "pp") { const cuts = Array.from({ length: n - 1 }, (_, i) => round(((i + 1) * s.runs) / n)), sent = cuts.length ? cuts.reduce((t, c) => t + s.hop_vectors[c - 1], 0) / cuts.length : 1; ops = [["p2p", act * sent, n]]; if (training) bubble = (n - 1) / n; }
  if (phase === "train_bwd" && n > 1 && grad && (strategy === "dp" || strategy === "ep")) ops.push(["all_reduce", grad, 1]);
  return { ops, share, mult, bubble };
}

/** One step on `n` chips (vlsr/rack.py rack; with latency "gb200", vlsr/arch_scale.py scale). Every installed switch stays on. */
export function rackStep(K: any, s: Shape, one: Chip, n: number, strategy: Strategy, algo: string, net: Net, width: number, grad = 0): RackAnswer {
  const lv = levels(K, net.topology, n, net.port ?? 1), plan = traffic(s, strategy, n, one.tokens, one.phase, width, grad), compute = one.step * plan.share, bubble = plan.bubble * compute;
  let parts = lv.map((): Part => ({ seconds: 0, latency: 0, bandwidth: 0, overlapped: 0, bytes: 0, extrapolated: false }));
  if (n > 1) for (const [kind, size, count] of plan.ops) { const c = collective(K, kind, size, n, lv, algo, net); parts = parts.map((p, i) => plus(p, times(c[i], count))); }
  const comm = elapsed(parts), step = compute + comm + bubble, tokens = one.tokens * plan.mult, energy: Record<string, number> = { "Chips, working": n * one.energy * plan.share, "Chips, waiting": n * one.static_w * (comm + bubble), "Links, moving bits": 0, "Links, idle": 0, Switches: 0, "Network cards": 0 };
  lv.forEach((l, i) => {
    const bits = parts[i].bytes * n * 8, hops = l.name !== "scale_out" || !l.idlePj ? 1 : l.pj / l.idlePj;
    energy["Links, moving bits"] += bits * l.pj * 1e-12; energy["Links, idle"] += Math.max(0, l.idleBits - (bits * hops) / step) * K.lane_idle_fraction * l.idlePj * 1e-12 * step;
    energy.Switches += l.switches * l.switchW * (l.name === "scale_out" ? 1 : (net.switchFactor ?? 1)) * step; energy["Network cards"] += l.nics * l.nicW * step;
  });
  const total = Object.values(energy).reduce((a, b) => a + b, 0), tok = tokens / step;
  return { compute, comm, bubble, step, tokens_per_s: tok, efficiency: (tok * one.step) / (n * one.tokens), share: plan.share, ops: plan.ops, levels: lv, parts, energy, j_per_token: total / tokens, watts: total / step, tok_s_mw: tok / (total / step / 1e6), busy: lv.map((l, i) => parts[i].bytes / (l.rate * (l.direct ? n - 1 : 1) * step)) };
}

/** Chips where the network takes as long as the chip: L (a0 + a1 (N - 1)) = C (r + (1 - r) / N) (vlsr/arch_scale.py crossover). */
export function crossover(C: number, r: number, count: number, fixed: number, perPeer = 0): number | null {
  const a = count * perPeer, b = count * (fixed - perPeer) - r * C, c = -(1 - r) * C;
  if (a === 0) return b > 0 ? -c / b : null;
  return (-b + Math.sqrt(b * b - 4 * a * c)) / (2 * a);
}

/** The chip's own step from the last run, in the form vlsr.rack splits it. A run does not say which model or batch it was for,
 *  so one that arrived under another workload, or has another number of layers, is not used: null until the right one comes. */
const arrived = new WeakMap<PointResult, string>();
export function chipOf(ctx: Ctx, shape?: Shape | null): Chip | null {
  const run = ctx.run, now = JSON.stringify(ctx.workload); if (!run) return null; if (!arrived.has(run)) arrived.set(run, now);
  if (arrived.get(run) !== now || run.phase !== ctx.workload.phase) return null;
  const had = new Set(run.operations.layers.map((l) => l.layer).filter((l) => l >= 0 && l < 10000)).size; if (shape && had && had !== shape.runs && had !== shape.layers) return null;
  const s = run.summary.step_time_s, e = run.background.energy_j;
  return { step: s, tokens: run.tokens_per_step, energy: run.summary.step_energy_j, static_w: typeof e === "number" ? e / s : 0, phase: run.phase };
}

/** The engine's own answer for one rack, asked once for each chip file, workload and rack. */
const asked = new Map<string, { state: "running" | "done"; result: PointResult | null }>();
export function askRack(ctx: Ctx, q: { chips: number; strategy: string; topology: string; algorithm: string }): { state: "running" | "done"; result: PointResult | null } {
  const key = JSON.stringify([ctx.spec, ctx.workload, q]), have = asked.get(key); if (have) return have;
  const row: { state: "running" | "done"; result: PointResult | null } = { state: "running", result: null }; asked.set(key, row);
  ctx.rack(q).then((r) => { if (r.superseded) { asked.delete(key); return; } row.state = "done"; row.result = r; ctx.redraw(); }, () => { asked.delete(key); });
  return row;
}
/** Bytes per activation on the network: int8, fixed by the routed array (vlsr/chipspec/schema.py compute.arrays.format). */
export const WIDTH = 1;

// ---- words
export const si = (x: number, unit: string, digits = 3): string => { if (!isFinite(x)) return "none"; if (x === 0) return `0 ${unit}`; const p: Array<[number, string]> = [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"], [1e-6, "µ"], [1e-9, "n"], [1e-12, "p"]], [k, n] = p.find(([v]) => Math.abs(x) >= v * 0.9995) ?? p[p.length - 1]; return `${Number((x / k).toPrecision(digits)).toLocaleString("en-US", { maximumSignificantDigits: digits })} ${n}${unit}`; };
export const bytesText = (x: number): string => { const u = ["B", "KiB", "MiB", "GiB", "TiB"]; let i = 0; while (x >= 1024 && i < 4) { x /= 1024; i++; } return `${Number(x.toPrecision(4))} ${u[i]}`; };
export const pct = (x: number) => (x === 0 ? "0%" : x < 1e-5 ? "under 0.001%" : `${(100 * x).toFixed(x < 0.001 ? 3 : x < 0.1 ? 1 : 0)}%`);
