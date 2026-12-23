// @ts-nocheck

/** The boundaries of the chip, in the order a byte meets them: engine name, words, and the step that explains it. */
export const BOUNDS = [
  ["compute:mxu", "Matrix arrays", "array"], ["compute:vpu", "Vector units", "die"], ["memory:local", "SRAM beside the arrays", "hierarchy"],
  ["memory:sram", "Shared SRAM", "hierarchy"], ["link:logic_controller_to_bank", "On-die bus", "lowswing"], ["link:hbm_attachment", "Wires to HBM", "interposer"], ["memory:hbm", "HBM", "cells"],
] as const;
/** The boundary an operation waits on: "compute:vpu:mul" is the vector units. */
export const bound = (name) => BOUNDS.find((b) => String(name).startsWith(b[0])) ?? [String(name), String(name).replace(/^.*:/, "").replace(/_/g, " "), undefined];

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
/** The arrays' peak in each number format a run used. The run reports one, and the total time with every product at its own format's peak; with
 *  attention in one format and products with weights in the other, that total gives the second. */
export function arrayPeaks(unit, attention) {
  const P = unit?.peak_flops_per_s, F = unit?.flops_per_step, t = unit?.time_floor_s; if (!P) return []; if (!F || !t || !attention || Math.abs(F / P / t - 1) < 1e-3) return [{ p: P, of: "" }];
  const near = (q) => q > 0 && [2, .5].some((r) => Math.abs(q / P / r - 1) < .05), weights = (F - attention) / (t - attention / P), other = attention / (t - (F - attention) / P), two = near(weights) ? [P, weights] : near(other) ? [other, P] : null;
  return two ? [{ p: two[0], of: ", attention" }, { p: two[1], of: ", weights" }].sort((a, b) => a.p - b.p) : [{ p: P, of: "" }];
}
