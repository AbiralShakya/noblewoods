import { useState, type ReactElement } from "react";
import type { Ctx } from "../types";

/** docs/design/architecture_view.md: the engine's own price for every operation of every kind of layer. */
interface Flow { tensor: string; class: string; bytes: number; format: string; from?: string; to?: string[] }
interface Price { kernels: string[]; shared_by: string[]; time_s: number; waited_on: string; terms_s: Record<string, number>; energy_j: number; energy_by_component_j: Record<string, number> }
export interface PricedOp { name: string; does: string; direction: "forward" | "backward" | "optimizer"; formula?: string | null; kind: string; m: number; k: number; n: number; copies: number; flops: number; format: string; inputs: Flow[]; outputs: Flow[]; price: Price | null; activations_kept: Array<{ tensor: string; bytes: number; until: string }>; activations_released: Array<{ tensor: string; bytes: number }> }
interface LayerKind { mixer: { label: string }; feed_forward: { label: string }; runs: Array<[number, number]>; operations: number[]; time_s: number; energy_j: number; time_s_by_direction: Record<string, number> }
export interface Architecture { phase: string; batch: number; context: number; step_time_s: number; step_energy_j: number; layers: Array<{ layer: number; pass: number; kind: number }>; layer_kinds: LayerKind[]; operations: PricedOp[]; memory: { by_component?: Array<{ name: string; bytes: number; format: string | null; place: string }>; needed_bytes: number; capacity_bytes: number; held_bytes: Record<string, number>; enlarged: boolean; note?: string }; activations_kept_bytes?: number | null }
interface Answer { ok: boolean; reason?: string; architecture?: Architecture }

/** What a kernel can wait for: the words, a colour and the step that explains it. */
const WAITS: Array<[test: RegExp, name: string, color: string, step: string]> = [
  [/^compute:(mxu|sm_tensor|tensor)/, "Matrix units", "var(--s1)", "array"], [/^compute:/, "Vector units", "var(--s4)", "die"], [/^memory:hbm/, "HBM", "var(--s3)", "cells"], [/^memory:/, "SRAM", "var(--s2)", "hierarchy"],
  [/^link:hbm/, "HBM pins and wires", "var(--s5)", "interposer"], [/^(link|logic_ingress|intake):?/, "On-chip bus", "var(--s7)", "wire"],
];
const OTHER: [RegExp, string, string, string] = [/./, "Order and launch", "var(--ink-3)", "token"];
export const waitOf = (b: string) => WAITS.find(([x]) => x.test(b)) ?? OTHER;
const bytes = (v: number) => { const [q, u] = v >= 1e12 ? [1e12, "TB"] : v >= 1e9 ? [1e9, "GB"] : v >= 1e6 ? [1e6, "MB"] : v >= 1e3 ? [1e3, "KB"] : [1, "B"]; return `${v / (q as number) >= 100 ? (v / (q as number)).toFixed(0) : (v / (q as number)).toPrecision(3)} ${u}`; };
const secs = (s: number) => (s >= 1 ? `${s.toPrecision(3)} s` : s >= 1e-3 ? `${(s * 1e3).toPrecision(3)} ms` : `${(s * 1e6).toPrecision(3)} µs`);
const joules = (j: number) => (j >= 1000 ? `${(j / 1000).toPrecision(3)} kJ` : j >= 1 ? `${j.toPrecision(3)} J` : j >= 1e-3 ? `${(j * 1e3).toPrecision(3)} mJ` : `${(j * 1e6).toPrecision(3)} µJ`);
const HELD: Record<string, string> = { weight: "Weights", embedding_table: "Embedding", activation: "Activations", kv_cache: "Key-value cache", recurrent_state: "Recurrent state", gradient: "Gradients", master_weight: "Full-precision weights", optimizer_state: "Optimizer moments" };
const BANDS: Array<[PricedOp["direction"], string]> = [["forward", "Forward"], ["backward", "Backward"], ["optimizer", "Optimizer"]];

export interface Kernel { key: string; ops: PricedOp[]; price: Price }
/** Operations that run as one kernel share its time, so a layer is a list of kernels. */
export function kernelsOf(ops: PricedOp[]): Kernel[] {
  const out = new Map<string, Kernel>();
  for (const o of ops) { if (!o.price) continue; const key = `${o.direction}:${o.price.kernels.join("+")}`, k = out.get(key); if (k) k.ops.push(o); else out.set(key, { key, ops: [o], price: o.price }); }
  return [...out.values()];
}

const kept = new Map<string, Answer>();
type Want = "decode" | "prefill" | "train";

/** The selected layer on a time axis, forward, backward and optimizer, and one operation of it taken apart. */
export function Priced({ ctx, layer }: { ctx: Ctx; layer: number }): ReactElement {
  const [want, setWant] = useState<Want>("decode"), [gpu, setGpu] = useState(""), [busy, setBusy] = useState(false), [pick, setPick] = useState(""), [, turn] = useState(0);
  const w = ctx.workload, body = { model: w.model, phase: want, batch: want === "train" ? 1 : w.batch, context: want === "train" ? Math.min(w.context, 2048) : w.context, architecture: true, ...(gpu ? { chip: gpu, ...(want === "train" ? {} : { formats: gpu === "nvidia_b200" ? "native" : "released", lookup: "host" }) } : {}) };
  const key = JSON.stringify([body, gpu ? "" : ctx.spec]), ans = kept.get(key), a = ans?.ok ? ans.architecture : undefined;
  const go = async () => { setBusy(true); const r = (await ctx.price(body)) as Answer; kept.set(key, r); setBusy(false); turn((n) => n + 1); };
  const kind = a ? a.layer_kinds[a.layers.find((l) => l.layer === layer)?.kind ?? 0] : undefined, ops = a && kind ? kind.operations.map((i) => a.operations[i]) : [], ks = kernelsOf(ops);
  const bands = BANDS.map(([d, name]) => ({ d, name, ks: ks.filter((k) => k.ops[0].direction === d) })).filter((b) => b.ks.length).map((b) => ({ ...b, total: b.ks.reduce((s, k) => s + k.price.time_s, 0) })), span = Math.max(...bands.map((b) => b.total), 1e-30);
  const longest = ks.reduce<Kernel | undefined>((x, k) => (!x || k.price.time_s > x.price.time_s ? k : x), undefined), at = ops.find((o) => o.name === pick) ?? longest?.ops[0], kern = at && ks.find((k) => k.ops.includes(at));
  const tab = (on: boolean) => `px-3 py-1 ${on ? "bg-accent-soft font-medium text-ink" : "text-ink-2"}`, seg = "inline-flex overflow-hidden rounded-[5px] border border-rule-strong text-[12px]", W = 860, x0 = 74, inner = W - x0 - 78;
  const used = [...new Map(ks.map((k) => { const q = waitOf(k.price.waited_on); return [q[1], q]; })).values()], held: Array<{ name: string; bytes: number; format: string | null; place: string }> = !a ? [] : (a.memory.by_component?.length ? [...a.memory.by_component] : Object.entries(a.memory.held_bytes).map(([k, v]) => ({ name: HELD[k] ?? k.replace(/_/g, " "), bytes: v, format: null, place: "chip" }))).filter((x) => x.bytes > a.memory.needed_bytes * 1e-4).sort((p, q) => q.bytes - p.bytes), off = held.filter((x) => x.place !== "chip").reduce((s, x) => s + x.bytes, 0);
  return (
    <figure className="rounded-[6px] border border-rule bg-bg p-3">
      <div className="mb-2 flex flex-wrap items-center gap-3"><h3 className="flex-1 text-[13px] font-medium text-ink">Layer {layer} on the clock</h3>
        <span className={seg}>{([["decode", "Decode"], ["prefill", "Prefill"], ["train", "Training step"]] as Array<[Want, string]>).map(([v, l]) => <button key={v} type="button" aria-pressed={want === v} onClick={() => setWant(v)} className={tab(want === v)}>{l}</button>)}</span>
        <span className={seg}>{([["", "This chip"], ["nvidia_a100_sxm4_80gb", "A100 80 GB"], ["nvidia_b200", "B200"]] as Array<[string, string]>).map(([v, l]) => <button key={l} type="button" aria-pressed={gpu === v} onClick={() => setGpu(v)} className={tab(gpu === v)}>{l}</button>)}</span>
        {!a && <button type="button" disabled={busy} onClick={go} className="rounded-[5px] border border-rule-strong bg-shell px-3 py-1 text-[12px] font-medium text-ink disabled:text-ink-3">{busy ? "Simulating…" : "Simulate"}</button>}</div>
      {!a && <p className="text-[12.5px] leading-[1.5] text-ink-2">{ans && !ans.ok ? `The engine refused: ${ans.reason}` : busy ? "Every operation of every kind of layer is being simulated. This takes 10 to 50 seconds." : want === "train" ? `One sequence of ${body.context.toLocaleString()} tokens: forward, backward and optimizer, every operation with its own time and energy.` : `${body.batch} ${body.batch === 1 ? "user" : "users"}, ${body.context.toLocaleString()} tokens of context. Every operation gets its own time and energy.`}</p>}
      {a && kind && <>
        <p className="mb-2 text-[12px] leading-[1.5] text-ink-2">This layer takes {secs(kind.time_s)} and {joules(kind.energy_j)}. The whole step takes {secs(a.step_time_s)} and {joules(a.step_energy_j)}. Width is time. Colour is what the operation waits for.</p>
        <svg viewBox={`0 0 ${W} ${bands.length * 46 + 26}`} className="block w-full" role="img" aria-label="Time of each kernel in this layer">
          {bands.map((b, r) => { let x = x0; return <g key={b.d}><text x={0} y={r * 46 + 27} fontSize={12} fill="var(--ink)">{b.name}</text>
            {b.ks.map((k) => { const wide = (k.price.time_s / span) * inner, X = x, on = k === kern, [, , color] = waitOf(k.price.waited_on); x += wide; const label = k.ops[0].name.replace(/^opt\.|\.adamw$/g, ""); return <g key={k.key} role="button" tabIndex={0} aria-label={`${k.ops.map((o) => o.name).join(", ")}, ${secs(k.price.time_s)}`} style={{ cursor: "pointer" }} onClick={() => setPick(k.ops[0].name)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setPick(k.ops[0].name)}>
              <title>{`${k.ops.map((o) => o.name).join(" + ")}: ${secs(k.price.time_s)}, waits for ${waitOf(k.price.waited_on)[1].toLowerCase()}`}</title><rect x={X} y={r * 46 + 10} width={Math.max(0.8, wide - 1)} height={28} fill={color} opacity={on ? 1 : 0.62} stroke={on ? "var(--ink)" : "none"} strokeWidth={1.6} />
              {wide > label.length * 6.4 + 10 && <text x={X + 5} y={r * 46 + 28} fontSize={11} fill="#111" pointerEvents="none">{label}</text>}</g>; })}
            <text x={x + 6} y={r * 46 + 28} fontSize={11.5} fill="var(--ink-2)">{secs(b.total)}</text></g>; })}
          {[0, 0.25, 0.5, 0.75, 1].map((f) => <g key={f}><path d={`M${x0 + f * inner} ${bands.length * 46 - 2}v5`} stroke="var(--ink-3)" /><text x={x0 + f * inner} y={bands.length * 46 + 16} fontSize={10.5} textAnchor="middle" fill="var(--ink-3)">{f ? secs(f * span) : "0"}</text></g>)}
        </svg>
        <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-ink-2">{used.map(([, n, c]) => <li key={n} className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-[2px]" style={{ background: c }} />{n}</li>)}</ul>
        {at && kern && <div className="mt-3 grid grid-cols-2 gap-5 border-t border-rule pt-3 @max-[720px]:grid-cols-1">
          <div className="min-w-0"><h4 className="text-[12.5px] font-medium text-ink"><code className="font-mono">{at.name}</code> {at.does}</h4>
            {kern.ops.length > 1 && <p className="mt-1 flex flex-wrap gap-1.5 text-[11.5px]">{kern.ops.map((o) => <button key={o.name} type="button" aria-pressed={o === at} onClick={() => setPick(o.name)} className={`rounded-[4px] border px-1.5 py-0.5 font-mono ${o === at ? "border-accent text-ink" : "border-rule text-ink-2"}`}>{o.name}</button>)}<span className="self-center text-ink-3">run as one kernel</span></p>}
            <pre className="mt-2 overflow-x-auto rounded-[5px] bg-shell p-2 font-mono text-[11.5px] leading-[1.6] text-ink">{at.formula ? `${at.formula}\n` : ""}{at.k ? `${at.copies > 1 ? `${at.copies.toLocaleString()} × ` : ""}(${at.m.toLocaleString()} × ${at.k.toLocaleString()}) times (${at.k.toLocaleString()} × ${at.n.toLocaleString()}), ${at.format}` : at.m * at.n ? `${at.m.toLocaleString()} rows of ${at.n.toLocaleString()}, ${at.format}` : "Only moves data"}</pre>
            <table className="mt-2 w-full text-[11.5px]"><tbody>{[...at.inputs.map((f) => ["Reads", f, f.from ?? ""] as const), ...at.outputs.map((f) => ["Writes", f, (f.to ?? []).slice(0, 2).join(", ")] as const)].map(([l, f, o], i) => <tr key={i} className="text-ink-2"><td className="border-t border-rule py-1 pr-2">{l}</td><td className="border-t border-rule pr-2 font-mono text-ink">{f.tensor}</td><td className="border-t border-rule pr-2 text-right whitespace-nowrap tabular-nums">{bytes(f.bytes)}</td><td className="border-t border-rule text-ink-3">{o && `${l === "Reads" ? "from" : "to"} ${o}`}</td></tr>)}</tbody></table>
            {at.activations_kept.length > 0 && <p className="mt-2 text-[12px] leading-[1.45] text-ink">Must be kept for the backward pass: {at.activations_kept.map((k) => `${k.tensor}, ${bytes(k.bytes)}, until ${k.until}`).join("; ")}.</p>}
            {at.activations_released.length > 0 && <p className="mt-2 text-[12px] leading-[1.45] text-ink">Frees {at.activations_released.map((k) => `${k.tensor}, ${bytes(k.bytes)}`).join("; ")}.</p>}</div>
          <div><p className="mb-1 text-[12px] leading-[1.45] text-ink-2">Lasts {secs(kern.price.time_s)}, uses {joules(kern.price.energy_j)}. Each part of the chip alone would need:</p>
            <table className="w-full text-[12px]"><tbody>{Object.entries(kern.price.terms_s).filter(([, s]) => s > kern.price.time_s * 1e-3).sort((p, q) => q[1] - p[1]).slice(0, 8).map(([b, s]) => { const [, n, c, step] = waitOf(b), own = b === "memory_completion" ? "waiting for the last data" : b.replace(/^.*?:/, "").replace(/_/g, " "); return <tr key={b} className={b === kern.price.waited_on ? "font-medium text-ink" : "text-ink-2"}><td className="border-t border-rule py-1 pr-2">{n}<span className="block text-[10.5px] font-normal text-ink-3">{own}</span></td><td className="w-[34%] border-t border-rule"><i className="block h-2.5 rounded-[2px]" style={{ width: `${Math.min(100, Math.max(1, (100 * s) / kern.price.time_s))}%`, background: c }} /></td><td className="border-t border-rule px-2 text-right whitespace-nowrap tabular-nums">{secs(s)}</td><td className="border-t border-rule text-right">{!gpu && n !== OTHER[1] && <button type="button" className="text-accent underline-offset-2 hover:underline" onClick={() => (window as any).stack?.go(step)}>How</button>}</td></tr>; })}</tbody></table>
            {kern.price.time_s > 1.1 * Math.max(...Object.values(kern.price.terms_s)) && <p className="mt-2 text-[12px] leading-[1.45] text-ink-2">Longer than its slowest part, because the engine does not let all of these overlap here. For a product fused with its activation it runs the arrays' own SRAM traffic after the products, which is probably too cautious.</p>}</div>
        </div>}
        <div className="mt-3 border-t border-rule pt-3"><p className="mb-1.5 text-[12px] leading-[1.5] text-ink-2">Memory: {bytes(a.memory.needed_bytes)} needed, {bytes(a.memory.capacity_bytes)} on the chip.{off > 0 ? ` Another ${bytes(off)} is a lookup table kept in the server's own memory, as vLLM does.` : ""}{a.activations_kept_bytes ? ` The backward pass reads ${bytes(a.activations_kept_bytes)} of kept activations.` : ""}</p>
          {a.memory.enlarged && <p className="mb-2 rounded-[5px] border border-rule-strong bg-shell px-2.5 py-2 text-[12px] leading-[1.45] text-ink">{a.memory.note}</p>}
          <table className="w-full text-[11.5px] text-ink-2"><tbody>{held.map((x) => <tr key={x.name}><td className="w-[170px] border-t border-rule py-1 first-letter:uppercase">{x.name}</td><td className="w-[64px] border-t border-rule font-mono text-[11px] text-ink-3">{x.format ?? ""}</td><td className="border-t border-rule"><i className="block h-2 rounded-[2px]" style={{ width: `${Math.max(0.3, (100 * x.bytes) / held[0].bytes)}%`, background: x.place === "chip" ? "var(--ink-3)" : "var(--s4)" }} /></td><td className="w-[92px] border-t border-rule text-right">{x.place === "chip" ? "" : `${x.place} memory`}</td><td className="w-[80px] border-t border-rule text-right tabular-nums">{bytes(x.bytes)}</td></tr>)}</tbody></table></div>
      </>}
    </figure>
  );
}
