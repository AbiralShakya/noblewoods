import type { ReactElement } from "react";
import type { Ctx, Opt, OpRow } from "../types";

type Row = [flops: number | number[], m: number | number[], n: number | number[], k: number | number[], copies: number | number[], weights: number];
interface Kind { mixer: { family: string; label: string; rows: Array<[string, string | number]>; heads?: number; kv?: number }; mlp: { kind: string; label: string; rows: Array<[string, string | number]>; experts?: number; top?: number }; decode: Record<string, Row> }
interface Model { name: string; label: string; lab: string; kind: string; d: number; vocab: number; tied: boolean; streams: { n: number; label: string }; passes: number; types: Kind[]; layers: number[]; head: { decode: Record<string, Row> }; params_b: number; active_params_b: number; saved?: { layers: number[][]; rest: number[] } }

/** Where an operation sits in its half of a layer: 0 before the block, 1 to 4 along it. */
const PLACE: Array<[RegExp, number, string]> = [
  [/_hc\.mix_down$/, 0, "Mix streams, down"], [/_hc\.mix_up$/, 0, "Mix streams, up"], [/_hc\.inject_w$/, 0, "Stream weights"], [/_hc\.proj$/, 0, "Stream weights"],
  [/^in_proj_qkv$/, 1, "Query, key, value"], [/^in_proj_z$/, 1, "Output gate"], [/^in_proj_ab$/, 1, "Decay and step size"], [/^forget_a$/, 1, "Forget gate, down"], [/^forget_b$/, 2, "Forget gate, up"], [/^beta_proj$/, 1, "Step size"],
  [/^q_a_proj$/, 1, "Query, down"], [/^q_b_proj$/, 2, "Query, up"], [/^kv_a_proj$/, 1, "Latent key, value"], [/^q_absorb$/, 2, "Query to latent"], [/^v_absorb$/, 4, "Value from latent"],
  [/^q_proj$/, 1, "Query"], [/^k_proj$/, 1, "Key"], [/^v_proj$/, 1, "Value"], [/^kv_proj$/, 1, "Key and value"], [/^rel_proj$/, 1, "Relative position"], [/conv_proj$/, 1, "Short convolution"], [/^compressor_proj$/, 1, "Compress context"],
  [/^indexer_scores$/, 2, "Score every token"], [/^indexer_q_proj$/, 1, "Index query"], [/^indexer_k_proj$/, 1, "Index key"], [/^indexer_weights$/, 1, "Index head weights"], [/^indexer_pool$/, 1, "Index pooling"], [/^indexer_/, 1, "Index projection"], [/^attention$/, 3, "Attention"], [/^(gate_proj|gate_a)$/, 1, "Output gate"], [/^gate_b$/, 2, "Output gate, up"],
  [/^(o_proj|out_proj)$/, 5, "Output"], [/^o_a_proj$/, 4, "Output, down"], [/^o_b_proj$/, 5, "Output, up"], [/^ssm_in_proj$/, 1, "Input"], [/^ssm_out_proj$/, 5, "Output"],
  [/^router$/, 1, "Router"], [/^latent_down$/, 2, "Into expert width"], [/^experts\.gate_up$/, 3, "Experts, up"], [/^experts\.down$/, 4, "Experts, down"], [/^latent_up$/, 5, "Back to model width"], [/^moe\.shared\.gate_up$/, 3, "Shared, up"], [/^moe\.shared\.down$/, 4, "Shared, down"], [/^shared_gate$/, 1, "Shared gate"],
  [/^mlp\.gate_up$/, 2, "Up"], [/^mlp\.down$/, 4, "Down"], [/loop\./, 0, "Loop gate"], [/^ple\./, 0, "Per-layer embedding"],
];
const FFN = /^(router|latent_|experts\.|moe\.|shared_gate|mlp)/;
const FAMILY: Record<string, string> = { recurrent: "var(--s3)", attention: "var(--s1)", latent: "var(--s7)", sparse: "var(--s2)", none: "var(--ink-3)" };
const one = (v: number | number[], i: number) => (Array.isArray(v) ? v[Math.min(i, v.length - 1)] : v);
const si = (v: number, u: string) => { const s: Array<[number, string]> = [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"]], q = s.find(([x]) => v >= x), y = q ? v / q[0] : v; return `${y >= 100 ? y.toFixed(0) : y >= 10 ? y.toFixed(1) : y.toFixed(y >= 1 || !y ? 2 : 3).replace(/\.?0+$/, "")} ${q ? q[1] : ""}${u}`; };
const secs = (s: number) => (s >= 1e-3 ? `${(s * 1e3).toPrecision(3)} ms` : s >= 1e-6 ? `${(s * 1e6).toPrecision(3)} µs` : `${(s * 1e9).toPrecision(3)} ns`);

interface Op { id: string; label: string; place: number; ffn: boolean; flops: number; m: number; out: number; inn: number; copies: number; weights: boolean; params: number; run?: OpRow }
/** The operations of one kind of layer at a context length, with the engine's times when this model has been run. */
function operations(t: Kind, at: number, run: OpRow[] | null, residual: string): Op[] {
  const ops = Object.entries(t.decode).map(([raw, r]): Op => {
    const id = raw.replace(/^p#\./, ""), hit = PLACE.find(([x]) => x.test(id)), past = id === "attention" && (t.mixer.family === "recurrent" || t.mixer.family === "none"), inn = one(r[3], at), out = one(r[2], at), copies = one(r[4], at);
    return { id: raw, label: past ? residual === "Attention residuals" ? "From earlier layers" : "State" : hit?.[2] ?? id.replace(/[._]/g, " "), place: past ? 0 : hit?.[1] ?? 2, ffn: FFN.test(id) || id.startsWith("mlp_hc"), flops: one(r[0], at), m: one(r[1], at), out, inn, copies, weights: !!r[5] && !(id === "attention" && !past), params: r[5] && id !== "attention" ? inn * out * copies : 0, run: run?.find((x) => x.name === raw) };
  });
  if (t.mixer.family === "recurrent") ops.push({ id: "state", label: "Update the state", place: 3, ffn: false, flops: 0, m: 0, out: 0, inn: 0, copies: 1, weights: false, params: 0, run: run?.find((x) => /state|ssm_scan|recur/.test(x.name)) });
  return ops;
}

/** The chip's boundaries from far to near, with the step that explains each. */
const LEVELS: Array<[string, string, string]> = [["memory:hbm", "HBM", "cells"], ["link:hbm_attachment", "Wires in the package", "interposer"], ["link:logic_controller_to_bank", "Bus across the die", "wire"], ["memory:sram", "Shared SRAM", "hierarchy"], ["memory:local", "SRAM beside the arrays", "hierarchy"], ["compute:mxu", "Matrix arrays", "array"], ["compute:vpu", "Vector units", "die"]];
const bound = (b: string) => LEVELS.find(([k]) => b.startsWith(k) || k.startsWith(b))?.[1] ?? b.replace(/^.*:/, "").replace(/_/g, " ");

function Block({ ops, title, sub, y, back, sel, pick, tint }: { ops: Op[]; title: string; sub: string; y: number; back: boolean; sel: string; pick: (id: string) => void; tint: string }) {
  const cols = [...new Set(ops.map((o) => o.place))].sort((a, b) => a - b).map((p) => ops.filter((o) => o.place === p)), bw = 124, bh = 46, gx = Math.min(34, (640 - cols.length * bw) / Math.max(1, cols.length - 1)), tall = Math.max(...cols.map((c) => c.length), 1), H = 40 + tall * (bh + 10), x0 = 96, mid = y + 32 + (tall * (bh + 10)) / 2;
  const box = (c: number, i: number, n: number) => ({ x: x0 + c * (bw + gx), y: mid - (n * (bh + 10)) / 2 + i * (bh + 10) + 5 });
  const end = x0 + (cols.length - 1) * (bw + gx) + bw;
  return { H, el: (
    <g key={title}>
      <rect x={x0 - 14} y={y + 4} width={end - x0 + 28} height={H - 6} rx={6} fill={tint} opacity={0.06} /><rect x={x0 - 14} y={y + 4} width={end - x0 + 28} height={H - 6} rx={6} fill="none" stroke={tint} opacity={0.55} />
      <text x={x0 - 4} y={y + 22} fontSize={12.5} fontWeight={600} fill="var(--ink)">{title}<tspan fontWeight={400} fill="var(--ink-3)">{`  ${sub}`}</tspan></text>
      <path d={`M40 ${mid}H${x0 - 14}`} stroke="var(--ink-2)" strokeWidth={1.4} markerEnd={back ? undefined : "url(#ah)"} markerStart={back ? "url(#ah)" : undefined} />
      <path d={`M${end + 14} ${mid}h16V${y + H + 8}H48`} fill="none" stroke="var(--ink-2)" strokeWidth={1.4} markerEnd={back ? undefined : "url(#ah)"} markerStart={back ? "url(#ah)" : undefined} />
      {cols.slice(1).map((c, k) => { const X = x0 + (k + 1) * (bw + gx), a = cols[k]; return a.flatMap((p, i) => c.map((q, j) => { const s = box(k, i, a.length), e = box(k + 1, j, c.length); return <path key={`${p.id}${q.id}`} d={`M${s.x + bw} ${s.y + bh / 2}C${X - gx / 2} ${s.y + bh / 2} ${X - gx / 2} ${e.y + bh / 2} ${X} ${e.y + bh / 2}`} fill="none" stroke="var(--rule-strong)" strokeWidth={1.2} />; })); })}
      {cols.flatMap((c, k) => c.map((o, i) => { const p = box(k, i, c.length), on = o.id === sel; return (
        <g key={o.id} role="button" tabIndex={0} aria-label={o.label} style={{ cursor: "pointer" }} onClick={() => pick(o.id)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && pick(o.id)}>
          <rect x={p.x} y={p.y} width={bw} height={bh} rx={4} fill="var(--bg)" stroke={on ? "var(--accent)" : "var(--ink-3)"} strokeWidth={on ? 2.2 : 1} />
          <text x={p.x + 8} y={p.y + 17} fontSize={11.5} fontWeight={500} fill="var(--ink)">{o.label}</text>
          <text x={p.x + 8} y={p.y + 33} fontSize={10.5} fill="var(--ink-3)" fontFamily="JetBrains Mono, monospace">{o.id === "state" ? "vector units" : o.weights ? `${o.inn.toLocaleString()} → ${o.out.toLocaleString()}${o.copies > 1 ? ` ×${o.copies}` : ""}` : `${si(o.flops, "FLOP")}`}</text>
        </g>); }))}
    </g>) };
}

const eqs = (o: Op, back: boolean): string[] => {
  const T = "T";
  if (o.id === "state") return back ? ["The state carries a gradient too. It runs through the tokens from last to first,", "and needs every state of the forward pass, or the inputs to rebuild it."] : ["M ← α M + η k (v − α Mᵀk)ᵀ,   o = Mᵀ q", "The same cost for every token, however long the context."];
  if (!o.weights) return back ? ["dV = Aᵀ dO,   dS = (dO Vᵀ) ∘ softmax′(S),   dQ = dS K,   dK = dSᵀ Q", "Needs Q, K and V kept from the forward pass."] : ["S = Q Kᵀ,   A = softmax(S),   O = A V"];
  return back ? [`dX = dY Wᵀ      ${T} × ${o.out.toLocaleString()}  times  ${o.out.toLocaleString()} × ${o.inn.toLocaleString()}`, `dW = Xᵀ dY      ${o.inn.toLocaleString()} × ${T}  times  ${T} × ${o.out.toLocaleString()}`, `Needs X, ${o.inn.toLocaleString()} numbers a token, kept from the forward pass.`] : [`Y = X W         ${T} × ${o.inn.toLocaleString()}  times  ${o.inn.toLocaleString()} × ${o.out.toLocaleString()}`];
};

/** The model as it is: every layer, the operations of one layer with their shapes, forward or backward, and one operation followed down to the wire. */
export function ArchitectureSheet({ ctx, o, set }: { ctx: Ctx; o: Opt; set: (p: Opt) => void }): ReactElement {
  const D = ctx.all.model, m: Model | undefined = D?.models?.[ctx.workload.model]; if (!m) return <p className="p-4 text-[13px] text-ink-2">This model's layers are not in the table yet. Choose a bundled model.</p>;
  const lengths: number[] = D.lengths, at = Math.max(0, lengths.findIndex((x) => x >= ctx.workload.context)), n = m.layers.length, L = Math.min(n - 1, Number(o.layer)), t = m.types[m.layers[L]], back = !!o.back;
  const run = ctx.run && ctx.run.request?.model === ctx.workload.model && ctx.run.phase === "decode" ? ctx.run : null, ops = operations(t, at, run?.operations.by_name ?? null, m.streams.label), mix = ops.filter((x) => !x.ffn), ffn = ops.filter((x) => x.ffn), sel = ops.find((x) => x.id === o.op) ?? ops.find((x) => x.id === "attention" && x.place === 3) ?? ops.find((x) => x.id === "state") ?? ops[0];
  const kinds = new Map<string, { n: number; family: string }>(); for (const k of m.layers) { const f = m.types[k].mixer; kinds.set(f.label, { n: (kinds.get(f.label)?.n ?? 0) + 1, family: f.family }); }
  const moe = m.layers.filter((k) => m.types[k].mlp.kind === "moe").length, facts = (r: Array<[string, string | number]>) => r.filter(([, v]) => v !== "no").map(([k, v]) => v === "yes" ? k.toLowerCase() : `${typeof v === "number" ? v.toLocaleString() : v} ${v === 1 ? k.toLowerCase().replace(/s$/, "") : k.toLowerCase()}`).join(", ");
  const blocks: ReactElement[] = []; let y = 34; const pick = (id: string) => set({ op: id }), adds: number[] = [];
  if (mix.length) { const b = Block({ ops: mix, title: t.mixer.label, sub: facts(t.mixer.rows.slice(0, 3)), y, back, sel: sel?.id, pick, tint: FAMILY[t.mixer.family] }); blocks.push(b.el); y += b.H + 8; adds.push(y); y += 22; }
  if (ffn.length) { const b = Block({ ops: ffn, title: t.mlp.label, sub: facts(t.mlp.rows.slice(0, 4)), y, back, sel: sel?.id, pick, tint: "var(--s4)" }); blocks.push(b.el); y += b.H + 8; adds.push(y); y += 22; }
  const rowH = Math.max(3.2, Math.min(15, 430 / n)), stackH = n * rowH, per = ops.reduce((s, x) => s + x.flops, 0), layerParams = ops.reduce((s, x) => s + (x.id.includes("experts") && t.mlp.experts && t.mlp.top ? (x.params * t.mlp.experts) / t.mlp.top : x.params), 0), r = sel?.run, terms = r?.terms_s ?? {}, most = Math.max(...LEVELS.map(([k]) => terms[k] ?? 0), 1e-30), count = r?.count ?? 1, card = "rounded-[6px] border border-rule bg-bg p-3";
  const waits = LEVELS.map(([k, name, step]) => ({ k, name, step, s: (terms[k] ?? 0) / count })), top = waits.reduce((a, b) => (b.s > a.s ? b : a), waits[0]);
  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[12.5px] text-ink-2"><b className="text-[15px] font-semibold text-ink">{m.label}</b><span>{m.params_b >= 1000 ? `${(m.params_b / 1000).toFixed(2)} trillion` : `${m.params_b.toFixed(m.params_b < 10 ? 2 : 0)} billion`} parameters, {m.active_params_b >= m.params_b * 0.99 ? "all" : `${m.active_params_b.toFixed(1)} billion`} used per token</span><span>{n} layers{m.passes > 1 ? `, run ${m.passes} times` : ""}</span><span>width {m.d.toLocaleString()}</span><span>{m.streams.label}{m.streams.n > 1 ? `, ${m.streams.n} streams` : ""}</span></div>
      <div className="grid grid-cols-[178px_minmax(0,1fr)] gap-3">
        <figure className={card}>
          <h3 className="mb-2 text-[12px] font-medium text-ink">Every layer, in order</h3>
          <svg viewBox={`0 0 150 ${stackH + 44}`} className="block w-full" role="img" aria-label={`${n} layers`}>
            <text x={0} y={11} fontSize={10.5} fill="var(--ink-3)">embedding</text>
            {m.layers.map((k, i) => { const x = m.types[k]; return <g key={i} role="button" aria-label={`Layer ${i}, ${x.mixer.label}`} style={{ cursor: "pointer" }} onClick={() => set({ layer: i, op: "" })}><title>{`Layer ${i}: ${x.mixer.label}, ${x.mlp.label.toLowerCase()}`}</title><rect x={26} y={17 + i * rowH} width={74} height={Math.max(1.6, rowH - 1.2)} fill={FAMILY[x.mixer.family]} opacity={i === L ? 1 : 0.42} /><rect x={102} y={17 + i * rowH} width={x.mlp.kind === "moe" ? 26 : x.mlp.kind === "none" ? 0 : 12} height={Math.max(1.6, rowH - 1.2)} fill="var(--s4)" opacity={i === L ? 1 : 0.42} /></g>; })}
            <path d={`M20 ${17 + L * rowH + rowH / 2}l-6 -4v8z`} fill="var(--accent)" /><text x={11} y={17 + L * rowH + rowH / 2 + 3.5} textAnchor="end" fontSize={10} fill="var(--accent)">{L}</text>
            <text x={0} y={stackH + 31} fontSize={10.5} fill="var(--ink-3)">{`norm, head × ${m.vocab.toLocaleString()}`}</text>
          </svg>
          <ul className="mt-2 flex flex-col gap-1 text-[11px] leading-[1.3] text-ink-2">{[...kinds].map(([k, v]) => <li key={k} className="flex gap-1.5"><i className="mt-[3px] h-2 w-2 shrink-0 rounded-[1px]" style={{ background: FAMILY[v.family] }} />{v.n} {k}</li>)}<li className="flex gap-1.5"><i className="mt-[3px] h-2 w-2 shrink-0 rounded-[1px]" style={{ background: "var(--s4)" }} />{moe ? `${moe} with experts${n - moe ? `, ${n - moe} without` : ""}` : "Feed-forward"}</li></ul>
        </figure>
        <figure className={`${card} min-w-0`}>
          <div className="mb-1 flex flex-wrap items-center gap-3"><h3 className="flex-1 text-[12px] font-medium text-ink">Layer {L}{back ? ", backward" : ", forward"}</h3>
            <span className="inline-flex overflow-hidden rounded-[5px] border border-rule-strong text-[12px]">{[["Forward", false], ["Backward", true]].map(([l, v]) => <button key={String(l)} type="button" aria-pressed={back === v} onClick={() => set({ back: v })} className={`px-3 py-1 ${back === v ? "bg-accent-soft font-medium text-ink" : "text-ink-2"}`}>{l as string}</button>)}</span></div>
          <svg viewBox={`0 0 860 ${y + 14}`} className="block w-full" role="img" aria-label={`Operations of layer ${L}`}>
            <defs><marker id="ah" viewBox="0 0 8 8" refX={7} refY={4} markerWidth={7} markerHeight={7} orient="auto-start-reverse"><path d="M0 0L8 4L0 8z" fill="var(--ink-2)" /></marker></defs>
            <path d={`M40 14V${y + 4}`} stroke="var(--ink)" strokeWidth={2.4} markerEnd={back ? undefined : "url(#ah)"} markerStart={back ? "url(#ah)" : undefined} /><text x={48} y={14} fontSize={11} fill="var(--ink-3)">{back ? `gradient of the residual stream, ${m.d.toLocaleString()} wide` : `residual stream, ${m.d.toLocaleString()} wide${m.streams.n > 1 ? ` × ${m.streams.n}` : ""}`}</text>
            {blocks}{adds.map((a) => <g key={a}><circle cx={40} cy={a} r={8} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.4} /><path d={`M36 ${a}h8M40 ${a - 4}v8`} stroke="var(--ink)" strokeWidth={1.4} /></g>)}
          </svg>
          <figcaption className="mt-1 text-[11.5px] leading-[1.45] text-ink-3">{back ? "Gradients flow the other way. Every product with weights becomes two: one for the layer below, one for its own weights." : "Select any operation. Numbers under a name are its input and output width."} This layer holds {layerParams >= 1e9 ? `${(layerParams / 1e9).toFixed(1)} billion` : `${(layerParams / 1e6).toFixed(0)} million`} parameters and does {si(per * (back ? 2 : 1), "FLOP")} of matrix products per token{back ? " going backward" : ""}.</figcaption>
        </figure>
      </div>
      {sel && <figure className={card}>
        <h3 className="mb-2 text-[13px] font-medium text-ink">{sel.label}, layer {L}: from the model to the wire</h3>
        <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] gap-5 @max-[720px]:grid-cols-1">
          <div><pre className="overflow-x-auto rounded-[5px] bg-shell p-2.5 font-mono text-[11.5px] leading-[1.6] text-ink">{eqs(sel, back).join("\n")}</pre>
            <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-[12px]">{([sel.weights && ["Weights it uses per token", sel.params >= 1e6 ? `${(sel.params / 1e6).toPrecision(3)} million` : Math.round(sel.params).toLocaleString()], sel.id.includes("experts") && t.mlp.experts && ["Experts used", `${t.mlp.top} of ${t.mlp.experts}`], sel.flops && [`Matrix products per token${back ? ", backward" : ""}`, si(sel.flops * (back ? 2 : 1), "FLOP")], back && sel.weights && ["Kept from the forward pass, per token", si(sel.inn * 2, "B in bf16")], !back && r && ["Time in one step, one layer", secs(r.time_s / count)], !back && r && ["Energy in one step, one layer", `${((r.energy_j / count) * 1e3).toPrecision(3)} mJ`], !back && r && ["Read from HBM", si(r.hbm_bytes / count, "B")]].filter(Boolean) as Array<[string, string]>).map(([k, v]) => <div key={k} className="contents"><dt className="text-ink-2">{k}</dt><dd className="num text-right text-ink">{v}</dd></div>)}</dl></div>
          <div>{r && !back ? <><p className="mb-2 text-[12px] text-ink-2">How long each part of the chip needs for this operation. It lasts as long as the slowest, <b className="font-medium text-ink">{top.name}</b>, while the others wait.</p>
            <table className="w-full text-[12px]"><tbody>{waits.filter((w) => w.s > 0).map((w) => <tr key={w.k} className={w === top ? "font-medium text-ink" : "text-ink-2"}><td className="border-t border-rule py-1 pr-2">{w.name}</td><td className="w-[38%] border-t border-rule"><i className="block h-2.5 rounded-[2px]" style={{ width: `${Math.max(1, (100 * w.s * count) / most)}%`, background: w === top ? "var(--s2)" : "var(--s1)", opacity: w === top ? 1 : 0.55 }} /></td><td className="num border-t border-rule px-2 text-right">{secs(w.s)}</td><td className="border-t border-rule text-right"><button type="button" className="text-accent hover:underline" onClick={() => (window as any).stack?.go(w.step)}>Open</button></td></tr>)}</tbody></table></>
            : <p className="text-[12.5px] leading-[1.5] text-ink-2">{back ? "Times for the backward pass of a single operation are not in the engine's answer yet. The step \"Model on the chip\" shows a whole training step for the smaller models." : run ? "The engine folds this operation into a neighbouring kernel, so it has no time of its own." : ctx.run ? "No times yet. This model is still running, or it does not fit on one of these chips. Large models are being added." : "Waiting for the first run."}</p>}</div>
        </div></figure>}
    </div>
  );
}
export { bound };
