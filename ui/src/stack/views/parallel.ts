import { createElement } from "react";
import type { Control, StackView } from "../types";
import { ALGOS, MODES, NAMES, NETS, ParallelSheet, SAYS, full, price, s3, setup, shapeOf, simulated } from "../sheets/parallel";
import { bytesText, chipOf, crossover, pct, terms } from "../scenes/scale";

const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "parallel", order: 95, title: "Splitting a model", about: "One layer cut over many chips: what each chip holds, when it works, and when it waits for the network.",
  options: { mode: "tp", n: 8, cut: 4, topology: "nvl72", algo: "switch", latency: "a100" },
  sheet: (ctx, o) => createElement(ParallelSheet, { ctx, o }),
  controls: (ctx, o, set) => {
    const q = setup(ctx, o), sizes = [2, 4, 8, 16, 32, 64, 72, 144];
    return [pick("Split", MODES, q.mode, (mode) => set({ mode })), pick("Chips", sizes.map((n) => [n, String(n)]), q.n, (n) => set({ n: Number(n) })), ...(q.mode.endsWith("_tp") ? [pick("Chips in a group", sizes.filter((c) => c < q.n && q.n % c === 0).map((c) => [c, String(c)]), q.cut, (cut) => set({ cut: Number(cut) }))] : []),
      pick("Network", NETS, q.topology, (topology) => set({ topology, ...(topology === "nv4_a100" && q.n > 4 ? { n: 4 } : {}) })), pick("All-reduce", ALGOS.filter(([a]) => a !== "switch" || q.topology !== "nv4_a100"), q.algo, (algo) => set({ algo })), pick("Latency", [["a100", "Fitted on A100s (engine)"], ["gb200", "Published for GB200"]], q.latency, (latency) => set({ latency }))];
  },
  facts: (ctx, o) => {
    const { q, ask, r, waiting } = full(ctx, o), one = chipOf(ctx, shapeOf(ctx)), K = ctx.all.collectives, notes = [SAYS[q.mode]], pub = ctx.data?.published ?? [], art = `State of the art. ${pub.map((p: any) => `${p.what}: ${p.value}`).join(". ")}.`, sources = [...pub.map((p: any) => `${p.what}: ${p.source}. ${p.url}`), "Time and bytes: vlsr/rack.py on this chip's own run", "Simulated shares: vlsr/arch_scale.py, docs/results/arch_scale.md", "How the cuts are taught: J. Austin et al., How to Scale Your Model, 2025, jax-ml.github.io/scaling-book"];
    if (!q.shape) return { warning: "This model's shape is not in the page's data, so its split is not priced.", notes: [...notes, art], sources };
    if (q.refused) return { warning: `Refused: ${q.refused}`, notes: [...notes, art], sources };
    if (!one || !r) return { notes: ["Waiting for this chip's own run.", ...notes, art], sources };
    const rows: Array<[string, string]> = [["One chip's step", s3(one.step)], ["Each chip works", s3(r.compute)], ["Network", s3(r.comm)], ...(r.bubble ? [["Fill and drain", s3(r.bubble)] as [string, string]] : []), [`Step on ${q.n} chips`, s3(r.step)], ["Speed", `${Math.round(r.tokens_per_s).toLocaleString("en-US")} tok/s`], ["Efficiency", pct(r.efficiency)]];
    for (const [kind, size, count] of r.ops) if (q.n > 1) rows.push([`${count} × ${NAMES[kind]}`, `${bytesText(size)} each`]); rows.push(["Each chip sends", bytesText(r.bytes)]);
    const equations: string[] = [], main = r.ops[0], rep = q.mode === "tp" ? ctx.data.repeated?.[ctx.workload.model] : null;
    if (q.mode === "tp" && q.latency === "a100") {
      const [a0, a1] = terms(K, "all_reduce"), L = main[2]; equations.push(q.algo === "switch" ? "T(N) = C / N + L (a0 + a1 + bytes / ηB)" : q.algo === "tree" ? "T(N) = C / N + L (a0 + a1 log2 N + bytes / ηB)" : "T(N) = C / N + L (a0 + a1 (N-1) + bytes / ηB)", `C ${s3(one.step)}, L ${L}, a0 ${(a0 * 1e6).toFixed(2)} µs, a1 ${(a1 * 1e6).toFixed(2)} µs`);
      if (q.algo !== "tree") {
        const ring = q.algo === "ring", at = (x: number) => crossover(one.step, x, L, ring ? a0 : a0 + a1, ring ? a1 : 0), n0 = at(0);
        if (ring) equations.push(`N* = sqrt(C / (L a1)) = ${Math.sqrt(one.step / (L * a1)).toFixed(1)}`); else equations.push(`N* = C / (L (a0 + a1)) = ${(n0 ?? 0).toFixed(1)}`);
        rows.push(["Network takes over at", n0 ? `${n0.toFixed(1)} chips` : "never"]);
        if (rep) { const n1 = at(rep.r); rows.push([`With ${pct(rep.r)} of work repeated`, n1 ? `${n1.toFixed(1)} chips` : "never"]); notes.push(`With repeated work r, L (a0 + a1 (N - 1)) = C (r + (1 - r) / N)${ring ? "" : ", where a switch that adds has no N - 1 term"}. r is from simulating one of ${rep.ranks} chips on the reference chip, not this one.`); }
      }
    }
    if (!equations.length && q.latency === "a100") equations.push(...({ ep: ["T(N) = C + L (a0 + a1 (N-1) + bytes / ηB)", "tokens grow N times"], pp: ["T(N) = C + N (a0 + a1 + bytes / ηB)", "N batches at once, tokens grow N times"], dp: [waiting || r.grad ? "T(N) = C + one all-reduce of the gradients" : "T(N) = C", "tokens grow N times"] } as Record<string, string[]>)[q.mode] ?? []);
    const answer = ask?.result; if (answer?.ok && answer.rack) { const e = Number(answer.rack.rack.step_s), mine = q.latency === "a100" ? r.step : (price(ctx, { ...q, latency: "a100" }, q.n, q.cut, r.grad)?.step ?? NaN), off = mine / e - 1; rows.push(["Engine's rack run", `${s3(e)}${Math.abs(off) < 1e-6 ? ", the same" : `, ${(100 * off).toFixed(1)}% apart`}`]); } else if (ask) rows.push(["Engine's rack run", ask.state === "running" ? "running" : "failed, see below"]);
    if (answer && !answer.ok) notes.push(`The engine's own rack run stopped: ${answer.reason}. The numbers here use the same formulas on this chip's run.`);
    if (waiting) notes.push("The gradient bytes come from the engine's rack run. Until it answers, their all-reduce is missing from the time.");
    if (q.mode.endsWith("_tp")) notes.push("The engine prices one kind of cut at a time. This pair is put together here from its two formulas.");
    const sims = simulated(ctx, q).filter((x: any) => x.gpus === q.n);
    if (q.mode === "tp") notes.push(`This split is ideal: the chip's work is divided evenly${q.shape.kv_heads < q.cut ? `, although ${q.shape.kv_heads} key and value heads cannot be, so chips hold copies` : ""}. Simulating each chip's real share gives less. For Qwen4 on 16 chips it is 22 to 25%, against 59% for the ideal split.`);
    if (q.mode === "ep") notes.push("This keeps the whole one-chip step on every chip. Really a chip reads only its own experts, so expert parallel can beat 100%.");
    if (sims.length) { const e = sims.map((x: any) => 100 * x.scaling_efficiency); rows.push(["Simulated share", `${Math.round(Math.min(...e))} to ${Math.round(Math.max(...e))}%`]); notes.push("Simulated share: each chip's real work, on an earlier version of the 45 nm chip whose own step was 22 ms, at batch 16 and 4,096 tokens, with the switch adding. The low end uses A100 latency and the high end GB200's."); }
    if (q.latency === "gb200") notes.push("Published latency was measured on GB200 with its own software. It has no all-to-all, so that one is an assumption.");
    else if (q.n > 4 && main) notes.push("The latency was fitted on 2 and 4 chips and carried to more.");
    if (q.model.note) notes.push(q.model.note); notes.push(art);
    return { rows, equations: equations.length ? equations : undefined, notes, sources };
  },
};
