import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { Axes, Fig, Sheet, T, Table, card, line, scales, type Axis } from "./mem";
import { losses, gapOf } from "./cells";

const W = 600, N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const bytes = (b: number) => { const u = ["B", "KiB", "MiB", "GiB"]; let i = 0; while (b >= 1024 && i < 3) { b /= 1024; i++; } return `${N(b, b < 10 && b % 1 ? 1 : 0)} ${u[i]}`; };
export interface Lev { key: string; name: string; role: string; cap: number; bw: number; /** seconds the engine has it busy */ busy: number | null; moved: number | null; pj: number | null; color: string }

/** Every place data waits or crosses, from HBM to the cells, in this run. */
export function path(ctx: Ctx): Lev[] | null {
  const r = ctx.run; if (!r) return null; const b = (n: string) => r.boundaries.find((x) => x.name === n && x.present), cap = (n: string) => r.levels.find((x) => x.name === n)?.capacity_bytes ?? 0, mxu = r.compute.find((c) => c.unit === "mxu"), count = Number(ctx.get("compute.arrays.count", 8)) || 8, out: Lev[] = [];
  const add = (key: string, n: string, name: string, role: string, c: number, color: string, scale = 1) => { const x = b(n); if (x?.bandwidth_bytes_per_s) out.push({ key, name, role, cap: c, bw: x.bandwidth_bytes_per_s * scale, busy: x.actual_time_s, moved: x.bytes_per_step, pj: x.energy_per_bit_j ? x.energy_per_bit_j * 1e12 : null, color }); };
  add("hbm", "hbm", "HBM4", "delivered", cap("hbm"), "var(--s7)", losses(ctx, gapOf(ctx), 0, 128).got); add("bus", "logic_controller_to_bank", "Bus across the die", "wires", 0, "var(--s5)"); add("stacked", "stacked", "Stacked SRAM", "bonded die", cap("stacked"), "var(--s4)");
  add("sram", "sram", "Shared SRAM", "activations", cap("sram"), "var(--s6)"); add("local", "local", "Local SRAM", "partial sums, tiles", cap("local"), "var(--s3)");
  if (mxu?.peak_flops_per_s) out.push({ key: "cells", name: "Array cells", role: "one weight, one activation", cap: 64 * 64 * count, bw: mxu.peak_flops_per_s, busy: mxu.actual_time_s, moved: mxu.flops_per_step, pj: null, color: "var(--s1)" });
  return out;
}

/** The path as blocks joined by buses whose width is their bandwidth, on one linear scale. */
function Blocks({ ctx, v }: { ctx: Ctx; v: Lev[] }) {
  const f = (k: string) => v.find((l) => l.key === k), hbm = f("hbm")!, bus = f("bus")!, sram = f("sram")!, local = f("local")!, cells = f("cells")!, k = 40 / 4.096e12, H = 246, tok = ctx.run!.tokens_per_step, th = (b: number) => Math.max(1.4, b * k), gb = (l: Lev) => `${N((l.moved ?? 0) / tok / 1e9, 2)} GB`;
  const box = (x: number, y: number, w: number, h: number, a: string, b: string, c: string, col: string) => <g><rect x={x} y={y} width={w} height={h} fill={col} fillOpacity={0.16} stroke="var(--ink)" strokeWidth={1} /><T x={x + w / 2} y={y + h / 2 - (c ? 10 : 4)} at="middle" fill="var(--ink)" bold>{a}</T><T x={x + w / 2} y={y + h / 2 + (c ? 5 : 11)} at="middle" size={10.5}>{b}</T>{c && <T x={x + w / 2} y={y + h / 2 + 19} at="middle" size={10.5}>{c}</T>}</g>;
  const pipe = (x1: number, x2: number, y: number, l: Lev) => <rect x={x1} y={y - th(l.bw) / 2} width={x2 - x1} height={th(l.bw)} fill={l.color} fillOpacity={0.75} />, yM = 78, lab = (x: number, y: number, l: Lev, at: "start" | "middle" = "middle") => <><T x={x} y={y} at={at} size={10.5} fill="var(--ink)">{`${N(l.bw / 1e12, 2)} TB/s`}</T><T x={x} y={y + 13} at={at} size={10}>{`${gb(l)}/token`}</T><T x={x} y={y + 25} at={at} size={10}>{l.pj ? `${l.pj.toFixed(2)} pJ/bit` : ""}</T></>;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Block diagram of the memory path with bandwidths">
      {pipe(92, 186, yM, hbm)}{lab(139, yM + 40, hbm)}{box(2, 36, 90, 84, "HBM4", bytes(hbm.cap), `${ctx.get("memory.hbm.stacks", 2)} stacks`, hbm.color)}
      {box(186, 46, 74, 64, "Controllers", "64 channels", "", "var(--ink-3)")}{pipe(260, 420, yM, bus)}{lab(340, yM + 20, bus)}<T x={340} y={yM - 12} at="middle" size={10.5}>bus across the die</T>
      {box(420, 30, 178, 96, `${ctx.get("compute.arrays.count", 8)} matrix arrays`, `${N(cells.cap)} cells`, `need ${N(cells.bw / 1e12, 1)} TB/s at peak`, cells.color)}
      <rect x={458 - th(sram.bw) / 2} y={126} width={th(sram.bw)} height={52} fill={sram.color} fillOpacity={0.75} /><rect x={560 - th(local.bw) / 2} y={126} width={th(local.bw)} height={52} fill={local.color} fillOpacity={0.75} />
      {box(420, 178, 84, 62, "Shared", `${bytes(sram.cap)}`, "SRAM", sram.color)}{box(518, 178, 80, 62, "Local", `${bytes(local.cap)}`, "SRAM", local.color)}<T x={450} y={143} at="end" size={10.5} fill="var(--ink)" halo>{`${N(sram.bw / 1e12, 2)} TB/s`}</T><T x={450} y={156} at="end" size={10} halo>{`${gb(sram)}/token`}</T><T x={450} y={168} at="end" size={10} halo>{`${sram.pj?.toFixed(2)} pJ/bit`}</T><T x={552} y={143} at="end" size={10.5} fill="var(--ink)" halo>{`${N(local.bw / 1e12, 2)} TB/s`}</T><T x={552} y={156} at="end" size={10} halo>{`${gb(local)}/tok`}</T><T x={552} y={168} at="end" size={10} halo>{`${local.pj?.toFixed(2)} pJ/bit`}</T>
      <g transform="translate(2 206)"><rect width={26} height={th(1e12)} fill="var(--ink-3)" /><T x={34} y={9} size={10.5}>bus thickness: 1 TB/s, linear</T></g>
    </svg>
  );
}

/** Time each part needs for this step by itself, against the step. */
function Busy({ ctx, v }: { ctx: Ctx; v: Lev[] }) {
  const step = ctx.run!.summary.step_time_s, x0 = 132, w = W - x0 - 70, X = (s: number) => x0 + (s / step) * w, rows = [...v], H = rows.length * 26 + 44;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Busy time of each level in one step">
      {[0, 0.25, 0.5, 0.75, 1].map((f) => <g key={f}><path d={`M${X(f * step)} 6V${rows.length * 26 + 8}`} stroke={f === 1 ? "var(--ink)" : "var(--rule)"} /><T x={X(f * step)} y={rows.length * 26 + 22} at="middle" size={10.5} fill="var(--ink-3)">{f ? N(f * step * 1000, 1) : "0 ms"}</T></g>)}
      {rows.map((l, i) => <g key={l.key}><T x={x0 - 8} y={i * 26 + 24} at="end" fill="var(--ink)">{l.name}</T><rect x={x0} y={i * 26 + 12} width={Math.max(1, X(l.busy ?? 0) - x0)} height={17} fill={l.color} fillOpacity={0.7} /><T x={X(l.busy ?? 0) + 6} y={i * 26 + 24.5} size={10.5} halo>{`${N((l.busy ?? 0) * 1000, 1)} ms, ${N((100 * (l.busy ?? 0)) / step)}%`}</T></g>)}
      <T x={x0 + w / 2} y={rows.length * 26 + 38} at="middle">{`Time in one decode step, ms. The step ends at ${N(step * 1000, 1)}`}</T>
    </svg>
  );
}

/** HBM bytes and speed against local SRAM, from runs of this chip. */
export const LOCAL: Array<{ local: number; shared: number; tok: number; mj: number; gb: number; used: number }> = [
  { local: 1, shared: 16, tok: 158.6, mj: 426.6, gb: 46.2, used: 807.4 }, { local: 2, shared: 16, tok: 230.7, mj: 287.2, gb: 26.9, used: 819.7 }, { local: 4, shared: 8, tok: 260.6, mj: 228.8, gb: 17.3, used: 746.1 }];
function Capacity({ ctx }: { ctx: Ctx }) {
  const A = { x: 50, y: 14, w: 226, h: 138 }, B = { x: 356, y: 14, w: 234, h: 138 }, X: Axis = { a: 0.8, b: 5, log: true, ticks: [[1, "1"], [2, "2"], [4, "4"]], title: "Local SRAM, MiB" }, Y: Axis = { a: 0, b: 50, ticks: [[0, "0"], [10, "10"], [20, "20"], [30, "30"], [40, "40"], [50, "50"]], title: "HBM bytes a step, GB" }, Z: Axis = { a: 0, b: 300, ticks: [[0, "0"], [100, "100"], [200, "200"], [300, "300"]], title: "tok/s" }, a = scales(A, X, Y), b = scales(B, X, Z), now = (ctx.run?.levels.find((l) => l.name === "local")?.capacity_bytes ?? 0) / 2 ** 20, gb = (ctx.run?.boundaries.find((x) => x.name === "hbm")?.bytes_per_step ?? 0) / 1e9, tok = ctx.run?.summary.tokens_per_s ?? 0;
  return <svg viewBox={`0 0 ${W} 192`} className="block w-full" role="img" aria-label="HBM traffic and speed against local SRAM"><Axes b={A} X={X} Y={Y} /><Axes b={B} X={X} Y={Z} /><path d={`M${A.x} ${a.py(17.3)}H${A.x + A.w}`} stroke="var(--ink-3)" strokeDasharray="4 3" /><T x={A.x + 6} y={a.py(17.3) + 13} size={10.5} halo>weights and KV, read once: 17.3 GB</T>
    <path d={line(LOCAL.map((r) => [a.px(r.local), a.py(r.gb)]))} stroke="var(--s7)" strokeWidth={2} fill="none" /><path d={line(LOCAL.map((r) => [b.px(r.local), b.py(r.tok)]))} stroke="var(--s1)" strokeWidth={2} fill="none" />{LOCAL.map((r) => <g key={r.local}><circle cx={a.px(r.local)} cy={a.py(r.gb)} r={3} fill="var(--s7)" /><circle cx={b.px(r.local)} cy={b.py(r.tok)} r={3} fill="var(--s1)" /><T x={b.px(r.local)} y={b.py(r.tok) + 16} at="middle" size={10.5} fill="var(--ink)" halo>{N(r.mj)}</T></g>)}<T x={B.x + 8} y={B.y + B.h - 8} size={10.5}>labels: mJ per token</T>
    {now >= 0.8 && now <= 5 && <><circle cx={a.px(now)} cy={a.py(gb)} r={6} fill="none" stroke="var(--ink)" strokeWidth={1.6} /><circle cx={b.px(now)} cy={b.py(tok)} r={6} fill="none" stroke="var(--ink)" strokeWidth={1.6} /></>}</svg>;
}

export function HierarchySheet({ ctx }: { ctx: Ctx; o: Opt }): ReactElement {
  const v = path(ctx); if (!v) return <Sheet lead="Bandwidths and bytes come from the first run."><div className={card}><p className="text-[12px] text-ink-2">Waiting for the engine.</p></div></Sheet>;
  const f = (k: string) => v.find((l) => l.key === k)!, S = ctx.run!.summary, top = f("hbm").bw, peak = f("cells").bw, pins = ctx.run!.boundaries.find((b) => b.name === "hbm")!.bandwidth_bytes_per_s!, sram = f("sram").cap + f("local").cap, bal = (b: number, p: number) => (b / p).toPrecision(2);
  return (
    <Sheet lead={`Bandwidth falls towards the arrays: ${N(top / 1e12, 2)} TB/s from HBM, ${N(f("bus").bw / 1e12, 2)} on the bus, ${N(f("sram").bw / 1e12, 2)} from shared SRAM and ${N(f("local").bw / 1e12, 2)} from local SRAM. The arrays are busy ${N((100 * (f("cells").busy ?? 0)) / S.step_time_s)}% of the step and local SRAM ${N((100 * (f("local").busy ?? 0)) / S.step_time_s)}%, HBM ${N((100 * (f("hbm").busy ?? 0)) / S.step_time_s)}%.`}>
      <Fig title="Where data waits and what joins the places" caption="Bus thickness is bandwidth on one linear scale. Weights go from HBM straight into the arrays; activations live in shared SRAM, partial sums and tiles in local SRAM. Each SRAM port serves one access an array clock at the slow corner, 166 MHz."><Blocks ctx={ctx} v={v} /></Fig>
      <Fig title="How long each part works in one step" caption="Bars are the engine's own busy times and they overlap in time. No single bar fills the step: different layers wait for the arrays, for local SRAM or for shared SRAM."><Busy ctx={ctx} v={v} /></Fig>
      <Fig title="Local SRAM decides how often HBM is read again" caption="Runs of this chip at 1 and 2 MiB with 16 MiB shared, and at 4 MiB with 8 MiB shared, which is the pair that fits the die. With 2 MiB the attention tiles do not fit and the key-value cache is read more than once. The ring is this run."><Capacity ctx={ctx} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">Balance: bytes a second for each operation a second</h3>
        <Table head={["", "Peak, 8 bit", "HBM", "Bytes per op", "On-die SRAM"]} own={[0]} rows={[["This chip, 45 nm", `${N(peak / 1e12, 1)} TOPS`, `${N(pins / 1e12, 2)} TB/s`, bal(pins, peak), bytes(sram)], ["Google TPU7x (Ironwood), 2025", "4,614 TFLOPS", "7.38 TB/s", bal(7.38e12, 4614e12), ""], ["NVIDIA H100 SXM, 2022", "1,979 TOPS", "3.35 TB/s", bal(3.35e12, 1979e12), "50 MB L2"], ["NVIDIA A100 80 GB, 2020", "624 TOPS", "2.04 TB/s", bal(2.039e12, 624e12), "40 MB L2"]]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">{`Two HBM4 stacks give this chip ${N(pins / peak / (7.38 / 4614))} times the bytes per operation of TPU7x. A 45 nm die cannot hold the arrays, wires and SRAM ports to use them.`}</p></section>
    </Sheet>
  );
}
