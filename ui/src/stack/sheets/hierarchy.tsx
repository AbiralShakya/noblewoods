import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { Fig, Sheet, T, Table, card } from "./mem";
import { losses, gapOf } from "./cells";
import { chip } from "../scenes/chip";
import { nodeName, nodeOf } from "./kit";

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

/** Runs of this chip, 25 December 2026: Qwen3-8B, decode, 16 users, 4,096 tokens. */
export const LOCAL: Array<{ local: number; shared: number; tok: number; mj: number }> = [{ local: 1, shared: 16, tok: 245.5, mj: 255.0 }, { local: 2, shared: 16, tok: 261.0, mj: 241.2 }, { local: 4, shared: 8, tok: 263.1, mj: 234.8 }];

export function HierarchySheet({ ctx }: { ctx: Ctx; o: Opt }): ReactElement {
  const found = path(ctx), most = found?.filter((l) => l.key !== "cells").reduce((a, l) => ((l.busy ?? 0) > (a.busy ?? 0) ? l : a)), v = found?.map((l) => ({ ...l, color: l === most ? "var(--s2)" : l.key === "cells" ? "var(--s1)" : "var(--s7)" })); if (!v) return <Sheet><div className={card}><p className="text-[12px] text-ink-2">Waiting for the engine.</p></div></Sheet>;
  const f = (k: string) => v.find((l) => l.key === k)!, peak = f("cells").bw, pins = ctx.run!.boundaries.find((b) => b.name === "hbm")!.bandwidth_bytes_per_s!, sram = f("sram").cap + f("local").cap, bal = (b: number, p: number) => (b / p).toPrecision(2);
  return (
    <Sheet>
      <Fig title="Where data waits and what joins the places" caption={`Orange is the path that works longest. Bus thickness is bandwidth on one linear scale. Weights go from HBM straight into the arrays; activations live in shared SRAM, partial sums and tiles in local SRAM. Each SRAM port serves one access an array clock at the slow corner${chip(ctx).hz ? `, ${N(chip(ctx).hz! / 1e6)} MHz` : ""}.`}><Blocks ctx={ctx} v={v} /></Fig>
      <Fig title="How long each part works in one step" caption="Bars are the engine's own busy times and they overlap in time. No single bar fills the step: different layers wait for different parts."><Busy ctx={ctx} v={v} /></Fig>
      <Fig title="What more local SRAM buys" caption="Recorded runs of nw45_vlsr_realistic with Qwen3-8B, 16 users, 4,096 tokens. 4 MiB fits the die only with 8 MiB shared. Attention works in blocks of keys that fit, so HBM is read once at every size. Past 2 MiB the port, not the capacity, sets the speed.">
        <Table head={["At the arrays", "Shared", "Speed", "Energy per token"]} own={[1]} rows={LOCAL.map((r) => [`${r.local} MiB`, `${r.shared} MiB`, `${r.tok.toFixed(0)} tok/s`, `${r.mj.toFixed(0)} mJ`])} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">Balance: bytes a second for each operation a second</h3>
        <Table head={["", "Peak, 8 bit", "HBM", "Bytes per op", "On-die SRAM"]} own={[0]} rows={[[`This chip, ${nodeName(ctx)}`, `${N(peak / 1e12, 1)} TOPS`, `${N(pins / 1e12, 2)} TB/s`, bal(pins, peak), bytes(sram)], ["Google TPU7x (Ironwood), 2025", "4,614 TFLOPS", "7.38 TB/s", bal(7.38e12, 4614e12), ""], ["NVIDIA H100 SXM, 2022", "1,979 TOPS", "3.35 TB/s", bal(3.35e12, 1979e12), "50 MB L2"], ["NVIDIA A100 80 GB, 2020", "624 TOPS", "2.04 TB/s", bal(2.039e12, 624e12), "40 MB L2"]]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">{`Two HBM4 stacks give this chip ${N(pins / peak / (7.38 / 4614))} times the bytes per operation of TPU7x.${nodeOf(ctx) === "45" ? " A 45 nm die cannot hold the arrays, wires and SRAM ports to use them." : ""}`}</p></section>
    </Sheet>
  );
}
