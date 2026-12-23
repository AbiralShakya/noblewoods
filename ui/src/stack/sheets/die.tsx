import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { chip } from "../scenes/chip";
import { busy, plan, powers, type Kind, type Plan } from "../scenes/floorplan";
import { Dim, Ext, Fig, Hatch, Sheet, T, Table, bw, card, tb } from "./mem";

const W = 600, N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }), KINDS: Kind[] = ["bf16", "int8", "local", "vpu", "sram", "ctrl"];
const NAME: Record<Kind, string> = { bf16: "bf16 arrays", int8: "int8 arrays", local: "Local SRAM", vpu: "Vector units", sram: "Shared SRAM", ctrl: "HBM controllers, bus" }, SHORT: Record<Kind, string> = { bf16: "bf16", int8: "int8", local: "local", vpu: "vector", sram: "shared SRAM", ctrl: "HBM controllers and bus drivers" };
const FILL: Record<Kind, string> = { bf16: "var(--s1)", int8: "var(--s7)", local: "var(--s3)", vpu: "var(--s4)", sram: "var(--s6)", ctrl: "var(--s2)" };
const M8 = 0.8, M10 = 1.6;                                                       // µm, NanGate45 track pitch

const both = (ctx: Ctx) => ctx.get<string>("accuracy.bus_cross_section", "m8") === "m8_m10";
/** The bus and the die edge it must cross, in this run. */
export function edge(ctx: Ctx) {
  const p = plan(ctx), c = chip(ctx), b = bw(ctx, "logic_controller_to_bank"), pins = bw(ctx, "hbm_attachment"), h = ctx.run?.boundaries.find((x) => x.name === "hbm"); if (!p || !c.hz || !b || !pins) return null;
  const clock = c.hz * Number(ctx.get("floorplan.bus_clock_ratio", 1)), wires = Math.round((b * 8) / clock), side = p.side, stacks = Object.values(ctx.run!.geometry.dies.find((x) => x.role === "logic")!.sides).flat().filter(Array.isArray).length, dens = (ctx.run!.geometry.links.hbm_rdl?.gbps_per_mm as number | undefined) ?? null;
  const got = h?.time_floor_s && h.actual_time_s ? (pins * h.time_floor_s) / h.actual_time_s : pins, two = both(ctx), track = (n: number) => n / (1 / M8 + (two ? 1 / M10 : 0)) / 1000;   // mm of edge, every layer used over the same length
  return { p, side, clock, wires, bus: b, pins, got, stacks, dens, phy: dens ? (ctx.data.hbm_gbps * stacks) / dens : null, usable: ctx.data.edge_usable * side, share: ctx.data.bus.share as number, taken: track(wires), need: track((got * 8) / clock), needWires: (got * 8) / clock, layers: two ? "M8, M10" : "M8" };
}
const areaOf = (p: Plan): Record<Kind, number> => { const a = p.blocks; return { bf16: a.mxu * (1 - a.int8Share), int8: a.mxu * a.int8Share, local: a.local, vpu: a.vpu, sram: a.sram, ctrl: a.ctrl }; };

function Floorplan({ ctx, p, o }: { ctx: Ctx; p: Plan; o: Opt }) {
  const k = 11.6, S = p.side * k, ox = 34, oy = 22 + 11 * k + 0.6 * k, cx = ox + S / 2, cy = oy + S / 2, H = oy + S + 48, logic = ctx.run!.geometry.dies.find((x) => x.role === "logic")!, north = (logic.sides.north ?? []).filter((x): x is [number, number] => Array.isArray(x)), w = powers(ctx, ctx.all.heat?.hbm_standby_w ?? 0), b = p.blocks, A = areaOf(p), on = busy(ctx);
  const dens: Record<Kind, number> = { bf16: w.mxu / b.mxu, int8: w.mxu / b.mxu, local: w.local / b.local, vpu: w.vpu / b.vpu, sram: w.sram / b.sram, ctrl: w.ctrl / b.ctrl }, over = w.rest / b.die, first = p.rects.filter((r) => r.array === 0 || r.array === -1), tile = p.tiles[0], hx = (i: number) => cx + (i - (north.length - 1) / 2) * Math.max(S / Math.max(north.length, 2), 14.4 * k) - 7.1 * k, val = (q: Kind) => (o.show === "power" ? `${N(1000 * (dens[q] + over), 0)}` : o.show === "busy" ? `${N(100 * on[q], 0)}%` : N(A[q], 0)), unit = o.show === "power" ? "mW/mm²" : o.show === "busy" ? "busy" : "mm²", most = Math.max(...KINDS.map((q) => (o.show === "power" ? dens[q] : on[q])));
  const op = (q: Kind) => (o.show === "area" ? 0.3 : 0.08 + (0.72 * (o.show === "power" ? dens[q] : on[q])) / most);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Floorplan of the logic die, to scale">
      {north.map((q, i) => <g key={i}><rect x={hx(i)} y={22} width={q[0] * k} height={q[1] * k} fill="none" stroke="var(--ink-2)" strokeDasharray="6 3" /><T x={hx(i) + (q[0] * k) / 2} y={22 + 5.2 * k} at="middle" fill="var(--ink)">{`HBM4 stack ${i + 1}`}</T><T x={hx(i) + (q[0] * k) / 2} y={22 + 5.2 * k + 14} at="middle" size={10.5}>{`${q[0]} × ${q[1]} mm`}</T>{!i && <Dim x1={hx(i)} x2={hx(i) + q[0] * k} y1={14} y2={14} label="14.2 mm" off={3} />}</g>)}
      <rect x={ox} y={oy} width={S} height={S} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.4} />
      {p.rects.map((r, i) => <rect key={i} x={cx + r.x * k + 0.4} y={cy + r.y * k + 0.4} width={Math.max(0.5, r.w * k - 0.8)} height={Math.max(0.5, r.h * k - 0.8)} fill={o.show === "area" ? FILL[r.key] : "var(--s2)"} fillOpacity={op(r.key)} stroke="var(--ink-3)" strokeWidth={0.6} />)}
      {first.map((r) => { const x = cx + (r.x + r.w / 2) * k, y = cy + (r.y + r.h / 2) * k, wide = r.w * k > (r.key === "ctrl" ? 100 : SHORT[r.key].length * 6 + 4); return wide && r.h * k > 11 ? <T key={r.key} x={x} y={y + 3.6} at="middle" size={10.5} fill="var(--ink)" halo>{SHORT[r.key]}</T> : null; })}
      <Ext d={`M${ox} ${oy + S}v26M${ox + S} ${oy + S}v26`} /><Dim x1={ox} x2={ox + S} y1={oy + S + 20} y2={oy + S + 20} label={`${p.side.toFixed(1)} mm`} off={-14} /><Dim x1={ox - 14} x2={ox - 14} y1={oy} y2={oy + S} label="" /><T x={ox - 20} y={cy} at="middle" size={10.5} fill="var(--ink)" turn>{`${p.side.toFixed(1)} mm`}</T>
      <path d={`M${ox} ${oy + S + 38}h${5 * k}m0 -3v6m${-5 * k} -6v6`} stroke="var(--ink)" fill="none" /><T x={ox + 5 * k + 6} y={oy + S + 42} size={10.5}>5 mm</T>
      <g transform={`translate(${ox + S + 26} ${oy + 8})`}><T x={0} y={0} fill="var(--ink)" bold>{o.show === "area" ? "Area, mm²" : o.show === "power" ? "Power density, mW/mm²" : "Time busy"}</T>
        {KINDS.map((q, i) => <g key={q} transform={`translate(0 ${20 + i * 34})`}><rect y={-9} width={10} height={10} fill={o.show === "area" ? FILL[q] : "var(--s2)"} fillOpacity={op(q)} stroke="var(--ink-3)" strokeWidth={0.6} /><T x={16} y={0}>{NAME[q]}</T><T x={196} y={0} at="end" fill="var(--ink)">{val(q)}</T><rect y={6} width={(196 * A[q]) / b.die} height={5} fill={o.show === "area" ? FILL[q] : "var(--ink-3)"} opacity={0.75} /></g>)}
        <g transform="translate(0 226)"><path d="M0 -12H196" stroke="var(--rule-strong)" /><T x={0} y={4}>Used</T><T x={196} y={4} at="end" fill="var(--ink)">{`${N(b.used)} of ${N(b.die)} mm²`}</T><T x={0} y={20}>Fill</T><T x={196} y={20} at="end" fill="var(--ink)">{`${N((100 * b.used) / b.die, 1)}%`}</T><T x={0} y={36}>{`Tile, one of ${p.tiles.length}`}</T><T x={196} y={36} at="end" fill="var(--ink)">{`${tile.w.toFixed(1)} × ${tile.h.toFixed(1)} mm`}</T></g><T x={0} y={288} size={10} fill="var(--ink-3)">{`Bars: share of the die. ${unit === "mm²" ? "" : unit}`}</T></g>
    </svg>
  );
}

/** The side of the die that faces HBM, spent four times over: outlines, package wires, and on-die tracks as built and as needed. */
function Beach({ ctx }: { ctx: Ctx }) {
  const e = edge(ctx)!, x0 = 146, max = Math.max(e.side * 1.75, e.need * 1.25), k = (W - x0 - 16) / max, X = (mm: number) => x0 + mm * k, rows: Array<{ t: string; s: string; used: number; cap: number; note: string; over?: number }> = [
    { t: "HBM outlines", s: `${e.stacks} × 14.2 mm`, used: e.stacks * 14.2, cap: e.side, note: `${N(e.stacks * 14.2, 1)} of ${N(e.side, 1)} mm` },
    ...(e.phy ? [{ t: "Package wires", s: `${N(e.dens! / 1000, 2)} Tb/s per mm`, used: e.phy, cap: e.usable, note: `${N(e.phy, 1)} of ${N(e.usable, 1)} mm usable` }] : []),
    { t: "Bus tracks, built", s: `${N(e.wires)} on ${e.layers}`, used: e.taken, cap: e.share * e.side, note: `${N(e.taken, 1)} of ${N(e.share * e.side, 1)} mm, ${tb(e.bus)}` },
    { t: "Bus tracks, to match HBM", s: `${N(e.needWires)} for ${tb(e.got)}`, used: e.need, cap: e.share * e.side, note: `${N(e.need, 1)} mm` }], H = 58 + rows.length * 40 + 18;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="The die edge as a budget"><defs><Hatch id="short" color="var(--danger)" /></defs>
      <rect x={X(0)} y={24} width={e.side * k} height={12} fill="var(--ink)" opacity={0.16} stroke="var(--ink)" /><T x={X(0) - 8} y={34} at="end" fill="var(--ink)">North side</T><Dim x1={X(0)} x2={X(e.side)} y1={16} y2={16} label={`${N(e.side, 1)} mm of die edge`} off={4} />
      <path d={`M${X(e.side)} 24V${H - 26}`} stroke="var(--ink)" strokeWidth={1.2} />
      {rows.map((r, i) => { const y = 54 + i * 40, fit = Math.min(r.used, r.cap); return <g key={r.t}><T x={X(0) - 8} y={y + 8} at="end" fill="var(--ink)">{r.t}</T><T x={X(0) - 8} y={y + 20} at="end" size={9.5} fill="var(--ink-3)">{r.s}</T><rect x={X(0)} y={y} width={r.cap * k} height={18} fill="none" stroke="var(--rule-strong)" /><rect x={X(0)} y={y} width={fit * k} height={18} fill="var(--s1)" opacity={0.75} />{r.used > r.cap + 0.01 && <rect x={X(r.cap)} y={y} width={(r.used - r.cap) * k} height={18} fill="url(#short)" stroke="var(--danger)" />}<path d={`M${X(r.cap)} ${y - 4}v26`} stroke="var(--ink)" strokeDasharray="3 2" />
        <T x={X(Math.max(r.used, e.side)) + 6} y={y + 13} size={10.5} fill={r.used > r.cap + 0.01 ? "var(--danger)" : "var(--ink)"} halo>{r.note}</T></g>; })}
      <path d={`M${X(0)} ${H - 24}H${X(max)}`} stroke="var(--ink-3)" />{Array.from({ length: Math.floor(max / 10) + 1 }, (_, i) => <g key={i}><path d={`M${X(i * 10)} ${H - 24}v4`} stroke="var(--ink-3)" /><T x={X(i * 10)} y={H - 8} at="middle" size={10.5} fill="var(--ink-3)">{i ? `${i * 10}` : "0 mm"}</T></g>)}
    </svg>
  );
}

/** Shares of die area, published dies beside this one. */
function Split({ p }: { p: Plan }) {
  const a = p.blocks, x0 = 176, w = W - x0 - 60, d = a.die, rows: Array<[string, string, Array<[string, number, string]>]> = [
    ["This chip, 45 nm", `${N(d)} mm²`, [["arrays", a.mxu / d, "var(--s1)"], ["SRAM", (a.local + a.sram) / d, "var(--s6)"], ["vector", a.vpu / d, "var(--s4)"], ["HBM", a.ctrl / d, "var(--s2)"]]],
    ["Google TPU v1, 28 nm, 2015", "≤ 331 mm²", [["arrays", 0.30, "var(--s1)"], ["buffers", 0.37, "var(--s6)"], ["I/O", 0.10, "var(--s2)"]]],
    ["Google TPU v4i, 7 nm, 2020", "< 400 mm²", [["shared SRAM", 0.28, "var(--s6)"]]]];
  return <svg viewBox={`0 0 ${W} ${rows.length * 34 + 26}`} className="block w-full" role="img" aria-label="Die area shares">{rows.map(([n, s, q], i) => { let at = 0; const y = i * 34 + 4; return <g key={n}><T x={0} y={y + 14} fill="var(--ink)" bold={!i}>{n}</T><rect x={x0} y={y} width={w} height={20} fill="none" stroke="var(--rule-strong)" />{q.map(([l, v, c]) => { const x = x0 + at * w; at += v; return <g key={l}><rect x={x} y={y} width={v * w} height={20} fill={c} opacity={0.6} stroke="var(--bg)" />{v * w > l.length * 6 + 26 && <T x={x + (v * w) / 2} y={y + 14} at="middle" size={10.5} fill="var(--ink)">{`${l} ${N(100 * v)}%`}</T>}</g>; })}<T x={W} y={y + 14} at="end" size={10.5}>{s}</T></g>; })}<T x={x0} y={rows.length * 34 + 18} size={10.5} fill="var(--ink-3)">Share of the die. Blank: not published, or empty here.</T></svg>;
}

export function DieSheet({ ctx, o }: { ctx: Ctx; o: Opt }): ReactElement {
  const p = plan(ctx), e = edge(ctx); if (!p || !e) return <Sheet lead="Block areas come from the first run."><div className={card}><p className="text-[12px] text-ink-2">Waiting for the engine.</p></div></Sheet>;
  const c = chip(ctx), peak = ctx.run!.compute.find((x) => x.unit === "mxu")?.peak_flops_per_s ?? 0, S = ctx.run!.summary, used = (n: string) => ctx.run!.boundaries.find((b) => b.name === n)?.actual_time_s ?? 0;
  return (
    <Sheet lead={`The die is ${N((100 * p.blocks.used) / p.blocks.die)}% full. HBM outlines fill ${N((100 * e.stacks * 14.2) / e.side)}% of one side, and the ${N(100 * e.share)}% of metal ${both(ctx) ? "8 and 10" : "8"} the bus may use across that side holds ${N(e.wires)} wires, ${tb(e.bus)}, or ${N((100 * e.bus) / e.got)}% of what HBM delivers. The bus is busy ${N((100 * used("logic_controller_to_bank")) / S.step_time_s)}% of the step.`}>
      <Fig title="Logic die and its HBM, to one scale" caption={`Block areas are the engine's. Their placement is drawn, not routed: ${p.tiles.length} equal tiles below the controllers, each with one matrix array of ${c.shape.join(" × ")} cells, its vector banks and its SRAM. Array area includes the flip-flop buffer that puts HBM's replies back in order, about 9.4 mm² for each stack.`}><Floorplan ctx={ctx} p={p} o={o} /></Fig>
      <Fig title="The side that faces HBM, as a budget" caption="Each bar is millimetres of the same edge. Dashed marks are what each use may take: 70% for package I/O, half of each metal layer for the bus. The last bar is the edge the bus would need to carry everything HBM delivers at this bus clock."><Beach ctx={ctx} /></Fig>
      <Fig title="Where the area goes" caption="TPU v1 also spends 2% on control; its remaining area is not labelled in the paper. The arrays here take more than half the die because a 45 nm bf16 multiply-add is large, and the SRAM comes from an open compiler with about a third of a foundry macro's density."><Split p={p} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">What the die gives the model</h3><Table head={["", "Value", "Per mm² or mm"]} rows={[["Peak, int8", `${N(peak / 1e12, 1)} TOPS`, `${N(peak / 1e9 / p.blocks.die, 1)} GOPS/mm²`], ["On-die SRAM", `${N(ctx.run!.levels.filter((l) => l.name === "local" || l.name === "sram").reduce((s, l) => s + (l.capacity_bytes ?? 0), 0) / 2 ** 20)} MiB`, `${N((p.blocks.local + p.blocks.sram), 0)} mm²`], ["Bus across the edge", tb(e.bus), `${N((e.bus * 8) / 1e12 / e.side, 2)} Tb/s per mm`], ["HBM pins", tb(e.pins), e.dens ? `${N(e.dens / 1000, 2)} Tb/s per mm of PHY` : ""], ["Bus busy", `${N((100 * used("logic_controller_to_bank")) / S.step_time_s)}% of the step`, `${N(S.tokens_per_s, 1)} tok/s`]]} /></section>
    </Sheet>
  );
}
