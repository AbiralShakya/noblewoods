import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { energyAt, leakOf, supplyRows } from "../scenes/gating";
import { Axes, BG, Box, Cap, Gnd, INK, INK2, INK3, Lead, Ln, Mos, Pair, Plate, type Pt, Sheet, T, Table, Vdd, curve, lin, log, n0, s3 } from "./circuitkit";

export const FLAVOURS: Record<number, Array<[string, string]>> = { 45: [["VTL", "Low threshold (this chip)"], ["VTG", "Standard threshold"], ["VTH", "High threshold"]], 7: [["slvt", "Super low threshold"], ["lvt", "Low threshold"], ["rvt", "Regular (this chip's cells)"], ["sram", "Memory, highest"]] };
/** The options with a threshold the process has. */
export const fit = (o: Opt): Opt => (FLAVOURS[Number(o.node)].some(([f]) => f === o.flavour) ? o : { ...o, flavour: Number(o.node) === 45 ? "VTL" : "rvt" });
const amps = (x: number) => (x >= 1e-3 ? `${s3(x * 1e3)} mA` : x >= 1e-6 ? `${s3(x * 1e6)} µA` : x >= 1e-9 ? `${s3(x * 1e9)} nA` : `${s3(x * 1e12)} pA`), HUES = ["var(--s2)", "var(--s1)", "var(--s3)", "var(--s7)"];
export const offOf = (d: any, node: number, f: string, temp: number) => { const k = leakOf(d, node, f, temp); return k.channel + k.gate_off + k.body; };
export const wakeOf = (d: any, temp: number) => d.wake.find((x: any) => x.temp === (temp > 56 ? 85 : 27));
/** mV of gate voltage per tenfold of current, read below threshold. */
export function swing(d: any, node: number, f: string, temp: number) { const c = d.idvg.find((x: any) => x.node === node && x.flavour === f && x.temp === temp), i = c.vg.findIndex((v: number) => v >= (node === 45 ? 0.1 : 0.12)); return (1000 * (c.vg[i + 1] - c.vg[i - 1])) / (c.log_i[i + 1] - c.log_i[i - 1]); }
/** The run's background power, and what one mode of idle arrays costs. */
export function idle(ctx: Ctx) { const r = ctx.run, w = r?.background.by_component_w as Record<string, number> | undefined; if (!r || !w) return null; const u = r.compute.find((x) => x.unit === "mxu"), mj = (x: number) => (x * r.summary.step_time_s * 1e3) / r.tokens_per_step; return { static: w.static ?? 0, clocks: (w["clock:mxu"] ?? 0) + (w["clock:vpu"] ?? 0), total: r.summary.power_w, mj, wait: 1 - Math.min(1, (u?.actual_time_s ?? 0) / r.summary.step_time_s), step: r.summary.step_time_s }; }
export const modeOf = (ctx: Ctx) => (ctx.get<string>("power.power_gating", "off") === "race_to_idle" ? "gate" : ctx.get<string>("power.dvfs", "off") === "array_kernels" ? "dvfs" : "off");

function Leak({ d, o }: { d: any; o: Opt }) {
  const node = Number(o.node), V = node === 45 ? 1.1 : 0.7, list = FLAVOURS[node], S = swing(d, node, o.flavour, 25), top = node === 45 ? 1e-2 : 1e-4, bot = node === 45 ? 1e-11 : 1e-13, sel = offOf(d, node, o.flavour, o.temp);
  return <Plate n={1} height={322} title={`Current of one n-type transistor against gate voltage, drain at ${V} V, per ${node === 45 ? "µm of width" : "fin"}`}
    caption={<>Current at 0 V is the leakage. Below threshold it falls tenfold for every {s3(S)} mV at 25 °C, and no transistor of this kind can do better than 59. The chosen device leaks {amps(sel)} at {o.temp} °C{o.temp === 25 ? "" : `, ${s3(sel / offOf(d, node, o.flavour, 25))} times its value at 25 °C`}. Solid lines are 25 °C, dashed 125 °C.</>}
    draw={(w, h) => { const x = lin(0, V, 58, w - 14, 6), y = log(bot, top, h - 40, 26, 10); y.ticks = y.ticks.filter((_, i) => i % 2 === 0); const cv = (f: string, t: number) => { const c = d.idvg.find((q: any) => q.node === node && q.flavour === f && q.temp === t); return curve(c.vg.map((v: number, i: number) => [x(v), y(Math.max(bot, 10 ** c.log_i[i]))] as Pt)); };
      return <><Axes x={x} y={y} xl="Gate voltage, V" yl="Drain current, A" fy={(v) => (v >= 1e-3 ? `${n0(v * 1e3)} m` : v >= 1e-6 ? `${n0(v * 1e6)} µ` : v >= 1e-9 ? `${n0(v * 1e9)} n` : v >= 1e-12 ? `${n0(v * 1e12)} p` : `${n0(v * 1e15)} f`)} />
        {list.map(([f], i) => <g key={f} opacity={f === o.flavour ? 1 : 0.55}><Ln d={cv(f, 25)} c={HUES[i]} w={f === o.flavour ? 2.4 : 1.4} /><Ln d={cv(f, 125)} c={HUES[i]} w={f === o.flavour ? 1.8 : 1.1} dash="5 3" /></g>)}
        {list.map(([f, name], i) => <g key={f}><Ln d={`M${w - 186} ${h - 128 + i * 16}h18`} c={HUES[i]} w={f === o.flavour ? 2.4 : 1.4} /><T x={w - 162} y={h - 124 + i * 16} s={10.5} c={f === o.flavour ? INK : INK2} b={f === o.flavour}>{name}</T></g>)}
        <circle cx={x(0)} cy={y(sel)} r={4.5} fill={HUES[list.findIndex(([f]) => f === o.flavour)]} stroke={BG} /><Lead x={x(0)} y={y(sel)} tx={x(V * 0.1)} ty={Math.max(40, y(sel) - 66)} c={INK}>{`off: ${amps(sel)} at ${o.temp} °C`}</Lead></>; }} />;
}

/** The header, its solved rail, and the pause at which switching off starts to pay. */
function Header({ d, o }: { d: any; o: Opt }) {
  const g = wakeOf(d, o.temp), save = (t: number) => ((g.p_on_w - g.p_off_w) * t * 1e-9 - g.wake_j) * 1e9;
  return <Plate n={3} height={(w) => (w > 700 ? 262 : 480)} title={`Power gate over one 64 × 64 INT8 array, 45 nm, ${g.temp} °C: circuit, solved rail, and the pause that pays`}
    caption={<>Asleep the array leaks {s3(g.p_off_w * 1e6)} µW in place of {s3(g.p_on_w * 1e3)} mW. Waking recharges {s3(d.gate.c_rail * 1e9)} nF and costs {s3(g.wake_j * 1e9)} nJ, so a pause must last {n0(g.breakeven_ns)} ns, {n0(g.breakeven_ns / d.period_ns)} cycles at 3.14 ns, before anything is saved. {g.wake_ns ? `The rail is back at 95% after ${n0(g.wake_ns)} ns.` : `This header was sized at 27 °C and brings a hot array only to ${((100 * g.rail_on) / g.supply).toFixed(0)}% of the supply.`} The engine uses {d.engine_breakeven_ns} ns, since arrays must wake a few at a time.</>}
    draw={(w) => {
      const wide = w > 700, sw = wide ? 178 : 180, a0 = wide ? sw + 52 : 50, a1 = wide ? sw + (w - sw) * 0.53 : w - 12, b0 = wide ? a1 + 62 : 50, b1 = w - 14, cx = 84, off = g.off_ns, H = 262;
      const at = wide ? 0 : 218, x = lin(0, g.t[g.t.length - 1] / 1000, a0, a1, 5), y = lin(0, 1.2, at + 118, at + 24, 3), yi = lin(0, g.peak_a * 1e3 * 1.08, at + H - 40, at + 154, 2), pts = (k: string, f: (v: number) => number): Pt[] => g.t.map((t: number, i: number) => [x(t / 1000), f(g[k][i])]);
      const bx = lin(0, 1.5, wide ? b0 : 236, b1, 3), top = 26, bot = wide ? H - 40 : 178, lo = -g.wake_j * 1e9 * 1.15, by = lin(lo, save(1500) * 1.05, bot, top, 4), E = d.engine_breakeven_ns / 1000, now = Math.min(1.5, o.idle / 1000);
      return <><Vdd x={cx} y={44} t={`VDD ${s3(g.supply)} V`} /><Mos x={cx - 16} y={58} p name={`W ${n0(d.gate.w_header)} µm`} size="L 0.05 µm" /><Ln d={`M${cx - 44} 58H${cx - 16}`} c={INK} /><T x={cx - 46} y={50} a="middle" s={10.5} c="var(--s1)">sleep</T>
        <Ln d={`M${cx} 72V112M${cx} 92H${cx + 62}V98`} c={INK} w={1.2} /><T x={cx - 6} y={95} a="end" s={10.5} c="var(--s1)">rail</T><Cap x={cx + 62} y={98} h={24} /><Gnd x={cx + 62} y={122} /><T x={cx + 72} y={114} s={10}>{`${s3(d.gate.c_rail * 1e9)} nF`}</T><Box x={cx - 52} y={112} w={92} h={34}>INT8 array</Box><T x={cx - 20} y={158} s={10}>4,096 cells</T><Gnd x={cx - 34} y={146} />
        <Axes x={x} y={y} xl="" yl="Rail, V" /><Ln d={curve(pts("rail", y))} c="var(--s1)" w={2} /><Axes x={x} y={yi} xl="Time, µs" yl="Supply current, mA" /><Ln d={curve(pts("current", (v) => yi(Math.min(v * 1e3, yi.d[1]))))} c="var(--s2)" w={1.6} /><Ln d={`M${x(off / 1000)} ${at + 20}V${at + H - 40}`} c="var(--danger)" dash="2 3" /><T x={x(off / 1000) - 4} y={at + 34} a="end" s={10.5} c="var(--danger)" halo>wake</T><T x={x(0.06)} y={at + 34} s={10.5} c="var(--danger)" halo>sleep at 0</T><T x={x(off / 1000) - 5} y={yi(g.peak_a * 1e3) + 9} a="end" s={10.5} halo>{`peak ${n0(g.peak_a * 1e3)} mA`}</T>
        <Axes x={bx} y={by} xl="Pause, µs" yl="Energy saved, nJ" fy={n0} /><Ln d={`M${bx(0)} ${by(0)}H${bx(1.5)}`} c={INK3} /><Ln d={curve([[bx(0), by(save(0))], [bx(1.5), by(save(1500))]])} c="var(--s1)" w={2} /><circle cx={bx(g.breakeven_ns / 1000)} cy={by(0)} r={3.4} fill="var(--s1)" stroke={BG} /><T x={bx(g.breakeven_ns / 1000) + 8} y={by(0) + 15} s={10.5} c={INK} halo>{`${n0(g.breakeven_ns)} ns`}</T><Ln d={`M${bx(E)} ${top}V${by(0)}`} c="var(--danger)" dash="4 3" /><T x={bx(E) + 5} y={top + 10} s={10.5} c="var(--danger)" halo>{`engine, ${d.engine_breakeven_ns} ns`}</T><circle cx={bx(now)} cy={by(save(now * 1000))} r={4.5} fill="none" stroke={INK} strokeWidth={1.6} /><T x={Math.min(bx(now) + 8, b1 - 48)} y={by(save(now * 1000)) + 18} s={10.5} halo>{`${s3(save(now * 1000))} nJ`}</T></>;
    }} />;
}

/** Alpha-power law fitted to the solved delays above 0.7 V at 45 nm and 0.55 V at 7 nm. */
export function law(rows: any[], node: number) {
  const hi = rows.filter((r) => r.v >= (node === 45 ? 0.7 : 0.55)); let best = { err: 9, vt: 0, a: 1, k: 1 };
  for (let vt = 0.1; vt < 0.5; vt += 0.01) for (let a = 0.8; a < 2; a += 0.02) { const k = Math.exp(hi.reduce((s, r) => s + Math.log((r.fo4_ps * (r.v - vt) ** a) / r.v), 0) / hi.length), err = Math.max(...hi.map((r) => Math.abs(Math.log((r.fo4_ps * (r.v - vt) ** a) / (k * r.v))))); if (err < best.err) best = { err, vt, a, k }; }
  return best;
}
export function voltage(d: any, o: Opt) { const node = Number(o.node), rows = supplyRows(d, node, o.temp), nom = node === 45 ? 1.1 : 0.7, E = rows.map((r: any) => energyAt(r, o.depth, o.busy)), tot = E.map((e: any) => e.dyn + e.leak), n = rows.findIndex((r: any) => r.v === nom), b = tot.indexOf(Math.min(...tot)); return { rows, nom, E, tot, n, b }; }
function Supply({ d, o }: { d: any; o: Opt }) {
  const q = voltage(d, o), node = Number(o.node), v0 = q.rows[0].v, v1 = q.rows[q.rows.length - 1].v, rel = q.rows.map((r: any) => r.fo4_ps / q.rows[q.n].fo4_ps), seven = q.rows.findIndex((r: any) => r.v === (node === 45 ? 0.7 : 0.5));
  return <Plate n={2} height={322} title={`Delay and energy of a gate against supply voltage, ${o.temp > 55 ? 85 : 25} °C, relative to ${q.nom} V`}
    caption={<>{seven >= 0 ? `At ${q.rows[seven].v} V a gate is ${s3(rel[seven])} times slower and uses ${((100 * q.tot[seven]) / q.tot[q.n]).toFixed(0)}% of the energy. ` : ""}With {o.depth} gate delays per cycle and {Math.round(100 * o.busy)}% of gates switching, energy is least at {q.rows[q.b].v} V, where leakage over the longer cycle is {((100 * q.E[q.b].leak) / q.tot[q.b]).toFixed(0)}% of it. No mismatch between devices is included, and SRAM cells fail before logic does.</>}
    draw={(w, h) => { const mid = h * 0.47, x = lin(v0, v1, 50, w - 14, 7), y1 = log(0.8, Math.max(4, Math.max(...rel) * 1.1), mid - 22, 26, 10), y2 = lin(0, 1.25, h - 40, mid + 18, 4), top = q.tot[q.n]; y1.ticks = [1, 2, 5, 10, 20, 50, 100].filter((v) => v <= y1.d[1]); const area = (f: (i: number) => number, g: (i: number) => number) => curve([...q.rows.map((r: any, i: number) => [x(r.v), y2(Math.min(1.25, f(i) / top))] as Pt), ...q.rows.map((r: any, i: number) => [x(r.v), y2(Math.min(1.25, g(i) / top))] as Pt).reverse()]) + "Z";
      return <><Axes x={x} y={y1} xl="" yl="Delay, times" fx={() => ""} /><Ln d={curve(q.rows.map((r: any, i: number) => [x(r.v), y1(rel[i])] as Pt))} c="var(--s1)" w={2} />{q.rows.map((r: any, i: number) => <circle key={r.v} cx={x(r.v)} cy={y1(rel[i])} r={2.6} fill="var(--s1)" />)}<Axes x={x} y={y2} xl="Supply, V" yl="Energy per gate per cycle, relative" /><path d={area((i) => q.E[i].leak, () => 0)} fill="var(--s2)" opacity={0.6} /><path d={area((i) => q.tot[i], (i) => q.E[i].leak)} fill="var(--s1)" opacity={0.35} /><Ln d={curve(q.rows.map((r: any, i: number) => [x(r.v), y2(Math.min(1.25, q.tot[i] / top))] as Pt))} c={INK} w={1.6} />
        <T x={x(q.nom) - 8} y={y2(0.34)} a="end" s={10.5} halo>switching</T><T x={x(v0) + 6} y={y2(0.03)} s={10.5} halo>leakage</T>{[q.n, seven].filter((i) => i >= 0).map((i) => <g key={i}><Ln d={`M${x(q.rows[i].v)} 26V${h - 40}`} c={INK3} dash="3 3" /><T x={x(q.rows[i].v) + (i === q.n ? -5 : 5)} y={i === q.n ? 50 : 36} a={i === q.n ? "end" : "start"} s={10.5} halo>{i === q.n ? `nominal ${q.nom} V` : node === 45 ? "engine's floor 0.7 V" : `${q.rows[i].v} V`}</T></g>)}<circle cx={x(q.rows[q.b].v)} cy={y2(q.tot[q.b] / top)} r={4} fill={INK} stroke={BG} /></>; }} />;
}

export function GatingSheet({ ctx, o: given }: { ctx: Ctx; o: Opt }) {
  const o = fit(given), d = ctx.data, p = idle(ctx), mode = modeOf(ctx), built = d.modes.find((m: any) => m.mode === "gate").mj as number, rows: Array<{ on?: boolean; cells: ReactElement[] | string[] }> = d.modes.map((m: any) => ({ on: m.mode === mode, cells: [m.label, s3(m.mj), `${m.mj > built ? "+" : m.mj < built ? "−" : ""}${Math.abs(100 * (m.mj / built - 1)).toFixed(1)}%`, s3(m.clock_w), s3(m.static_w)] }));
  return <Sheet>
    {p && <p className="text-[13px] text-ink">{`Leakage and standby draw ${s3(p.static)} W of the chip's ${s3(p.total)} W whether or not it works, ${s3(p.mj(p.static))} mJ per token.`}<span className="text-ink-2">{` The arrays wait for ${(100 * p.wait).toFixed(0)}% of the step.`}</span></p>}
    <Pair><Leak d={d} o={o} /><Supply d={d} o={o} /></Pair>
    <Header d={d} o={o} />
    <Pair cols="grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]"><Table title="What the idle arrays do, whole chip: Qwen3-8B, decode, 16 users" head={["", "mJ per token", "Change", "Clocks, W", "Leakage and standby, W"]} rows={rows as any} note="Recorded runs at the slow corner. All give 263.0 tok/s: each mode only uses time in which the arrays wait. Most standby power is HBM standby, refresh and controllers, which none of these touch (docs/PHYSICS.md: 21.6 W and 4.64 W for two stacks, estimates)." />
      <Table title="Published" head={["", ""]} rows={[{ cells: ["Break-even of an execution unit, IBM estimate, ISLPED 2004", "about 10 cycles"] }, { on: true, cells: ["This array's header, 45 nm, 27 °C", `${n0(wakeOf(d, 27).breakeven_ns / d.period_ns)} cycles`] }, { cells: ["Our 7 nm header, 27 °C and 85 °C", `${s3(d.gate_7[0].breakeven_ns / 1000)} and ${s3(d.gate_7[1].breakeven_ns / 1000)} µs`] }, { cells: ["Near threshold, Michigan, 2010: energy and delay", "10× less, 10× slower"] }, { cells: ["Intel 18A against Intel 3, 0.75 V, VLSI 2025", "+18% speed"] }]} note="IBM assumed a leaky high-speed process. Leakage is what repays the wake energy, so a low-leakage process has a longer break-even." /></Pair>
  </Sheet>;
}

