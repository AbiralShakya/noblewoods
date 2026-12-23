import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { patterns, voltage } from "../scenes/interposer";
import { Axes, Dim, Ext, Fig, Sheet, T, Table, card, line, scales, type Axis } from "./mem";

const W = 600, N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const TECHS: Array<[string, string]> = [["derived", "Default, silicon, 2 µm"], ["si_interposer", "Silicon, 0.5 µm"], ["si_interposer_hbm", "Silicon, HBM lines, 3 µm"], ["si_bridge", "Silicon bridge, 2 µm"], ["rdl_interposer", "RDL, polymer, 2 µm"], ["organic_c4", "Organic, C4, 10.5 µm"]];
export function lane(ctx: Ctx, o: Opt) { const all = ctx.all.interposer.lanes, t = ctx.get<string>("package.technology", "derived"), tech = all[t] ? t : "derived", row = all[tech], keys = Object.keys(row.lengths), mm = keys.includes(String(o.mm)) ? String(o.mm) : "4"; return { tech, edge: row.edge, lengths: keys, mm: Number(mm), l: row.lengths[mm], hbm: row.lengths["4"] }; }
/** The engine's rate for one lane: one bit in flight, 20% guard band, the wire's delay solved as a lossy line. */
export const rate = (l: any, m: "quiet" | "opposite" | "same") => 1000 / (l.flop_ps + (1 + l.guard_ps / l.delay_ps) * (l.delay_ps + l.delays_ps[m].solved - l.delays_ps.quiet.elmore));
const cap = (l: any) => ({ cc: (l.c_ff_per_mm * l.coupling) / 2, cg: l.c_ff_per_mm * (1 - l.coupling) });

/** Three lanes and their neighbours, cut across, to one scale. */
function Cut({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const { l, edge: e, tech } = lane(ctx, o), pitch = e.trace_pitch_um as number, organic = tech === "organic_c4", x0 = 96, w = W - x0 - 108, n = 5, k = w / (n * pitch), t = l.thickness_um * k, h = l.height_um * k, plane = 9, y1 = 40, yp = y1 + t + h, H = yp + plane + 66, ww = l.width_um * k, X = (i: number) => x0 + (i + 0.5) * pitch * k, mid = 2, { cc, cg } = cap(l), y = y1 + t / 2;
  const capH = (a: number, b: number) => { const m = (a + b) / 2; return <path d={`M${a} ${y}H${m - 2.5}M${m - 2.5} ${y - 7}V${y + 7}M${m + 2.5} ${y - 7}V${y + 7}M${m + 2.5} ${y}H${b}`} stroke="var(--ink)" strokeWidth={1.1} fill="none" />; };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Cross-section of the package wires, to scale">
      <rect x={x0} y={18} width={w} height={yp - 18} fill={organic || tech === "rdl_interposer" ? "var(--s6)" : "var(--s1)"} opacity={0.1} /><rect x={x0} y={yp} width={w} height={plane} fill="var(--s2)" opacity={0.55} stroke="var(--ink)" strokeWidth={0.6} />
      {Array.from({ length: n }, (_, i) => <rect key={i} x={X(i) - ww / 2} y={y1} width={ww} height={t} fill="var(--s2)" fillOpacity={i === mid ? 1 : 0.5} stroke="var(--ink)" strokeWidth={i === mid ? 1.4 : 0.6} />)}
      {capH(X(mid - 1) + ww / 2, X(mid) - ww / 2)}{capH(X(mid) + ww / 2, X(mid + 1) - ww / 2)}{h > 22 && <path d={`M${X(mid)} ${y1 + t}V${y1 + t + h / 2 - 2.5}m-8 0h16m-16 5h16m-8 0V${yp}`} stroke="var(--ink)" strokeWidth={1.1} fill="none" />}
      <T x={X(mid)} y={y1 - 8} at="middle" fill="var(--ink)" bold halo>victim</T><T x={X(mid - 1)} y={y1 - 8} at="middle" size={10.5} halo>neighbour</T><T x={X(mid + 1)} y={y1 - 8} at="middle" size={10.5} halo>neighbour</T>
      <Ext d={`M${x0 - 4} ${y1}h-20M${x0 - 4} ${y1 + t}h-20M${x0 - 4} ${yp}h-20`} /><Dim x1={x0 - 18} x2={x0 - 18} y1={y1} y2={y1 + t} label={`t ${l.thickness_um} µm`} side={-1} /><Dim x1={x0 - 18} x2={x0 - 18} y1={y1 + t} y2={yp} label={`h ${l.height_um} µm`} side={-1} />
      <Ext d={`M${X(3) - ww / 2} ${y1 + t}V${yp + plane + 22}M${X(3) + ww / 2} ${y1 + t}V${yp + plane + 22}M${X(4) - ww / 2} ${y1 + t}V${yp + plane + 22}`} /><Dim x1={X(3) - ww / 2} x2={X(3) + ww / 2} y1={yp + plane + 18} y2={yp + plane + 18} label={`w ${l.width_um}`} off={-13} /><Dim x1={X(3) + ww / 2} x2={X(4) - ww / 2} y1={yp + plane + 18} y2={yp + plane + 18} label={`s ${N(pitch - l.width_um, 1)}`} off={-13} />
      <T x={x0 + w + 8} y={24} size={10.5} fill="var(--ink)">{`2 C_c ${N(2 * cc)} fF/mm`}</T><T x={x0 + w + 8} y={39} size={10.5} fill="var(--ink)">{`C_g ${N(cg)} fF/mm`}</T><T x={x0 + w + 8} y={54} size={10.5} fill="var(--ink)">{`R ${l.r_ohm_per_mm.toPrecision(3)} Ω/mm`}</T><T x={x0 + w + 8} y={69} size={10.5} fill="var(--ink)">{`Z₀ ${N(l.z0_ohm)} Ω`}</T><T x={x0 + 4} y={yp + plane + 13} size={10.5}>return plane</T>
      <path d={`M${x0} ${H - 16}h${pitch * k}m0 -3v6m${-pitch * k} -6v6`} stroke="var(--ink)" fill="none" /><T x={x0 + pitch * k + 6} y={H - 12} size={10.5}>{`${pitch} µm, one pitch; both axes`}</T>
    </svg>
  );
}

/** The step at the receiver for three neighbour cases, and the eye at the chosen rate. */
function Waves({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const { l } = lane(ctx, o), A = { x: 50, y: 14, w: 230, h: 150 }, B = { x: 346, y: 14, w: 244, h: 150 }, end = Math.min(2000, Math.max(200, Math.ceil((l.delays_ps.opposite.solved * 3) / 100) * 100)), Y: Axis = { a: -0.25, b: 1.3, ticks: [[0, "0"], [0.5, "0.5"], [1, "1.0"]], title: "V / V_DD" }, X: Axis = { a: 0, b: end, ticks: [0, 0.5, 1].map((f) => [f * end, `${Math.round(f * end)}`]), title: "Time after the driver switches, ps" }, a = scales(A, X, Y), U: Axis = { a: 0, b: 2, ticks: [[0, "0"], [1, `${N(1000 / o.rate)}`], [2, `${N(2000 / o.rate)}`]], title: `Two bits at ${o.rate} Gb/s, ps` }, b = scales(B, U, Y), e = l.eyes[o.rate], ui = 1000 / o.rate, p = patterns(o.near, 260, 5), off = e.phase_ui - 0.5, cases: Array<[string, number, string]> = [["opposite", -1, "var(--s2)"], ["quiet", 0, "var(--ink-2)"], ["same", 1, "var(--s1)"]];
  return (
    <svg viewBox={`0 0 ${W} 208`} className="block w-full" role="img" aria-label="Step response and eye at the receiver"><Axes b={A} X={X} Y={Y} /><Axes b={B} X={U} Y={Y} /><clipPath id="stepbox"><rect {...{ x: A.x, y: A.y, width: A.w, height: A.h }} /></clipPath><clipPath id="eyebox"><rect {...{ x: B.x, y: B.y, width: B.w, height: B.h }} /></clipPath>
      <g clipPath="url(#stepbox)">{cases.map(([n, m, c]) => <path key={n} d={line(l.own.slice(0, end / 5 + 1).map((v: number, i: number) => [a.px(i * 5), a.py(v + m * l.both[i])]))} fill="none" stroke={c} strokeWidth={1.8} />)}</g><path d={`M${A.x} ${a.py(0.5)}H${A.x + A.w}`} stroke="var(--ink-3)" strokeDasharray="3 3" />
      {cases.map(([n, , c], i) => { const d = l.delays_ps[n].solved + l.edge_ps / 2; return <g key={n}>{d < end && <circle cx={a.px(d)} cy={a.py(0.5)} r={3} fill={c} />}<T x={A.x + A.w - 6} y={a.py(0.36) + i * 14} at="end" size={10.5} fill={c} halo>{`${n} ${N(l.delays_ps[n].solved)} ps`}</T></g>; })}
      <g clipPath="url(#eyebox)">{Array.from({ length: 110 }, (_, j) => <path key={j} d={line(Array.from({ length: 33 }, (_, i) => [b.px(i / 16), b.py(voltage(l, p, ui, 30 + j * 2 + off + i / 16) as number)]))} fill="none" stroke="var(--s1)" strokeWidth={0.8} opacity={0.28} />)}</g>
      {e.height > 0 ? <><path d={`M${b.px(0.5)} ${b.py(0.5 + e.height / 2)}V${b.py(0.5 - e.height / 2)}M${b.px(0.5) - 5} ${b.py(0.5 + e.height / 2)}h10m-10 ${b.py(0.5 - e.height / 2) - b.py(0.5 + e.height / 2)}h10`} stroke="var(--ink)" strokeWidth={1.6} /><T x={b.px(0.5) + 8} y={b.py(0.5) + 4} size={10.5} fill="var(--ink)" halo>{`worst case ${N(100 * e.height)}%`}</T></> : <T x={b.px(1)} y={b.py(0.5)} at="middle" size={11} fill="var(--danger)" halo>worst case closed</T>}
    </svg>
  );
}

/** Signals a millimetre of die edge can carry: the smaller of what the bumps and the tracks allow. */
function Edge({ ctx }: { ctx: Ctx }) {
  const all = ctx.all.interposer.lanes, now = lane(ctx, { mm: 4 }).tech, x0 = 168, w = W - x0 - 92, max = 700, X = (v: number) => x0 + (Math.min(v, max) / max) * w;
  return <svg viewBox={`0 0 ${W} ${TECHS.length * 30 + 42}`} className="block w-full" role="img" aria-label="Signals per millimetre of die edge">{TECHS.map(([k, n], i) => { const e = all[k].edge, y = i * 30 + 6, tr = e.tracks_per_mm; return <g key={k}><T x={x0 - 8} y={y + 14} at="end" fill="var(--ink)" bold={k === now}>{n}</T><rect x={x0} y={y} width={X(e.bumps_per_mm) - x0} height={9} fill="var(--s2)" opacity={0.75} /><rect x={x0} y={y + 10} width={X(tr) - x0} height={9} fill="var(--s1)" opacity={0.75} />{tr > max && <T x={X(max) - 4} y={y + 18} at="end" size={9.5} fill="#111">{N(tr)}</T>}<path d={`M${X(e.wires_per_mm)} ${y - 3}v25`} stroke="var(--ink)" strokeWidth={1.6} /><T x={W} y={y + 14} at="end" size={10.5} fill="var(--ink)">{`${N(e.hbm_edge_mm, 1)} mm a stack`}</T></g>; })}
    <path d={`M${x0} ${TECHS.length * 30 + 4}H${x0 + w}`} stroke="var(--ink-3)" />{[0, 200, 400, 600].map((v) => <g key={v}><path d={`M${X(v)} ${TECHS.length * 30 + 4}v4`} stroke="var(--ink-3)" /><T x={X(v)} y={TECHS.length * 30 + 20} at="middle" size={10.5} fill="var(--ink-3)">{v}</T></g>)}<T x={x0 + w / 2} y={TECHS.length * 30 + 36} at="middle">Signals per mm of die edge</T><rect x={0} y={TECHS.length * 30 + 12} width={9} height={9} fill="var(--s2)" opacity={0.75} /><T x={13} y={TECHS.length * 30 + 20} size={10.5}>bumps</T><rect x={56} y={TECHS.length * 30 + 12} width={9} height={9} fill="var(--s1)" opacity={0.75} /><T x={69} y={TECHS.length * 30 + 20} size={10.5}>tracks</T></svg>;
}

export function InterposerSheet({ ctx, o }: { ctx: Ctx; o: Opt }): ReactElement {
  const q = lane(ctx, o), { l, hbm } = q, { cc } = cap(l), e = l.eyes[o.rate], all = ctx.all.interposer.lanes, side = Math.sqrt(ctx.run?.geometry.dies.find((d) => d.role === "logic")?.area_mm2 ?? 840) * ctx.all.interposer.edge_share, d = ctx.all.interposer;
  const verdict = (k: string) => { const r = rate(all[k].lengths["4"], "quiet"); return all[k].edge.hbm_edge_mm > side ? "no: edge" : r < 7.9999 ? "no: rate" : "yes"; };
  return (
    <Sheet lead={`Over 4 mm the lane closes at ${N(rate(hbm, "quiet"), 2)} Gb/s with its neighbours still and ${N(rate(hbm, "opposite"), 2)} Gb/s with both switching against it. HBM4 needs 8 Gb/s. The two neighbours take ${N(200 * cc / l.c_ff_per_mm)}% of the wire's capacitance.`}>
      <Fig title="Three lanes cut across, to one scale" caption={`Capacitance is a FasterCap field solution of this cross-section. Every wire is a signal, as in the engine; there are ${q.edge.layers} such layers. The return plane's thickness is drawn, not from data.`}><Cut ctx={ctx} o={o} /></Fig>
      <Fig title={`At the receiver, after ${q.mm} mm`} caption={`Left: one rising edge while the two neighbours switch the other way, stay still, or switch with it. Dots mark half the supply. Right: random data; the bar is the worst case over all earlier bits and both neighbours, without noise or jitter. At ${o.rate} Gb/s it is ${e.height > 0 ? `${N(100 * e.height)}% high and ${N(100 * e.width_ui)}% of a bit wide` : "closed"}.`}><Waves ctx={ctx} o={o} /></Fig>
      <Fig title="What a millimetre of die edge carries" caption="The vertical mark is the smaller of the two limits. Bumps: a field 1.2 mm deep (1.0 mm for C4) with 78 to 99% of sites as signals. Tracks: the lines that fit side by side on two layers. Right: the edge one HBM4 stack of 2,048 signals takes."><Edge ctx={ctx} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">4 mm lanes under the engine's rule, and published links</h3>
        <Table head={["", "Gb/s, still", "Gb/s, opposite", "pJ/bit", "HBM4 at 8 Gb/s"]} own={[TECHS.findIndex(([k]) => k === q.tech)]} rows={[...TECHS.map(([k, n]) => [n, N(rate(all[k].lengths["4"], "quiet"), 2), N(rate(all[k].lengths["4"], "opposite"), 2), all[k].lengths["4"].energy_pj.toFixed(2), verdict(k)]), ...d.phys.map((p: any) => [`${p.maker}, ${p.part}, ${p.year}`, `${p.gbps}`, "", p.pj_per_bit.toFixed(2), `${p.tbps_per_mm} Tb/s/mm`])]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">The engine allows one bit on the wire at a time: flip-flops, delay and a 20% guard band must fit in 125 ps. A link that forwards its clock, as HBM and UCIe do, is limited by its eye instead. Published energies are whole PHYs; the lanes above are a driver, a wire and a receiver.</p></section>
    </Sheet>
  );
}
