import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { lineDelay, solve, type Inverter, type Solved, type Wire } from "../scenes/wireSolve";
import { Axes, BG, Box, Cap, Dim, Gnd, INK, INK2, INK3, Inv, Ln, Pair, Plate, type Pt, RULE, Res, Sheet, T, Table, curve, lin, n0, s3 } from "./circuitkit";
import { asap5, busLayers, busSides, kitOf, nodeOf } from "./kit";

export interface Route { id: string; label: string; layer: string; width: number; space: number; r: number; cg: number; cc: number; source: string }
/** Slow over typical period when the chip file names one corner for the whole die (vlsr/array_corrections.py CORNER). */
const CORNER: Record<string, number> = { slow: 1.92, slow_library: 7.41 / 2.12 };
export const SWING = 0.3;
export { nodeOf };

/** The wire on screen: from the chip file where the engine has a setting, from this step's controls elsewhere. */
export function setup(ctx: Ctx, o: Opt) {
  const borrowed = asap5(ctx), key = borrowed ? "7" : nodeOf(ctx), node = ctx.data.nodes[key],      // a chip on ASAP5 has 7 nm's wires in the engine too
    route: Route = node.routes.find((r: Route) => r.id === o.layer) ?? node.routes[0];
  const ratio = Number(ctx.get("floorplan.bus_clock_ratio", 1)) || 1, bus = ctx.data.ratios[String(ratio)] ?? ctx.data.ratios["1"], full = Number(ctx.get("floorplan.controller_length_mm", 7.25)) || 7.25, coupled = ctx.get<string>("accuracy.bus_repeaters", "") === "coupled" && ratio > 1;
  const stages: number = bus.stages, mm = full / stages, chip = node.default ?? { k: coupled ? 6 : bus.k, spacing: bus.spacing }, low = o.swing === "low";
  const k: number = o.repeaters === "own" || o.repeaters === "none" ? o.k : chip.k, spacing: number = o.repeaters === "own" ? o.spacing : chip.spacing, n = low || o.repeaters === "none" ? 1 : Math.max(1, Math.round(mm / spacing));
  const quiet = route.cg + 2 * route.cc, against = route.cg + 4 * route.cc, swing = low ? SWING : undefined, slower = CORNER[ctx.get<string>("accuracy.corner", "")] ?? 1, design: number = (ctx.data.period_ps * kitOf({ ...ctx, all: { ...ctx.all, wire: ctx.data } }).clock) / ratio, period = design * slower;
  const tt: Inverter = ctx.data.inverter[node.tt], ss: Inverter = ctx.data.inverter[node.ss], typical: Wire = { r: route.r, c: quiet, mm, n, k, swing }, slow: Wire = { ...typical, r: route.r * node.rhot, c: against };
  return { key, borrowed, node, route, ratio, bus, full, stages, mm, k, n, quiet, against, low, design, period, budget: period - node.overhead_ps, designBudget: design - node.overhead_ps, tt, ss, typical, slow };
}
export type WireSetup = ReturnType<typeof setup>;
const kept = new Map<string, Solved>();
export function run(q: Inverter, w: Wire): Solved {
  const id = JSON.stringify([q.vdd, q.c_gate_ff, w]), old = kept.get(id); if (old) return old;
  const s = solve(q, w); if (kept.size > 300) kept.delete(kept.keys().next().value!); kept.set(id, s); return s;
}
/** Lanes, die edge and energy of the bus in the last run. */
export function busOf(ctx: Ctx, w: WireSetup) {
  const b = ctx.run?.boundaries.find((x) => x.name === "logic_controller_to_bank"), die = ctx.run?.geometry.dies.find((d) => d.role === "logic"); if (!b?.bandwidth_bytes_per_s || !b.energy_per_bit_j) return null;
  const rate = 1e3 / w.period, lanes = Math.round((b.bandwidth_bytes_per_s * 8) / (rate * 1e9)); const sides = busSides(ctx), room = die ? Math.floor(sides * Math.sqrt(die.area_mm2) * 1000 * 0.5 * busLayers(ctx).per) : null;
  return { room, tb: b.bandwidth_bytes_per_s / 1e12, rate, lanes, sides, edge: die ? sides * Math.sqrt(die.area_mm2) : null, fj: b.energy_per_bit_j * 1e15, mj: ((b.actual_energy_j ?? 0) * 1e3) / ctx.run!.tokens_per_step, run: b.bytes_per_step ? ((b.actual_energy_j ?? 0) * 1e15) / (8 * b.bytes_per_step) : 0, busy: (b.actual_time_s ?? 0) / ctx.run!.summary.step_time_s };
}

/** The metal stack cut across the chosen wire. One scale in both directions. */
function Stack({ w }: { w: WireSetup }) {
  const st = w.node.stack as Array<[string, number, number, number, number]>, sel = Math.max(0, st.findIndex((l) => l[0] === w.route.layer)), topL = st[st.length - 1], tall = topL[4] + topL[3], dev = w.node.device, H = 392;
  return <Plate n={1} height={H} title={`The ${w.node.label} metal stack, cut across ${w.route.layer}`}
    caption={<>One scale in both directions. Layers alternate in direction: cut ends are wires running into the page. The marks on the silicon are transistor gates, {n0(dev.gate_um * 1000)} nm long at {n0(dev.cpp_um * 1000)} nm pitch, to the same scale. A neighbour switching the other way counts its capacitance twice. Both together add {s3((100 * 2 * w.route.cc) / w.quiet)}% to the load.</>}
    draw={(W) => {
      const L = 40, R = Math.round(W * 0.5), bot = H - 26, sc = (bot - 34) / (tall * 1.02), y = (z: number) => bot - z * sc, span = (R - L) / sc, mid = L + (R - L) / 2, out: ReactElement[] = [], wideW = w.route.width, pitchW = w.route.width + w.route.space;
      st.forEach(([name, wd, p, t, z], i) => {
        const cut = i % 2 === sel % 2, chosen = i === sel, ww = chosen ? wideW : wd, pp = chosen ? pitchW : p, yy = y(z + t), h = Math.max(0.8, t * sc);
        if (!cut) out.push(<rect key={name} x={L} y={yy} width={R - L} height={h} fill="var(--ink-3)" opacity={0.2} />);
        else { let d = ""; const nmax = Math.ceil(span / pp / 2) + 1; for (let j = -nmax; j <= nmax; j++) { const a = Math.max(L, mid + (j * pp - ww / 2) * sc), b = Math.min(R, mid + (j * pp + ww / 2) * sc); if (b > a && !(chosen && Math.abs(j) <= 1)) d += `M${a} ${yy}H${b}V${yy + h}H${a}Z`; } out.push(<path key={name} d={d} fill={chosen ? "var(--s1)" : "var(--ink-3)"} opacity={chosen ? 0.4 : 0.62} />); }
        if (h > 5 || i === 0 || i === st.length - 1 || chosen) out.push(<T key={`t${name}`} x={L - 6} y={yy + h / 2 + 3.5} a="end" s={10.5} c={chosen ? INK : INK3} b={chosen}>{name}</T>);
      });
      const [, , , t, z] = st[sel], X = (um: number) => mid + um * sc, yT = y(z + t), yB = y(z), below = sel ? st[sel - 1][4] + st[sel - 1][3] : 0, ww = wideW * sc, dx = R + 34, ds = (W - dx - 2) / (2 * pitchW + wideW * 1.6), D = (um: number) => (dx + W - 2) / 2 + um * ds, dT = 86, dB = dT + t * ds, bar = [5, 2, 1, 0.5, 0.2, 0.1].find((v) => v * sc < (R - L) * 0.3) ?? 0.1;
      let gates = ""; for (let g = 0; g * dev.cpp_um < span; g++) { const a = L + g * dev.cpp_um * sc; gates += `M${a} ${bot}h${Math.max(0.7, dev.gate_um * sc)}V${bot - Math.max(1.4, (dev.poly_h_um ?? 0.05) * sc)}h${-Math.max(0.7, dev.gate_um * sc)}Z`; }
      return <>{out}<rect x={L} y={bot} width={R - L} height={13} fill="var(--ink-3)" opacity={0.3} /><T x={mid} y={bot + 10} a="middle" s={10}>silicon</T><path d={gates} fill={INK} />
        {[-1, 0, 1].map((j) => <rect key={j} x={X(j * pitchW - wideW / 2)} y={yT} width={ww} height={t * sc} fill={j ? "var(--s1)" : "var(--s2)"} opacity={j ? 0.65 : 1} />)}
        <rect x={X(-pitchW - wideW * 0.8)} y={yT - 3} width={(2 * pitchW + wideW * 1.6) * sc} height={t * sc + 6} fill="none" stroke={INK2} strokeWidth={0.9} /><Ln d={`M${X(pitchW + wideW * 0.8)} ${yT - 3}L${dx} ${dT - 34}M${X(pitchW + wideW * 0.8)} ${yB + 3}L${dx} ${dB + 34}`} c={INK3} w={0.7} />
        {/* the wire and its neighbours, enlarged */}
        <rect x={dx} y={dT - 34} width={W - dx - 2} height={dB - dT + 68} fill="var(--shell)" stroke={INK2} strokeWidth={0.9} />{[-1, 0, 1].map((j) => <rect key={j} x={D(j * pitchW - wideW / 2)} y={dT} width={wideW * ds} height={t * ds} fill={j ? "var(--s1)" : "var(--s2)"} opacity={j ? 0.65 : 1} stroke={INK} strokeWidth={0.8} />)}
        <T x={D(0)} y={(dT + dB) / 2 + 4} a="middle" s={10.5} c="#111">bit</T>{[-1, 1].map((j) => <T key={j} x={D((j * pitchW) / 2)} y={(dT + dB) / 2 + 4} a="middle" s={10.5} c={INK}>Cc</T>)}<T x={D(0)} y={dT - 21} a="middle" s={10.5} c={INK}>{`Cg/2 to ${sel < st.length - 1 ? st[sel + 1][0] : "above"}`}</T><T x={D(0)} y={dB + 26} a="middle" s={10.5} c={INK}>{`Cg/2 to ${sel ? st[sel - 1][0] : "silicon"}`}</T>
        <Dim x1={D(-wideW / 2)} y1={dT - 9} x2={D(wideW / 2)} y2={dT - 9} label="" /><Dim x1={D(wideW / 2)} y1={dT - 9} x2={D(wideW / 2 + w.route.space)} y2={dT - 9} label="" />
        <T x={dx} y={dB + 54} s={10.5}>{`w ${s3(w.route.width)}, s ${s3(w.route.space)}, t ${s3(t)} µm`}</T><T x={dx} y={dB + 69} s={10.5}>{`${s3(z - below)} µm of oxide below`}</T><T x={dx} y={dB + 90} s={10.5}>{`r ${n0(w.route.r)} Ω/mm at 25 °C`}</T><T x={dx} y={dB + 105} s={10.5}>{`Cg ${s3(w.route.cg)}, Cc ${s3(w.route.cc)} fF/mm`}</T><T x={dx} y={dT - 42} s={10.5} c={INK}>{ds > 1.6 * sc ? `${w.route.layer}, ${s3(ds / sc)}× enlarged` : `${w.route.layer} in detail`}</T>
        <Ln d={`M${L} 22V16H${L + bar * sc}V22`} c={INK} w={1.3} /><T x={L + bar * sc + 6} y={22} c={INK}>{`${bar} µm`}</T>
        <Ln d={`M${L} ${bot}H${R}`} c={INK} /></>;
    }} />;
}

/** One lane of the bus as a schematic, and its solved voltages against the time the clock leaves. */
function Lane({ w, slow }: { w: WireSetup; slow: boolean }) {
  const q = slow ? w.ss : w.tt, base = slow ? w.slow : w.typical, s = run(q, base), dev = w.node.device, seg = w.mm / w.n, shown = w.n <= 5 ? Array.from({ length: w.n }, (_, i) => i) : [0, 1, -1, w.n - 1], H = 392, sch = 128;
  const wn = dev.wn_um ? `Wn ${s3(dev.wn_um * w.k)}, Wp ${s3(dev.wp_um * w.k)}, L ${dev.gate_um} µm` : `${w.k} × unit inverter, L ${n0(dev.gate_um * 1000)} nm`, R1 = base.r * seg, C1 = base.c * seg, ok = s.delay <= w.budget;
  return <Plate n={2} height={H} title={`One lane between two flip-flops${w.stages > 1 ? `, one of ${w.stages} stages` : ""}, and its solved voltages`}
    caption={<>{w.low ? `The wire swings ${SWING} V and a clocked comparator reads it. ` : w.n > 1 ? `Each ${s3(seg)} mm segment is driven by an inverter ${w.k} times the unit size. ` : "One driver and no repeaters. "}{slow ? "Slow transistors, 0.9 of the supply, 125 °C, both neighbours switching the other way." : "Typical transistors, quiet neighbours."} The far end crosses half its swing after {Number.isFinite(s.delay) ? `${n0(s.delay)} ps` : "longer than the time solved"}. The clock allows {n0(w.budget)} ps: a period of {n0(w.period)} less {n0(w.node.overhead_ps)} for the flip-flops, skew and jitter.</>}
    draw={(W) => {
      const x0 = 46, x1 = W - 44, dx = (x1 - x0) / shown.length, y = 46, o: ReactElement[] = [], cols = (i: number) => `color-mix(in srgb, var(--s2) ${Math.round((100 * i) / Math.max(1, w.n - 1))}%, var(--s1))`;
      shown.forEach((g, i) => { const X = x0 + i * dx; if (g < 0) { o.push(<T key="dots" x={X + dx / 2} y={y + 4} a="middle" s={14}>· · ·</T>); return; } const rl = Math.min(42, dx - 44), rx = X + 26 + (dx - 26 - rl) / 2 - 4; o.push(<g key={g}><Inv x={X + 4} y={y} k={0.95} /><Ln d={`M${X - 6} ${y}h10M${X + 24.5} ${y}H${rx}M${rx + rl} ${y}H${X + dx - 6}`} c={INK} w={1.2} /><Res x={rx} y={y} w={rl} /><Cap x={X + dx - 12} y={y} h={20} /><Gnd x={X + dx - 12} y={y + 20} /><T x={X + 11} y={y - 14} a="middle" s={10} c={INK}>{`${w.k}×`}</T>{i === 0 && <><T x={rx + rl / 2} y={y - 9} a="middle" s={10}>{`${n0(R1)} Ω`}</T><T x={X + dx - 22} y={y + 21} a="end" s={10}>{`${n0(C1)} fF`}</T></>}<circle cx={X + dx - 12} cy={y} r={3} fill={w.n > 1 ? cols(g) : "var(--s2)"} /></g>); });
      const xt = Math.max(s.half * s.dt, w.budget * 1.08), X = lin(0, xt / 1000, 40, W - 12, 6), Y = lin(0, s.high, H - 40, sch + 26, 3), mid = Y(s.high / 2);
      const path = (j: number): Pt[] => { const p: Pt[] = [[X(0), Y(s.v[j])]]; for (let f = 0; f < s.half; f++) p.push([X(((f + 1) * s.dt) / 1000), Y(Math.min(s.high * 1.02, s.v[f * s.nodes + j]))]); p.push([X.r[1], p[p.length - 1][1]]); return p; };
      const far = (g: number) => g * s.per + s.per - 1, bx = X(w.budget / 1000), db = X(w.designBudget / 1000);
      return <><Box x={4} y={y - 14} w={30} h={28} s={9.5}>DFF</Box><Box x={W - 40} y={y - 14} w={36} h={28} s={9.5}>{w.low ? "SA" : "DFF"}</Box>{o}<Ln d={`M34 ${y}H40M${x1 - 6} ${y}H${W - 40}`} c={INK} w={1.2} />
        <T x={4} y={y + 58} s={10.5}>{wn}</T><T x={W - 4} y={y + 58} a="end" s={10.5}>{`${w.route.layer}, ${n0(base.r)} Ω/mm, ${n0(base.c)} fF/mm`}</T><Ln d={`M0 ${sch - 12}H${W}`} c={RULE} />
        <Axes x={X} y={Y} xl="Time from the launching edge, ns" yl="Voltage, V" /><rect x={bx} y={Y.r[1]} width={Math.max(0, X.r[1] - bx)} height={Y.r[0] - Y.r[1]} fill="var(--danger)" opacity={0.07} />
        <Ln d={`M${X.r[0]} ${mid}H${X.r[1]}`} c={INK3} dash="3 3" /><Ln d={curve([[X(0), Y(0)] as Pt, ...Array.from({ length: s.half }, (_, f) => [X(((f + 1) * s.dt) / 1000), Y(Math.min(1, s.input[f] / q.vdd) * s.high)] as Pt), [X.r[1], Y(s.high)]])} c={INK3} w={1.2} />
        {Array.from({ length: w.n }, (_, g) => (w.n <= 8 || g === w.n - 1 || g % Math.ceil(w.n / 6) === 0 ? <Ln key={g} d={curve(path(far(g)))} c={w.n > 1 ? cols(g) : "var(--s2)"} w={g === w.n - 1 ? 2.2 : 1.3} /> : null))}
        {bx < X.r[1] && <><Ln d={`M${bx} ${Y.r[1] - 4}V${Y.r[0]}`} c="var(--danger)" w={1.4} /><T x={bx - 5} y={Y.r[0] - 8} a="end" s={10.5} c="var(--danger)" halo>{`allowed ${n0(w.budget)} ps`}</T></>}
        {Math.abs(w.design - w.period) > 1 && db > X.r[0] && <><Ln d={`M${db} ${Y.r[1]}V${Y.r[0]}`} c={INK3} dash="4 3" /><T x={db + 4} y={Y.r[1] + 12} s={10} c={INK3} halo>{`sized for ${n0(w.designBudget)} ps`}</T></>}
        {Number.isFinite(s.rise) && <><Dim x1={X(0.01)} y1={mid + 16} x2={X(s.rise / 1000)} y2={mid + 16} label={`${n0(s.rise)} ps`} side={14} c={ok ? INK2 : "var(--danger)"} /><circle cx={X(s.rise / 1000)} cy={mid} r={3.2} fill={INK} stroke={BG} /></>}</>;
    }} />;
}

/** Delay against length at the slow corner, bare and repeated, with the clock's limit and the operating point. */
function Reach({ w, slow }: { w: WireSetup; slow: boolean }) {
  const q = slow ? w.ss : w.tt, base = slow ? w.slow : w.typical, seg = w.mm / w.n, at = Array.from({ length: 15 }, (_, i) => 1 + i), now = run(q, base).delay, rep = w.low || w.n < 2 ? null : at.map((mm) => run(q, { ...base, mm, n: Math.max(1, Math.round(mm / seg)) }).delay), bare = at.map((mm) => run(q, { ...base, mm, n: 1 }).delay), hand = at.map((mm) => lineDelay(base.r, base.c, mm)), max = Math.max(w.budget * 1.25, 1.5 * (Number.isFinite(now) ? now : 0)), y = max;
  const slope = rep ? (rep[14] - rep[6]) / 8 : null, reach = slope && Number.isFinite(slope) ? (w.budget / (rep![14] / 15)) : null;
  return <Plate n={3} height={300} title={`Delay against length, ${slow ? "slow corner with neighbours opposed" : "typical corner with quiet neighbours"}`}
    caption={<>Without repeaters resistance and capacitance both grow with length, so delay grows with its square. {slope ? `Repeaters every ${s3(seg)} mm make it linear, ${n0(slope)} ps/mm. ` : ""}{reach ? `One bus clock reaches ${s3(reach)} mm.` : ""}</>}
    draw={(W, H) => { const x = lin(0, 15, 50, W - 14, 5), Y = lin(0, y / 1000, H - 40, 26, 5), P = (v: number[]): Pt[] => [[x(0), Y(0)] as Pt, ...v.map((d, i) => [x(at[i]), Y(Math.min(d, y * 1.4) / 1000)] as Pt)], id = "reach"; return <><defs><clipPath id={id}><rect x={50} y={26} width={W - 64} height={H - 66} /></clipPath></defs><Axes x={x} y={Y} xl="Length, mm" yl="Delay to half swing, ns" />
      <g clipPath={`url(#${id})`}><Ln d={curve(P(hand))} c={INK3} dash="3 3" w={1.3} /><Ln d={curve(P(bare))} c="var(--s2)" w={1.8} />{rep && <Ln d={curve(P(rep))} c="var(--s1)" w={2.2} />}</g>
      <Ln d={`M50 ${Y(w.budget / 1000)}H${W - 14}`} c="var(--danger)" w={1.3} /><T x={W - 16} y={Y(w.budget / 1000) - 5} a="end" s={10.5} c="var(--danger)" halo>{`allowed, ${n0(w.budget)} ps`}</T>
      {/* Each line is named where it leaves the plot, so no pointer crosses another line. */}
      {(() => { const end = (d: number[]) => { const i = d.findIndex((v) => v > y * 0.97), k = i < 0 ? d.length - 1 : i, u = i > 0 ? (y * 0.97 - d[i - 1]) / (d[i] - d[i - 1]) : 1; return { x: i > 0 ? x(at[i - 1] + u * (at[i] - at[i - 1])) : x(at[k]), y: Y(Math.min(d[k], y * 0.97) / 1000) }; }, b = end(bare), h = end(hand), left = b.x <= h.x ? b : h, right = left === b ? h : b, names = left === b ? ["one driver", "wire alone"] : ["wire alone", "one driver"];
        return <><T x={left.x - 7} y={left.y + 13} a="end" halo>{names[0]}</T><T x={right.x + 8} y={right.y + 13} halo>{names[1]}</T></>; })()}
      {rep && <T x={x(14.6)} y={Y(Math.min(rep[8], y) / 1000) + 24} a="end" c="var(--s1)" halo>{`${w.k}× repeater every ${s3(seg)} mm`}</T>}
      {Number.isFinite(now) && <><circle cx={x(w.mm)} cy={Y(now / 1000)} r={4.5} fill="var(--s1)" stroke={BG} strokeWidth={1.5} /><T x={x(w.mm) + 9} y={Y(now / 1000) + 17} c={INK} b halo>{`this bus: ${s3(w.mm)} mm, ${n0(now)} ps`}</T></>}</>; }} />;
}

/** Energy of one bit over the whole route in this step's own solver: wire, repeaters and the clocked ends. */
export function energy(ctx: Ctx, w: WireSetup) {
  const v = w.tt.vdd, t = run(w.tt, w.typical), wire = ((w.quiet * w.mm * v * (w.low ? SWING : v)) / 4) * w.stages, drivers = Math.max(0, t.fjPerBit * w.stages - wire), ends: number = w.low ? ctx.data.comparator_fj[w.key] * w.stages : (w.key === "45" ? 7.2 : 1.42) * (w.stages + 1);
  return { wire, drivers, ends, all: wire + drivers + ends, delay: t.delay };
}

export function WireSheet({ ctx, o, w }: { ctx: Ctx; o: Opt; w: WireSetup }) {
  const slow = o.when === "slow", b = busOf(ctx, w), e = energy(ctx, w), s = run(w.ss, w.slow), where = busLayers(ctx).name;
  return <Sheet>
    {b && <p className="text-[13px] text-ink">{`${n0(b.lanes)} wires on ${where} ${b.edge ? b.sides > 1 ? `start under the HBM on ${b.sides} sides of the die, ${s3(b.edge)} mm together` : `cross the ${s3(b.edge)} mm die edge where the HBM controllers sit` : "form the bus"}, each at ${n0(b.rate * 1000)} Mb/s: ${s3(b.tb)} TB/s. A bit of random data costs ${n0(b.fj)} fJ over ${s3(w.full)} mm. The run charges ${n0(b.run)} fJ for each bit HBM delivers, ${s3(b.mj)} mJ per token.`}{b.room && b.lanes > 1.02 * b.room ? <span className="text-warn">{` Half the tracks at that edge hold only ${n0(b.room)}, so the run counts wires that do not fit.`}</span> : null}</p>}
    {w.borrowed && <p className="text-[13px] text-ink-2">No wire of ASAP5 was solved. The chip borrows 7 nm's, and those are drawn; only its clock, its lanes and the energy the engine charges are the 5 nm chip's.</p>}
    <Pair cols="grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]"><Stack w={w} /><Lane w={w} slow={slow} /></Pair>
    <Pair cols="grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]"><Reach w={w} slow={slow} />
      <Table title="Moving a bit on a die" head={["", "fJ per bit per mm", "ps per mm"]} rows={[
        { on: true, cells: [`This wire: ${w.node.label}, ${w.tt.vdd} V, solved here`, s3(e.all / w.full), Number.isFinite(e.delay) ? n0(e.delay / w.mm) : "–"] },
        ...(b ? [{ cells: ["The engine's price for the bus", s3(b.fj / w.full), "–"] }] : []),
        { cells: ["The same, slow corner, neighbours opposed", "–", Number.isFinite(s.delay) ? n0(s.delay / w.mm) : "–"] },
        { cells: ["NVIDIA, Dally, CACM 2022, node not stated", "30", "400"] },
        { cells: ["Twente, JSSC 2010, 90 nm, low swing over 10 mm at 2 Gb/s", "28", "–"] },
        { cells: ["NVIDIA, ISSCC 2016, 16 nm, charge-recycling bus, 1.7 to 2.6 Gb/s", "6.5 to 23.3", "–"] }]}
        note={b ? `The bus is busy for ${(100 * b.busy).toFixed(0)}% of the step${b.edge ? ` and carries ${s3((b.tb * 1000) / b.edge)} GB/s for each millimetre of die edge` : ""}. Wires per edge, not transistors per area, set how many bytes reach the arrays.` : undefined} /></Pair>
  </Sheet>;
}

