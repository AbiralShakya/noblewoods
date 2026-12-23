import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { pick, waves } from "../scenes/lowswing";
import { sigmas, tail } from "../scenes/vlsi";
import { Axes, BG, Box, Cap, Dim, Gnd, INK, INK2, INK3, Inv, Lead, Ln, Mos, Pair, Plate, type Pt, RULE, Res, Sheet, T, Table, Vdd, curve, lin, n0, s3 } from "./circuitkit";
import { busOf, setup as wireSetup } from "./wire";

export const LENGTHS: Array<[number, string]> = [[0, "Hybrid bond, 9 µm"], [1.8125, "Wire, 1.81 mm"], [3.625, "Wire, 3.63 mm"], [7.25, "Wire, 7.25 mm"], [14.5, "Wire, 14.5 mm"]];
const REACH = 0.99999;
/** Energy per bit of both links at this activity, in fJ. Every term is a solved charge times the supply. */
export function price(d: any, o: Opt, node = Number(o.node), L = Number(o.length)) {
  const s: any = pick(d, node, L, o.swing, o.size), a = o.activity, k = s.link, h = s.hops, sum = (x: number[]) => h * (x[0] + a * x[1]);
  const wire = sum(k.wire), driver = sum(k.driver), latch = sum(k.latch) + sum(k.sr), clock = sum(k.clock), flop = d.flop_fj[node] * h;
  return { ...s, wire, driver, latch, clock, low: wire + driver + latch + clock, flop, full_fj: a * s.full.toggle_fj + s.full.leak_fj + flop };
}
export function margins(s: any, o: Opt, lanes: number) {
  const m = s.link.margin_slow_mv, noise = 8, ref = 0.1 * o.swing * 500, left = m - noise - ref, z = left / s.offset.sigma_mv, count = lanes * s.hops, need = sigmas((1 - REACH) / count), y = z > 0 ? Math.exp(-count * tail(z)) : 0;
  return { m, noise, ref, left, z, need, count, y, ok: z >= need && s.link.errors === 0 };
}
/** L* = E_clk / ((a/2) c V (V (1 + o) - V_sw)): the clocked energy both ends pay, over what each mm saves. */
export function breakEven(d: any, o: Opt) {
  const node = Number(o.node), V = d.supply[node], w = d.wire[node], c = w.cg + 2 * w.cc, one = price(d, o, node, 1.8125), full = d.full.find((x: any) => x.node === node && x.length === 7.25), over = full.toggle_fj / (0.5 * c * 7.25 * V * V) - 1;
  const clk = one.link.latch[0] + one.link.clock[0] + one.link.sr[0] + one.link.wire[0] + one.link.driver[0] - d.flop_fj[node];
  return { clk, c, over, V, L: clk / ((o.activity / 2) * c * V * (V * (1 + over) - o.swing)) };
}
/** Where the solved energies cross, by straight lines between the solved lengths. Null when they do not by 14.5 mm. */
export function crossing(d: any, o: Opt): number | null {
  const xs = LENGTHS.map((x) => x[0]), g = xs.map((L) => { const p = price(d, o, Number(o.node), L); return p.low - p.full_fj; });
  for (let i = 1; i < xs.length; i++) if (g[i - 1] > 0 && g[i] <= 0) return xs[i - 1] + ((xs[i] - xs[i - 1]) * g[i - 1]) / (g[i - 1] - g[i]);
  return g[0] <= 0 ? 0 : null;
}
/** The chip's bus sent at low swing: energy solved at the clock nearest the bus's own, and half the lanes, since every lane needs a shield. */
export function onBus(ctx: Ctx, o: Opt) {
  const wire = { ...ctx, data: ctx.all.wire }, w = wireSetup(wire, { layer: "", repeaters: "chip", swing: "full" }), b = busOf(wire, w), d = ctx.data.hops ? ctx.data : ctx.all.lowswing; if (!b) return null; const slow = w.period > 2500, node = w.key === "45" ? 45 : 7, base = { ...o, node, size: node === 45 ? 2.5 : 28, swing: 0.3, activity: 0.5 };
  const fj: number = slow || node === 7 ? price(d, base, node, 7.25).low : d.twice[1].fj; return { ...b, w, slow, lowFj: fj, lowMj: (b.mj * fj) / b.fj, lowTb: b.tb / 2 };
}

/** The solved netlist: two NMOS and their gate drivers, the shielded wire, and the p-input StrongARM with its hold latch. */
function Schematic({ d, o, s }: { d: any; o: Opt; s: any }) {
  const node = Number(o.node), um = node === 45, SA = d.latch[node], tx = d.tx[node], bond = s.link.hop === 0, m = o.size, W = (v: number) => (um ? s3(v) : String(Math.max(1, Math.round(v)))), upW = bond ? (um ? 0.415 : 3) : tx.up;
  const one = (w: number) => w >= 850;
  return <Plate n={1} height={(w) => (one(w) ? 318 : 560)} title={`The low-swing link as solved: ${um ? "gate widths in µm, L = 0.05 µm, FreePDK45" : "fins per device, L = 20 nm, ASAP7"}`}
    caption={<>Two n-type devices drive the line between ground and {s3(o.swing)} V, so no p-type device has to pass a level that low. The comparator is a StrongARM with p-type inputs, since the line sits near ground. While clkb is high the four reset devices hold dp, dn, op and on at ground. When clkb falls the input pair steers the tail current, and the cross-coupled pairs finish the decision. The strobe buffer is {um ? `${s3(SA.buf * m)}` : `${SA.buf}`} unit inverters.</>}
    draw={(w) => {
      const wide = one(w), k = 1, wireW = wide ? Math.min(250, w - 640) : Math.max(150, w - 330), ax = wide ? 0 : Math.max(0, (w - 210 - wireW - 60) / 2), ay = wide ? 66 : 34, sx = wide ? 212 + wireW + 14 : Math.max(0, (w - 410) / 2), sy = wide ? 20 : 300, cx = sx + 176, G: ReactElement[] = []; void k;
      const line = (dd: string, key: string, c = INK, dash?: string) => G.push(<Ln key={`ln-${key}`} d={dd} c={c} w={1.2} dash={dash} />), dot = (x: number, y: number) => G.push(<circle key={`dot${x},${y}`} cx={x} cy={y} r={2.3} fill={INK} />), nm = (x: number, y: number, t: string, a: "start" | "middle" | "end" = "start") => G.push(<T key={`n${t}${x},${y}`} x={x} y={y} a={a} s={10.5} c="var(--s1)" halo>{t}</T>), hop = (y: number) => `V${y - 4}a4 4 0 0 1 0 8`;
      // transmitter
      const u = ay + 40, l = ay + 142, mid = ay + 91, X = ax + 26; line(`M${X - 22} ${mid}H${X}V${u}H${X + 14}M${X} ${mid}V${l}H${X + 58}`, "tx"); dot(X, mid); nm(X - 24, mid - 6, "din");
      G.push(<Inv key="i1" x={X + 14} y={u} />, <Inv key="i2" x={X + 58} y={u} />, <Inv key="i3" x={X + 58} y={l} />); line(`M${X + 35} ${u}H${X + 58}M${X + 79} ${u}H${X + 112}M${X + 79} ${l}H${X + 112}`, "tx2"); nm(X + 84, u - 6, "up"); nm(X + 84, l - 6, "dn");
      G.push(<Mos key="mu" x={X + 112} y={u} name={W(upW)} />, <Mos key="md" x={X + 112} y={l} name={W(upW)} />, <Vdd key="vs" x={X + 128} y={u - 14} t={`${s3(o.swing)} V`} />, <Gnd key="g1" x={X + 128} y={l + 14} />); line(`M${X + 128} ${u + 14}V${l - 14}M${X + 128} ${mid}H${X + 164}`, "near"); dot(X + 128, mid); nm(X + 136, mid - 6, "near");
      // wire between grounded shields
      const a = X + 164, e = a + wireW; if (bond) { line(`M${a} ${mid}H${e}`, "bond"); G.push(<Cap key="bondcap" x={(a + e) / 2} y={mid} h={26} />, <Gnd key="bondgnd" x={(a + e) / 2} y={mid + 26} />, <T key="tb" x={(a + e) / 2} y={mid - 10} a="middle" s={10.5}>{`9 µm bond and ESD, ${s3(d.bond_ff)} fF`}</T>); }
      else { const c = d.wire[node], rw = 36, n = 3, st = wireW / n, top = mid - 42, bot = mid + 42; for (let i = 0; i < n; i++) { const p = a + i * st; line(`M${p} ${mid}H${p + (st - rw) / 2 - 4}M${p + (st + rw) / 2 - 4} ${mid}H${p + st}`, `w${i}`); G.push(<Res key={`res${i}`} x={p + (st - rw) / 2 - 4} y={mid} w={rw} />, <Cap key={`cu${i}`} x={p + st - 9} y={top} h={42} c={INK2} />, <Cap key={`cd${i}`} x={p + st - 9} y={mid} h={42} c={INK2} />); }
        G.push(<rect key="shield1" x={a + 6} y={top - 6} width={wireW - 8} height={6} fill="var(--ink-3)" opacity={0.6} />, <rect key="shield2" x={a + 6} y={bot} width={wireW - 8} height={6} fill="var(--ink-3)" opacity={0.6} />, <T key="t1" x={a + wireW / 2} y={top - 26} a="middle" s={10.5} c={INK}>{`${s3(s.link.hop)} mm of ${c.layer.split(",")[0]}${s.hops > 1 ? `, one of ${s.hops} stages` : ""}`}</T>, <T key="t2" x={a + wireW / 2} y={top - 12} a="middle" s={10.5}>shield, grounded</T>, <T key="t3" x={a + wireW / 2} y={bot + 20} a="middle" s={10.5}>{`${n0(c.r * s.link.hop)} Ω, ${n0((c.cg + 2 * c.cc) * s.link.hop)} fF`}</T>); }
      const iy = sy + 86; if (wide) line(`M${e} ${mid}V${iy}H${cx - 86}`, "far"); else { line(`M${e} ${mid}h10V${sy - 26}H${sx + 6}V${iy}H${cx - 86}`, "far"); } nm(wide ? e + 6 : sx + 12, iy - 6, "far");
      // comparator
      const L = cx - 70, R = cx + 70, ty = sy + 36; G.push(<Vdd key="v" x={cx} y={ty - 14} t={`${d.supply[node]} V`} />, <Mos key="tail" x={cx - 16} y={ty} p name={W(SA.tail * m)} />, <Inv key="cb" x={cx - 66} y={ty} k={0.9} />); line(`M${cx - 88} ${ty}H${cx - 66}M${cx - 47} ${ty}H${cx - 16}M${cx} ${ty + 14}V${ty + 24}M${L} ${iy - 14}V${ty + 24}H${R}V${iy - 14}`, "tail"); nm(cx - 90, ty + 4, "clk", "end"); nm(cx - 44, ty - 6, "clkb"); nm(cx + 5, ty + 22, "tail");
      G.push(<Mos key="ip" x={L - 16} y={iy} p size={W(SA.inp * m)} />, <Mos key="in" x={R + 16} y={iy} p flip size={W(SA.inp * m)} />); line(`M${R + 16} ${iy}H${R + 40}`, "vr"); nm(R + 44, iy + 4, `vref, ${s3(o.swing / 2)} V`);
      const py = iy + 54, ny = py + 56, x1 = py + 25, x2 = py + 33; G.push(<Mos key="pp" x={L + 16} y={py} p flip size={W(SA.ccp * m)} />, <Mos key="pn" x={R - 16} y={py} p size={W(SA.ccp * m)} />, <Mos key="np" x={L + 16} y={ny} flip size={W(SA.ccn * m)} />, <Mos key="nn" x={R - 16} y={ny} size={W(SA.ccn * m)} />, <Gnd key="g2" x={L} y={ny + 14} />, <Gnd key="g3" x={R} y={ny + 14} />);
      line(`M${L} ${iy + 14}V${py - 14}M${R} ${iy + 14}V${py - 14}M${L} ${py + 14}V${ny - 14}M${R} ${py + 14}V${ny - 14}`, "cols"); const gl = L + 22, gr = R - 22; line(`M${L + 16} ${py}H${gl}${hop(x2)}V${ny}H${L + 16}M${R - 16} ${py}H${gr}${hop(x1)}V${ny}H${R - 16}`, "gates"); line(`M${gl} ${x1}H${R}M${gr} ${x2}H${L}`, "cross"); [[gl, x1], [R, x1], [gr, x2], [L, x2]].forEach(([p, q]) => dot(p, q)); nm(L - 5, iy + 24, "dp", "end"); nm(R + 5, iy + 24, "dn"); nm(L - 5, x2 - 2, "op", "end"); nm(R + 5, x1 - 5, "on");
      const rs = (px: number, y: number, at: number, flip: boolean, key: string) => { G.push(<Mos key={key} x={px + (flip ? 16 : -16)} y={y} flip={flip} />, <Gnd key={`g${key}`} x={px} y={y + 14} />); line(`M${px} ${y - 14}V${at}H${flip ? R : L}`, `l${key}`); dot(flip ? R : L, at); }; const ol = L - 52, or = R + 52; rs(ol, iy + 50, iy + 30, false, "r1"); rs(or, iy + 50, iy + 30, true, "r2"); rs(ol, ny + 4, x2 + 4, false, "r3"); rs(or, ny + 4, x2 + 4, true, "r4");
      G.push(<T key="rl" x={ol - 19} y={iy + 54} a="end" s={10} c="var(--s1)">clkb</T>, <T key="rl2" x={ol - 19} y={ny + 8} a="end" s={10} c="var(--s1)">clkb</T>, <T key="rr" x={or + 19} y={iy + 54} s={10} c="var(--s1)">clkb</T>, <T key="rr2" x={or + 19} y={ny + 8} s={10} c="var(--s1)">clkb</T>, <T key="rw" x={ol + 4} y={ny + 38} a="middle" s={10}>{`resets ${W(SA.pre)}`}</T>);
      const by = ny + 24, bx = or + 52; line(`M${gr} ${ny}V${by + 14}H${bx}M${R} ${x1}H${bx - 8}V${by}H${bx}`, "q"); G.push(<Box key="sr" x={bx} y={by - 8} w={46} h={30} s={9.5}>2 NOR2</Box>); dot(gr, ny); line(`M${bx + 46} ${by + 6}h8`, "qo"); nm(bx + 50, by - 1, "q");
      return <>{G}{wide && <Ln d={`M${sx + 2} 6V${300}`} c={RULE} dash="3 4" />}</>;
    }} />;
}

/** The solved nodes against time, each lane on its own voltage scale. */
function Timing({ d, o, s }: { d: any; o: Opt; s: any }) {
  const node = Number(o.node), v = d.supply[node], t: number[] = d.t[node], wl = waves(d, s.link) as Record<string, number[]>, per = d.period_ps, low = o.swing;
  const lanes: Array<{ name: string; h: number; top: number; parts: Array<[string, string, string?]>; ref?: number }> = [{ name: "din", h: 24, top: v, parts: [["din", INK]] }, { name: "line", h: 86, top: low * 1.12, parts: [["near", "var(--s1)", "near"], ["far", "var(--s2)", "far"]], ref: low / 2 }, { name: "clkb", h: 24, top: v, parts: [["clkb", INK]] }, { name: "dp, dn", h: 34, top: v, parts: [["dp", "var(--s3)"], ["dn", "var(--s7)"]] }, { name: "op, on", h: 34, top: v, parts: [["op", "var(--s3)"], ["on", "var(--s7)"]] }, { name: "q", h: 24, top: v, parts: [["q", INK]] }];
  const H = 30 + lanes.reduce((a, l) => a + l.h + 14, 0) + 34, end = Math.min(t[t.length - 1], 2 * per + 420);
  return <Plate n={2} height={H} title={`Solved node voltages over two bits at a ${n0(per)} ps clock, typical corner`}
    caption={<>The line rises toward {s3(low)} V through its own resistance and reaches half swing {n0(s.link.half_ps)} ps after launch{s.link.hop ? ` at ${s3(s.link.hop)} mm` : ""}. The comparator samples it one clock after launch and decides in {s.link.decide_ps ? `${s3(s.link.decide_ps)} ps` : "no time solved"}. It is reset and fired on every clock, so it uses the same energy for a bit that does not change.</>}
    draw={(w) => {
      const x = lin(0, end / 1000, 54, w - 14, 6), out: ReactElement[] = []; let y = 26; const strobes = [per, 2 * per].filter((q) => q < end);
      for (const l of lanes) { const Y = lin(0, l.top, y + l.h, y), pts = (k: string): Pt[] => t.flatMap((q, i) => (q >= 0 && q <= end ? [[x(q / 1000), Y(wl[k][i])] as Pt] : [])); out.push(<g key={l.name}><Ln d={`M54 ${y + l.h}H${w - 14}`} c={RULE} /><T x={46} y={y + l.h / 2 + 4} a="end" s={10.5} c={INK}>{l.name}</T>{l.ref ? <><Ln d={`M54 ${Y(l.ref)}H${w - 14}`} c={INK3} dash="4 3" /><T x={w - 16} y={Y(l.ref) + 12} a="end" s={10} c={INK3} halo>{`vref ${s3(l.ref)} V`}</T></> : null}{l.parts.map(([k, c]) => <Ln key={k} d={curve(pts(k))} c={c} w={1.6} />)}
        {l.ref && strobes[0] ? <><Dim x1={x(strobes[0] / 1000) + 9} y1={Y(l.ref)} x2={x(strobes[0] / 1000) + 9} y2={Y(at(t, wl.far, strobes[0]))} label={`${n0(1000 * (at(t, wl.far, strobes[0]) - l.ref))} mV`} side={7} />{s.link.half_ps > 300 && <Dim x1={x(0.05)} y1={Y(l.ref)} x2={x((s.link.half_ps + (node === 45 ? 50 : 30)) / 1000)} y2={Y(l.ref)} label={`${n0(s.link.half_ps)} ps`} side={-5} />}</> : null}{l.name === "line" && <><T x={x(0.42)} y={Y(low * 0.99) - 4} s={10} c="var(--s1)" halo>near</T><T x={x((s.link.half_ps + 380) / 1000)} y={Y(low * 0.62) + 12} s={10} c="var(--s2)" halo>far</T></>}</g>); y += l.h + 14; }
      return <>{out}{strobes.map((q, i) => <g key={q}><Ln d={`M${x(q / 1000)} 20V${y}`} c="var(--danger)" dash="2 3" w={1.1} /><T x={x(q / 1000)} y={14} a="middle" s={10.5} c="var(--danger)">{`strobe ${i + 1}`}</T></g>)}<Ln d={`M54 ${y}H${w - 14}${x.ticks.map((q) => `M${x(q)} ${y}v4`).join("")}`} c={INK3} />{x.ticks.map((q) => <T key={q} x={x(q)} y={y + 15} a="middle" s={10.5} c={INK3}>{s3(q)}</T>)}<T x={(54 + w) / 2} y={y + 30} a="middle">Time, ns</T></>;
    }} />;
}
const at = (t: number[], y: number[], q: number) => { let i = t.findIndex((v) => v >= q); if (i < 1) i = 1; return y[i - 1] + ((y[i] - y[i - 1]) * (q - t[i - 1])) / (t[i] - t[i - 1]); };

function Energy({ d, o, s }: { d: any; o: Opt; s: any }) {
  const xs = LENGTHS.map((l) => l[0]), P = xs.map((L) => price(d, o, Number(o.node), L)), top = Math.max(...P.map((p) => Math.max(p.low, p.full_fj))) * 1.06, cross = crossing(d, o), L = Number(o.length), b = breakEven(d, o);
  return <Plate n={3} height={300} title={`Energy per bit against length, ${Math.round(100 * o.activity)}% of bits changing`}
    caption={<>The low-swing line starts at {n0(P[0].low)} fJ, the clocked comparator, its strobe buffer and hold latch. Each millimetre then costs {s3((P[3].low - P[0].low) / 7.25)} fJ against {s3((P[3].full_fj - P[0].full_fj) / 7.25)} fJ at full swing. {cross ? `They cross at ${s3(cross)} mm, and the formula with one stage gives ${s3(b.L)} mm.` : cross === 0 ? "Low swing costs less at every length." : "They do not cross by 14.5 mm."} Dots are solved links.</>}
    draw={(w, h) => { const x = lin(0, 15, 50, w - 14, 5), y = lin(0, top, h - 40, 26, 5), along = (q: number) => { const i = Math.max(1, xs.findIndex((v) => v >= q)); return P[i - 1].low + ((P[i].low - P[i - 1].low) * (q - xs[i - 1])) / (xs[i] - xs[i - 1]); }, ln = (f: (p: any) => number): Pt[] => xs.map((q, i) => [x(q), y(f(P[i]))]); return <><Axes x={x} y={y} xl="Length, mm" yl="Energy, fJ per bit" /><Ln d={curve(ln((p) => p.full_fj))} c="var(--s1)" w={2} /><Ln d={curve(ln((p) => p.low))} c="var(--s2)" w={2} />{xs.map((q, i) => <g key={q}><circle cx={x(q)} cy={y(P[i].full_fj)} r={q === L ? 4.5 : 2.8} fill="var(--s1)" stroke={BG} /><circle cx={x(q)} cy={y(P[i].low)} r={q === L ? 4.5 : 2.8} fill="var(--s2)" stroke={BG} /></g>)}
      <T x={x(11.6)} y={y(P[3].full_fj + (P[4].full_fj - P[3].full_fj) * 0.6) - 12} a="end" c="var(--s1)">full swing, repeated</T><T x={x(11.4)} y={y(P[3].low + (P[4].low - P[3].low) * 0.57) + 20} a="start" c="var(--s2)">low swing</T>
      {cross ? <Lead x={x(cross)} y={y(along(cross))} tx={x(cross) + 10} ty={y(top * 0.9)}>{`break-even ${s3(cross)} mm`}</Lead> : null}{L > 0 && <Ln d={`M${x(L)} ${y(s.low)}V${y(s.full_fj)}`} c={INK3} dash="2 3" />}</>; }} />;
}

export function LowSwingSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const d = ctx.data, s = price(d, o), bus = onBus(ctx, o), lanes = bus ? bus.lanes : 27168, m = margins(s, o, lanes), mm = Number(o.length), rows: Array<{ on?: boolean; cells: ReactElement[] | string[] }> = [];
  if (bus) rows.push({ on: true, cells: ["Full swing, as built", n0(bus.fj), n0(bus.lanes), `${s3(bus.tb)} TB/s`, s3(bus.mj)] }, { cells: [`300 mV, a shield per lane${bus.slow ? "" : ", two stages"}`, n0(bus.lowFj), n0(bus.lanes / 2), `${s3(bus.lowTb)} TB/s`, s3(bus.lowMj)] });
  return <Sheet>
    <p className="text-[13px] text-ink">{`${mm ? `${s3(mm)} mm` : "A hybrid bond"} at ${Math.round(100 * o.activity)}% activity: ${n0(s.low)} fJ per bit at ${s3(o.swing)} V swing, ${n0(s.full_fj)} fJ at full swing with its flip-flop.`}{m.ok ? <span className="text-ink-2">{` At the slow corner ${s3(m.left)} mV of margin remain, ${s3(m.z)} sigma of comparator offset, and ${s3(m.need)} are needed.`}</span> : <span className="text-warn">{s.link.errors ? ` ${s.link.errors} of 8 bits are read wrong at this swing and size.` : ` At the slow corner ${s3(m.left)} mV of margin remain, ${s3(m.z)} sigma of comparator offset. ${s3(m.need)} are needed, so some of ${n0(m.count)} comparators would fail.`}</span>}</p>
    <Schematic d={d} o={o} s={s} />
    <Pair cols="grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]"><Timing d={d} o={o} s={s} /><Energy d={d} o={o} s={s} /></Pair>
    <Pair cols="grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
      <Table title="This chip's HBM bus sent both ways" head={["", "fJ per bit", "Lanes", "Bandwidth", "mJ per token"]} rows={rows as any} note={bus ? `The shields take half the tracks at the die edge. A bus of 0.564 TB/s, measured by running this chip's bus at the array clock, gives 260.3 tok/s against 263.0. The saving is ${s3(bus.mj - bus.lowMj)} mJ per token of ${n0((ctx.run!.summary.j_per_token ?? 0) * 1000)}. The engine keeps full swing.` : "Waiting for the first run."} />
      <Table title="Published links" head={["", "fJ per bit per mm"]} rows={[{ on: true, cells: [`This link, ${o.node} nm, solved${mm ? "" : " (choose a wire)"}`, mm ? s3(s.low / mm) : "–"] }, { cells: ["Twente, JSSC 2010, 90 nm, capacitive driver, 10 mm, 2 Gb/s", "28"] }, { cells: ["MIT, DATE 2013, 45 nm SOI, self-resetting repeaters, 4.1 Gb/s", "40.4"] }, { cells: ["NVIDIA, ISSCC 2016, 16 nm, charge-recycling bus", "6.5 to 23.3"] }]} note="Published values are measured silicon and include their receivers. NVIDIA's bus stacks two supply halves, so each charge is used twice." /></Pair>
  </Sheet>;
}

