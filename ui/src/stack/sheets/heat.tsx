import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { hbmSides, plan as die, powers } from "../scenes/floorplan";
import { collapse, droopMap, packageCase, padSpacing, solveHeat, type Bond, type HeatResult, type PackageIn } from "../scenes/heatsolve";
import { Axes, Fig, Sheet, T, Table, card, line, scales, type Axis } from "./mem";

const W = 600, N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const BONDS: Bond[] = ["side", "micro", "hybrid"], NAME: Record<Bond, string> = { side: "Side by side, 2.5D", micro: "HBM on the die, 3D", hybrid: "SRAM die bonded, 3D" }, KIND: Record<Bond, string> = { side: "interposer_25d", micro: "microbump_3d", hybrid: "hybrid_bond_3d" };
export const bondOf = (ctx: Ctx): Bond => { const k = ctx.get<string>("package.kind", ""); return k === KIND.micro ? "micro" : k === KIND.hybrid ? "hybrid" : "side"; };
const DATA = (ctx: Ctx) => ctx.all.heat;

/** Conductivity of the bond layer where the measured or drawn bond is asked for in place of the materials file. */
function bondK(d: any, b: Bond, o: Opt): number | undefined { if (o.bond === "file") return undefined; if (b === "micro") return d.bond_um.micro / d.ibm.r; const p = d.pads.hybrid, f = (p.pad_um / p.pitch_um) ** 2; return f * d.materials.copper + (1 - f) * d.materials.sio2; }
type Box = { x: number; y: number; w: number; h: number };
export interface Solved { r: HeatResult; logic: number; memory: number; watts: number; die: Box; hbm: Box[]; hbmC: number; ambient: number; hot: { i: number; j: number; t: number } }
function peak(r: HeatResult, z: number, b: Box) { let m = { i: 0, j: 0, t: NaN }; for (let j = 0; j < r.ny; j++) for (let i = 0; i < r.nx; i++) if (r.xs[i] > b.x && r.xs[i] < b.x + b.w && r.ys[j] > b.y && r.ys[j] < b.y + b.h) { const t = r.t[(z * r.ny + j) * r.nx + i]; if (!(t <= m.t)) m = { i, j, t }; } return m; }
const memo = new Map<string, Solved>();
/** The package solved with this run's power, block by block. */
export function solve(ctx: Ctx, o: Opt, b: Bond): Solved | null {
  const d = DATA(ctx); if (!d?.materials) return null; const p = ctx.run && die(ctx); if (!p) return null; const w = powers(ctx, d.hbm_standby_w), S = p.side, A = p.blocks, n = w.stacks, each = w.hbm / n, sides = hbmSides(ctx), k = bondK(d, b, o), cooler = d.coolers[o.cooler];
  const per: Record<string, [number, number]> = { int8: [w.mxu, A.mxu], bf16: [w.mxu, A.mxu], vpu: [w.vpu, A.vpu], local: [w.local, A.local], sram: [w.sram, A.sram], ctrl: [w.ctrl, A.ctrl] };
  const blocks = p.rects.map((q) => ({ x: q.x, y: q.y, w: q.w, h: q.h, p: per[q.key][1] ? (per[q.key][0] * q.w * q.h) / per[q.key][1] : 0 }));
  const at = b === "micro" ? Array.from({ length: n }, (_, i) => { const cx = Math.min(n, 2), cz = Math.ceil(n / 2); return { x: ((i % 2) - (cx - 1) / 2) * 14.4 - 7.1, y: (Math.floor(i / 2) - (cz - 1) / 2) * 11.4 - 5.5, w: 14.2, h: 11, p: each }; })
    : Array.from({ length: n }, (_, i) => { const use = sides.length ? sides : (["north"] as const), side = use[Math.min(use.length - 1, Math.floor(i / 2))], cnt = Math.min(2, n - 2 * Math.floor(i / 2)), t = ((i % 2) - (cnt - 1) / 2) * Math.max(S / 2, 14.4), ns = side === "north" || side === "south", sg = side === "north" || side === "west" ? -1 : 1, ww = ns ? 14.2 : 11, hh = ns ? 11 : 14.2, off = sg * (S / 2 + 0.6 + 5.5); return { x: (ns ? t : off) - ww / 2, y: (ns ? off : t) - hh / 2, w: ww, h: hh, p: each }; });
  const inp: PackageIn = { side: S, blocks, rest: w.rest, hbm: at, stackedW: b === "hybrid" ? w.stacked + (bondOf(ctx) === "hybrid" ? 0 : d.stacked_sram_w) : 0, hbmOver: o.order === "over" }, key = JSON.stringify([b, k, o.cooler, inp]), had = memo.get(key); if (had) return had;
  const q = packageCase(d.materials, cooler, b, inp, d.bond_um, k), r = solveHeat(q.c, 22), box = { x: -S / 2 + q.shift[0], y: -S / 2 + q.shift[1], w: S, h: S }, hbm = at.map((h) => ({ x: h.x + q.shift[0], y: h.y + q.shift[1], w: h.w, h: h.h }));
  const hbmC = Math.max(...hbm.flatMap((h) => q.c.layers.flatMap((l, z) => (l.regions?.some((g) => g.k === d.materials.hbm_stack) ? [peak(r, z, h).t] : [])))), s = { r, logic: q.logic, memory: q.memory, watts: r.watts, die: box, hbm, hbmC, ambient: cooler.ambient, hot: peak(r, q.logic, box) };
  if (memo.size > 40) memo.clear(); memo.set(key, s); return s;
}

export function supply(ctx: Ctx, b: Bond) {
  const d = DATA(ctx), p = d.pads[b], pad = { shape: p.shape, um: p.pad_um, ohm: p.ohm } as const, q = ctx.run && die(ctx), w = q ? powers(ctx, d.hbm_standby_w) : null, mean = q && w ? (w.mxu + w.vpu + w.local + w.sram + w.ctrl + w.rest) / q.blocks.die : p.checked.w_per_mm2, top = q && w ? Math.max(w.mxu / q.blocks.mxu, w.vpu / q.blocks.vpu, w.ctrl / q.blocks.ctrl) + w.rest / q.blocks.die : p.checked.w_per_mm2;
  return { p, pad, mean, peak: top, vdd: d.vdd as number, j: (top / d.vdd) * 1e-6 };
}
const widest = new Map<string, number>();
/** Widest spacing of supply pads the solved map allows, in bump sites, and the one drawn. */
export function spacing(ctx: Ctx, o: Opt, b: Bond) {
  const d = DATA(ctx), s = supply(ctx, b), lim = d.budget * s.vdd, key = JSON.stringify([b, s.j]); let best = widest.get(key) ?? 0;
  if (!best) { best = Math.max(2, Math.min(60, padSpacing(d.grid, s.pad, s.p.pitch_um, s.j, lim))); const over = (n: number) => { const c = n * s.p.pitch_um; return 2 * (droopMap(d.grid, s.pad, c, s.j).max + s.j * c * c * s.p.ohm) > lim; }; while (best > 2 && over(best)) best--; widest.set(key, best); }
  const n = o.sites || best, cell = n * s.p.pitch_um, map = droopMap(d.grid, s.pad, cell, s.j); return { s, best, n, cell, map, lim, both: 2 * (map.max + s.j * cell * cell * s.p.ohm) };
}

/* ---------- drawings ---------- */
const BANDS = 8, shade = (i: number) => ({ fill: "var(--s2)", fillOpacity: 0.05 + i * 0.125 });
function Map2({ ctx, s }: { ctx: Ctx; s: Solved }) {
  const { r, die: b } = s, all = [b, ...s.hbm], x0 = Math.min(...all.map((q) => q.x)), x1 = Math.max(...all.map((q) => q.x + q.w)), y0 = Math.min(...all.map((q) => q.y)), y1 = Math.max(...all.map((q) => q.y + q.h)), k = Math.min(330 / (y1 - y0), 400 / (x1 - x0)), ox = 30, oy = 10, X = (v: number) => ox + (v - x0) * k, Y = (v: number) => oy + (v - y0) * k, H = oy + (y1 - y0) * k + 34, p = die(ctx)!, z = s.logic;
  const at = (i: number, j: number) => r.t[(z * r.ny + j) * r.nx + i], cells: Array<[number, number, number, number, number]> = []; let lo = Infinity, hi = -Infinity; const edge = (c: number[], d: number[], i: number) => [c[i] - d[i] / 2, c[i] + d[i] / 2];
  for (let j = 0; j < r.ny; j++) for (let i = 0; i < r.nx; i++) { const x = r.xs[i], y = r.ys[j]; if (!all.some((q) => x > q.x - 0.01 && x < q.x + q.w + 0.01 && y > q.y - 0.01 && y < q.y + q.h + 0.01)) continue; const t = at(i, j); if (t !== t) continue; lo = Math.min(lo, t); hi = Math.max(hi, t); const [a, c] = edge(r.xs, r.dx, i), [e, f] = edge(r.ys, r.dy, j); cells.push([a, e, c - a, f - e, t]); }
  const step = (hi - lo) / BANDS || 1, band = (t: number) => Math.max(0, Math.min(BANDS - 1, Math.floor((t - lo) / step))), kx = ox + (x1 - x0) * k + 34;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Temperature of the transistor layer, in plan"><clipPath id="plan">{all.map((q, i) => <rect key={i} x={X(q.x)} y={Y(q.y)} width={q.w * k} height={q.h * k} />)}</clipPath>
      <g clipPath="url(#plan)" shapeRendering="crispEdges">{cells.map(([a, e, w, h, t], i) => <rect key={i} x={X(a)} y={Y(e)} width={w * k + 0.3} height={h * k + 0.3} {...shade(band(t))} />)}</g>
      {p.rects.map((q, i) => <rect key={i} x={X(b.x + b.w / 2 + q.x)} y={Y(b.y + b.h / 2 + q.y)} width={q.w * k} height={q.h * k} fill="none" stroke="var(--ink-3)" strokeWidth={0.45} />)}<rect x={X(b.x)} y={Y(b.y)} width={b.w * k} height={b.h * k} fill="none" stroke="var(--ink)" strokeWidth={1.4} />{s.hbm.map((q, i) => <g key={i}><rect x={X(q.x)} y={Y(q.y)} width={q.w * k} height={q.h * k} fill="none" stroke="var(--ink)" strokeWidth={1.1} strokeDasharray={bondOf(ctx) === "micro" ? "5 3" : undefined} /><T x={X(q.x + q.w / 2)} y={Y(q.y + q.h / 2) + 4} at="middle" size={10.5} fill="var(--ink)" halo>{`HBM4 ${i + 1}`}</T></g>)}
      <path d={`M${X(r.xs[s.hot.i]) - 6} ${Y(r.ys[s.hot.j])}h12m-6 -6v12`} stroke="var(--ink)" strokeWidth={1.8} /><T x={X(r.xs[s.hot.i]) + (r.xs[s.hot.i] > b.x + b.w * 0.6 ? -9 : 9)} y={Y(r.ys[s.hot.j]) + 15} at={r.xs[s.hot.i] > b.x + b.w * 0.6 ? "end" : "start"} fill="var(--ink)" bold halo>{`${N(s.hot.t, 1)} °C`}</T>
      <path d={`M${ox} ${H - 14}h${10 * k}m0 -3v6m${-10 * k} -6v6`} stroke="var(--ink)" fill="none" /><T x={ox + 10 * k + 6} y={H - 10} size={10.5}>10 mm</T>
      <T x={kx} y={24} fill="var(--ink)" bold>Transistor layer, °C</T>{Array.from({ length: BANDS }, (_, i) => BANDS - 1 - i).map((i, q) => <g key={i}><rect x={kx} y={34 + q * 20} width={22} height={20} {...shade(i)} stroke="var(--rule-strong)" strokeWidth={0.5} /><T x={kx + 30} y={34 + q * 20 + 4} size={10.5}>{N(lo + (i + 1) * step, 2)}</T></g>)}<T x={kx + 30} y={34 + BANDS * 20 + 4} size={10.5}>{N(lo, 2)}</T>
      {([["Heat", `${N(s.watts, 1)} W`], ["Coolant", `${N(s.ambient)} °C`], ["HBM, hottest", `${N(s.hbmC, 1)} °C`], ["Coolest to hottest", `${N(hi - lo, 1)} K`]] as Array<[string, string]>).map(([a, c], i) => <g key={a}><T x={kx} y={226 + i * 17} size={10.5}>{a}</T><T x={W - 8} y={226 + i * 17} at="end" size={10.5} fill="var(--ink)">{c}</T></g>)}
    </svg>
  );
}
/** Temperature along the hottest column, from the coolant to the interposer. */
function Column({ s, r0 }: { s: Solved; r0: number }) {
  const { r } = s, rows = r.layers.map((l, z) => ({ name: l.name, um: l.um, t: r.t[(z * r.ny + s.hot.j) * r.nx + s.hot.i] })).reverse(), groups: Array<{ name: string; um: number; hot: number }> = [];
  for (const q of rows) { const n = q.name.replace(/, (logic|SRAM) die|, lower die|, upper die/, (m) => m), g = groups[groups.length - 1]; if (g && g.name === n) { g.um += q.um; g.hot = q.t; } else groups.push({ name: n, um: q.um, hot: q.t }); }
  const lo = s.ambient, hi = Math.max(...groups.map((g) => g.hot)) * 1.0 + 0.4, x0 = 170, w = W - x0 - 84, X = (t: number) => x0 + ((t - lo) / (hi - lo)) * w, rh = 19, H = (groups.length + 1) * rh + 40; let last = lo;
  const pts: Array<[number, number]> = [[X(lo), 14]]; groups.forEach((g, i) => pts.push([X(g.hot), 14 + (i + 1) * rh]));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Temperature through the stack at the hottest point"><T x={x0 - 8} y={18} at="end" size={10.5} fill="var(--ink)">{`Coolant, ${r0} K/W`}</T><path d={`M${x0} ${H - 32}H${x0 + w}`} stroke="var(--ink-3)" />
      {Array.from({ length: Math.floor(hi - lo) + 1 }, (_, i) => i).filter((i) => (hi - lo < 12 ? true : i % 10 === 0)).map((i) => <g key={i}><path d={`M${X(lo + i)} 8V${H - 32}`} stroke="var(--rule)" /><T x={X(lo + i)} y={H - 18} at="middle" size={10.5} fill="var(--ink-3)">{N(lo + i)}</T></g>)}<T x={x0 + w / 2} y={H - 3} at="middle">Temperature at the hottest point of the die, °C</T>
      {groups.map((g, i) => { const y = 14 + (i + 1) * rh, dT = g.hot - last; last = g.hot; return <g key={i}><T x={x0 - 8} y={y + 4} at="end" size={10.5} fill="var(--ink)">{`${g.name}${g.um >= 1 ? `, ${N(g.um)} µm` : ""}`}</T><T x={W} y={y + 4} at="end" size={10.5}>{`${dT >= 0 ? "+" : "−"}${N(Math.abs(dT), 2)} K`}</T></g>; })}
      <path d={line(pts)} fill="none" stroke="var(--s2)" strokeWidth={2} />{pts.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={3} fill="var(--s2)" />)}
    </svg>
  );
}
/** Supply loss across one pad cell, and against the spacing of the pads. */
function Supply({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const b = bondOf(ctx), q = spacing(ctx, o, b), { map: m, cell } = q, A = { x: 50, y: 16, w: 216, h: 146 }, B = { x: 336, y: 16, w: 254, h: 146 }, lim = 1000 * q.lim, top = Math.max(lim * 1.35, 1000 * q.both * 1.15), bond = q.s.j * cell * cell * q.s.p.ohm;
  const row = (j: number) => Array.from({ length: m.nx }, (_, i) => { const a = (i + Math.floor(m.nx / 2)) % m.nx; return [((i - Math.floor(m.nx / 2)) * cell) / m.nx, 1000 * (m.v[j * m.nx + a] + bond)] as [number, number]; }), Y1: Axis = { a: 0, b: top / 2, ticks: [0, 0.5, 1].map((f) => [(f * lim) / 2, N((f * lim) / 2, 1)]), title: "Drop of one net, mV" }, X1: Axis = { a: -cell / 2, b: cell / 2, ticks: [[-cell / 2, N(-cell / 2)], [0, "pad"], [cell / 2, N(cell / 2)]], title: "Distance from a pad, µm" }, a = scales(A, X1, Y1);
  const Y2: Axis = { a: 0, b: top, ticks: [0, 0.5, 1].map((f) => [f * lim, N(f * lim, 1)]), title: "Both nets, mV" }, far = 60 * q.s.p.pitch_um, X2: Axis = { a: 0, b: Math.min(1400, Math.max(400, Math.ceil((q.best * q.s.p.pitch_um * 1.5) / 200) * 200)), ticks: [], title: "Pad spacing for each net, µm" }; X2.ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => [f * X2.b, N(f * X2.b)]); const c = scales(B, X2, Y2), curve: Array<[number, number]> = []; for (let n = 2; n * q.s.p.pitch_um <= Math.min(X2.b, far); n++) { const v = 1000 * collapse(DATA(ctx).grid, q.s.pad, q.s.p.pitch_um, n, q.s.j); if (v <= top) curve.push([c.px(n * q.s.p.pitch_um), c.py(v)]); }
  return (
    <svg viewBox={`0 0 ${W} 206`} className="block w-full" role="img" aria-label="Static supply drop"><Axes b={A} X={X1} Y={Y1} /><Axes b={B} X={X2} Y={Y2} />
      <path d={line(row(0).map(([x, v]) => [a.px(x), a.py(v)]))} fill="none" stroke="var(--s1)" strokeWidth={1.8} /><path d={line(row(Math.floor(m.ny / 2)).map(([x, v]) => [a.px(x), a.py(v)]))} fill="none" stroke="var(--s2)" strokeWidth={1.8} /><T x={A.x + 6} y={a.py(1000 * m.max) - 5} size={10.5} fill="var(--s2)" halo>midway between pad rows</T><T x={A.x + A.w / 2} y={A.y + A.h - 8} at="middle" size={10.5} fill="var(--s1)" halo>through the pad</T><path d={`M${A.x} ${a.py(lim / 2)}h${A.w}`} stroke="var(--ink)" strokeDasharray="4 3" />
      <path d={line(curve)} fill="none" stroke="var(--s1)" strokeWidth={1.8} /><path d={`M${B.x} ${c.py(lim)}h${B.w}`} stroke="var(--ink)" strokeDasharray="4 3" /><T x={B.x + 6} y={c.py(lim) - 5} size={10.5} fill="var(--ink)" halo>{`budget, 2.5% of ${q.s.vdd} V`}</T><circle cx={c.px(cell)} cy={c.py(1000 * q.both)} r={5} fill="none" stroke="var(--ink)" strokeWidth={1.7} /><T x={c.px(cell) - 9} y={c.py(1000 * q.both) + 16} at="end" size={10.5} fill="var(--ink)" halo>{`${N(cell)} µm, ${N(1000 * q.both, 1)} mV`}</T>
    </svg>
  );
}

export function HeatSheet({ ctx, o }: { ctx: Ctx; o: Opt }): ReactElement {
  const d = DATA(ctx), b = bondOf(ctx), s = d?.materials ? solve(ctx, o, b) : null; if (!s) return <Sheet lead="Block powers come from the first run."><div className={card}><p className="text-[12px] text-ink-2">{d?.error ?? "Waiting for the engine."}</p></div></Sheet>;
  const q = spacing(ctx, o, b), room = 85 - s.ambient, times = room / (Math.max(s.hot.t, s.hbmC) - s.ambient), all = BONDS.map((x) => [x, solve(ctx, o, x)!] as const), cool = d.coolers[o.cooler], sink = s.r.mean[s.r.nz - 1] - s.ambient;
  return (
    <Sheet lead={`${N(s.watts, 1)} W into a ${N(s.ambient)} °C coolant puts the hottest transistor at ${N(s.hot.t, 1)} °C. The same package reaches 85 °C at ${N(times, 1)} times this power, ${N(times * s.watts)} W. This die is not limited by heat at ${N(1000 * q.s.mean)} mW/mm².`}>
      <Fig title="Temperature of the transistors, in plan and to scale" caption={`Heat sits in each block at its true area; leakage is spread over the die and HBM power over its stacks. Solved here by finite volumes; heat leaves only through the lid.`}><Map2 ctx={ctx} s={s} /></Fig>
      <Fig title="Where the temperature rises, along the hottest column" caption={`From the coolant down to the interposer. ${N(sink, 1)} K of the ${N(s.hot.t - s.ambient, 1)} K are across the sink, ${cool.r} K/W × ${N(s.watts, 1)} W and spreading. ${b === "micro" ? "All of the logic die's heat crosses the HBM stack above it." : b === "hybrid" ? "The logic die's heat crosses the bond and the SRAM die." : "Little heat flows below the transistors; the small rise there comes from the hotter HBM beside the die."}`}><Column s={s} r0={cool.r} /></Fig>
      <Fig title="Supply: static loss between pads at the hottest block" caption={`${N(1000 * q.s.peak)} mW/mm² at ${q.s.vdd} V on the 45 nm grid of metal 1, 4 and 7. Left: one net across a pad cell. Right: both nets against pad spacing, by the closed form; the ring is the solved cell. ${q.best * q.s.p.pitch_um >= 60 * q.s.p.pitch_um ? "The search stops at 60 sites." : `The widest spacing in budget is ${N(q.best * q.s.p.pitch_um)} µm.`}`}><Supply ctx={ctx} o={o} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">The same power in each package, and published parts</h3>
        <Table head={["", "Logic, °C", "HBM, °C", "Logic, W/mm²"]} own={[BONDS.indexOf(b)]} rows={[...all.map(([x, v]) => [NAME[x], N(v.hot.t, 1), N(v.hbmC, 1), q.s.mean.toFixed(3)]), ["NVIDIA H100, 700 W board, 814 mm², 2022", "", "", "≤ 0.86"], ["imec, HBM beside a GPU, simulated, 2025", "69.1", "", ""], ["imec, HBM on a GPU, simulated, 2025", "141.7", "", ""], ["TSMC, water on silicon, measured, 2025", "", "", "1.9 carried"]]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">Package choice matters at GPU power density. Here it moves the logic die by {N(Math.max(...all.map(([, v]) => v.hot.t)) - Math.min(...all.map(([, v]) => v.hot.t)), 1)} K. The H100 figure divides board power by die area, so the die itself is lower.</p></section>
    </Sheet>
  );
}
