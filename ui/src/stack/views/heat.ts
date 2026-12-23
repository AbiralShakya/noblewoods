import { Group } from "three";
import type { Control, Ctx, Facts, Opt, Scene, StackView } from "../types";
import { hbmSides, plan as die, powers } from "../scenes/floorplan";
import { buildDroop, buildHeat } from "../scenes/heat";
import { collapse, droop, droopMap, packageCase, padSpacing, referencePair, solveHeat, type Bond, type HeatResult, type PackageIn } from "../scenes/heatsolve";

const N = (v: number, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }), BONDS: Bond[] = ["side", "micro", "hybrid"], NAME: Record<Bond, string> = { side: "Side by side, 2.5D", micro: "Microbumps, 3D", hybrid: "Hybrid bonded, 3D" };
const KIND: Record<Bond, string> = { side: "interposer_25d", micro: "microbump_3d", hybrid: "hybrid_bond_3d" }, bondOf = (ctx: Ctx): Bond => { const k = ctx.get<string>("package.kind", ""); return k === KIND.micro ? "micro" : k === KIND.hybrid ? "hybrid" : "side"; };

/** Conductivity of the bond layer when the measured or drawn bond is asked for in place of the materials file. */
function bondK(d: any, b: Bond, o: Opt): number | undefined {
  if (o.bond === "file") return undefined; if (b === "micro") return d.bond_um.micro / d.ibm.r;
  const p = d.pads.hybrid, f = (p.pad_um / p.pitch_um) ** 2; return f * d.materials.copper + (1 - f) * d.materials.sio2;
}
interface Solved { r: HeatResult; foot: [number, number]; logic: number; memory: number; watts: number; /** the die in the solver's coordinates, and the HBM stacks */ die: Box; hbmC: number }
type Box = { x: number; y: number; w: number; h: number };
const inside = (r: HeatResult, z: number, b: Box) => { let m = NaN; for (let j = 0; j < r.ny; j++) for (let i = 0; i < r.nx; i++) if (r.xs[i] > b.x && r.xs[i] < b.x + b.w && r.ys[j] > b.y && r.ys[j] < b.y + b.h) { const t = r.t[(z * r.ny + j) * r.nx + i]; if (t > m || (m !== m && t === t)) m = t; } return m; };
const memo = new Map<string, Solved>();
function solve(ctx: Ctx, o: Opt, b: Bond): Solved | null {
  const d = ctx.data; if (!d?.materials) return null; const k = bondK(d, b, o);
  if (o.what === "reference") {
    const key = JSON.stringify(["ref", b, k]), had = memo.get(key); if (had) return had;
    const { c, hot } = referencePair(d.materials, d.coolers.reference, b, d.bond_um, k), r = solveHeat(c, 20), s = { r, foot: c.foot, logic: hot[0], memory: hot[1] ?? -1, watts: 100, die: { x: -99, y: -99, w: 198, h: 198 }, hbmC: NaN }; memo.set(key, s); return s;
  }
  const p = ctx.run && die(ctx); if (!p) return null; const w = powers(ctx, d.hbm_standby_w), S = p.side, A = p.blocks, n = w.stacks, each = w.hbm / n, sides = hbmSides(ctx);
  const per: Record<string, [number, number]> = { int8: [w.mxu, A.mxu], bf16: [w.mxu, A.mxu], vpu: [w.vpu, A.vpu], local: [w.local, A.local], sram: [w.sram, A.sram], ctrl: [w.ctrl, A.ctrl] };
  const blocks = p.rects.map((q) => ({ x: q.x, y: q.y, w: q.w, h: q.h, p: per[q.key][1] ? (per[q.key][0] * q.w * q.h) / per[q.key][1] : 0 }));
  const at = b === "micro" ? Array.from({ length: n }, (_, i) => { const cx = Math.min(n, 2), cz = Math.ceil(n / 2); return { x: ((i % 2) - (cx - 1) / 2) * 14.4 - 7.1, y: (Math.floor(i / 2) - (cz - 1) / 2) * 11.4 - 5.5, w: 14.2, h: 11, p: each }; })
    : Array.from({ length: n }, (_, i) => { const use = sides.length ? sides : (["north"] as const), side = use[Math.min(use.length - 1, Math.floor(i / 2))], cnt = Math.min(2, n - 2 * Math.floor(i / 2)), t = ((i % 2) - (cnt - 1) / 2) * Math.max(S / 2, 14.4), ns = side === "north" || side === "south", sg = side === "north" || side === "west" ? -1 : 1, W = ns ? 14.2 : 11, H = ns ? 11 : 14.2, off = sg * (S / 2 + 0.6 + 5.5); return { x: (ns ? t : off) - W / 2, y: (ns ? off : t) - H / 2, w: W, h: H, p: each }; });
  const inp: PackageIn = { side: S, blocks, rest: w.rest, hbm: at, stackedW: b === "hybrid" ? w.stacked + (bondOf(ctx) === "hybrid" ? 0 : d.stacked_sram_w) : 0, hbmOver: o.order === "over" }, key = JSON.stringify([b, k, o.cooler, inp]), had = memo.get(key); if (had) return had;
  const q = packageCase(d.materials, d.coolers[o.cooler], b, inp, d.bond_um, k), r = solveHeat(q.c, 22), s = { r, foot: q.c.foot, logic: q.logic, memory: q.memory, watts: r.watts, die: { x: -S / 2 + q.shift[0], y: -S / 2 + q.shift[1], w: S, h: S }, hbmC: Math.max(...at.flatMap((h) => q.c.layers.flatMap((l, z) => (l.regions?.some((g) => g.k === d.materials.hbm_stack) ? [inside(r, z, { ...h, x: h.x + q.shift[0], y: h.y + q.shift[1] })] : [])))) }; if (memo.size > 40) memo.clear(); memo.set(key, s); return s;
}
/** Hottest point of one layer of the logic die (or the SRAM die above it), leaving out HBM beside it. */
const hottest = (s: Solved, z: number) => (z < 0 ? NaN : inside(s.r, z, s.die));
/** Mean power density of the logic die, W/mm². */
const powerOf = (ctx: Ctx) => supply(ctx, "side").mean;

function supply(ctx: Ctx, b: Bond) {
  const d = ctx.data, p = d.pads[b], pad = { shape: p.shape, um: p.pad_um, ohm: p.ohm } as const, q = ctx.run && die(ctx), w = q ? powers(ctx, d.hbm_standby_w) : null, mean = q && w ? (w.mxu + w.vpu + w.local + w.sram + w.ctrl + w.rest) / q.blocks.die : p.checked.w_per_mm2, peak = q && w ? Math.max(w.mxu / q.blocks.mxu, w.vpu / q.blocks.vpu, w.ctrl / q.blocks.ctrl) + w.rest / q.blocks.die : p.checked.w_per_mm2;
  const vdd = Number(ctx.get("process.node", 45)) === 7 ? 0.7 : d.vdd; return { p, pad, mean, peak, vdd, j: (peak / vdd) * 1e-6 };
}
const sel = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const empty = (): Scene => ({ group: new Group(), labels: [], view: { target: [0, 3, 0], dist: 90, az: 30, el: 28, span: 32 } });
/** Widest spacing the solved map allows, kept because each try is a solve. */
const widest = new Map<string, number>();
const spacing = (ctx: Ctx, o: Opt, b: Bond) => { const s = supply(ctx, b), lim = ctx.data.budget * s.vdd, key = JSON.stringify([b, s.j, s.vdd]); let best = widest.get(key) ?? 0; if (!best) { best = Math.max(2, Math.min(60, padSpacing(ctx.data.grid, s.pad, s.p.pitch_um, s.j, lim))); const over = (n: number) => { const cell = n * s.p.pitch_um; return 2 * (droopMap(ctx.data.grid, s.pad, cell, s.j).max + s.j * cell * cell * s.p.ohm) > lim; }; while (best > 2 && over(best)) best--; widest.set(key, best); } return { s, best, n: o.sites || Math.max(2, Math.min(best, 60)) }; };

function heatFacts(ctx: Ctx, o: Opt): Facts {
  const d = ctx.data, b = bondOf(ctx), all = BONDS.map((x) => [x, solve(ctx, o, x)] as const), now = all.find(([x]) => x === b)![1]; if (!now) return { notes: ["Block powers come from the first run, which takes about 15 seconds."] };
  const ref = o.what === "reference", cool = d.coolers[ref ? "reference" : o.cooler], rows: Facts["rows"] = ref
    ? all.flatMap(([x, s]) => [[NAME[x], `${N(hottest(s!, s!.logic))} °C`], ["  HotSpot, stored", `${N(d.reference[x])} °C`]] as Array<[string, string]>)
    : [["Heat into the package", `${N(now.watts)} W`], ["Logic die, hottest", `${N(hottest(now, now.logic))} °C`], ["HBM, hottest", `${N(now.hbmC)} °C`], ...(now.memory >= 0 ? [["SRAM die, hottest", `${N(hottest(now, now.memory))} °C`] as [string, string]] : []), ["Coolant", `${N(cool.ambient, 0)} °C`], ["Lid, hottest", `${N(now.r.max[now.r.nz - 2])} °C`], ...all.filter(([x]) => x !== b).map(([x, s]) => [`If ${({ side: "side by side", micro: "on microbumps", hybrid: "hybrid bonded" })[x]}`, `${N(hottest(s!, s!.logic))} °C`] as [string, string])];
  if (o.page === "art") return { rows: [["This chip, logic die", `${N(powerOf(ctx), 3)} W/mm²`], ["This chip, hottest", `${N(hottest(now, now.logic))} °C`], ...d.published.flatMap((x: any) => x.rows)], notes: ["Products run far hotter silicon than this 45 nm chip: its clock is 319 MHz and its power is spread over a full-size die.", "imec's figures are simulated with a GPU power map and four stacks, so compare the step from beside to on top, not the temperatures."], sources: d.published.map((x: any) => `${x.part}: ${x.source}`) };
  const file = b === "hybrid" ? d.bond_um.hybrid / d.materials.hybrid_bond : d.bond_um.micro / d.materials.underfill;
  return {
    rows, equations: ["between cells: A ΔT / (t₁/2k₁ + t₂/2k₂)", "to the coolant: ΔT / R", ...(b === "side" ? [] : [`bond layer: t / k = ${N(o.bond === "file" ? file : b === "micro" ? d.ibm.r : (d.bond_um.hybrid / bondK(d, b, o)!), 2)} mm²K/W`])],
    notes: [
      `Blue is ${N(cool.ambient, 0)} °C and red is ${N(Math.max(...now.r.max))} °C. Outlines are to scale, thicknesses are not. The copper lid (${N(cool.spreader_mm, 0)} mm) and sink (${N(cool.sink_mm, 0)} mm) are solved but not drawn.`,
      "The engine itself holds every die at 25 °C on this page, so its power does not rise with these temperatures. HotSpot does the coupled solve elsewhere.",
      ...(ref ? ["Two 10 mm dies at 50 W each. We are 3 to 6 °C hotter than HotSpot, and the differences between packages agree within 0.1 °C for the two 3D stacks. HotSpot lumps the copper beyond the die into a few nodes. A published spreading formula agrees with this solver within 2%.", ...(o.bond === "file" ? [] : ["The stored HotSpot results use the materials file, so compare them with that bond layer."])] : ["Heat sits in each block at its true area. Clock power is on its own blocks, and leakage is spread over the die. No heat leaves through the substrate."]),
      ...(b === "micro" ? ["The materials file treats microbumps as underfill only, 26 mm²K/W. IBM measured 8.0 with 50 µm bumps, so the file overstates the gap. Choose the measured bond to see it."] : []),
      ...(b === "hybrid" ? [`The materials file assumes 0.8 µm pads every 4 µm, and this package bonds every 9 µm. At the file's 2 µm layer that is ${N(file, 2)} mm²K/W; with 0.8 µm pads at 9 µm it would be 0.52, and with the 5.1 µm pads of the wiring model 0.02. At 0.5 W/mm² the spread is under 0.3 °C, so it hardly matters.`] : []),
      ...(!ref && b === "micro" ? [o.order === "over" ? "HBM on the logic die, as the Package step draws it: the logic die's heat must cross the memory." : "The logic die next to the lid, with HBM below it."] : []), ...(!ref && o.cooler === "liquid" ? ["The cold plate is the datasheet's 0.011 K/W. Its lid is enlarged to 70 mm here so it covers the package."] : []),
    ],
    sources: ["Conductivities: physical/hotspot/materials.yaml", "Coolers: physical/hotspot/cooling.yaml", "Stored HotSpot results: data/packaging/link_physics.json", d.ibm.source, "Spreading formula: S. Lee, S. Song, V. Au, K. Moran, Constriction/spreading resistance model for electronics packaging, ASME/JSME Thermal Engineering Conference, 1995"],
  };
}
function supplyFacts(ctx: Ctx, o: Opt): Facts {
  const d = ctx.data, b = bondOf(ctx), { s, best, n } = spacing(ctx, o, b), cell = n * s.p.pitch_um, m = droopMap(d.grid, s.pad, cell, s.j), mv = 1000 * m.max, bond = 1000 * s.j * cell * cell * s.p.ohm, two = 2 * (mv + bond), lim = 1000 * d.budget * s.vdd, ck = s.p.checked, cpad = droop(d.grid, s.pad, ck.sites * s.p.pitch_um, (ck.w_per_mm2 / d.vdd) * 1e-6), old = ctx.get<string | number>("process.node", "nangate45") !== "nangate45";
  return {
    rows: [["Hottest block", `${N(1000 * s.peak, 0)} mW/mm²`], ["Supply", `${N(s.vdd, 2)} V`], ["Current through one pad", `${N(1e3 * s.j * cell * cell, 2)} mA`], ["Droop, solved here", `${N(mv, 2)} mV`], ["Droop, hand formula", `${N(1000 * droop(d.grid, s.pad, cell, s.j), 2)} mV`], ["Drop in the pad itself", `${N(bond, 3)} mV`], ["Both nets", `${N(two, 1)} mV`], ["Allowed", `${N(lim, 1)} mV`], ["Pads used for supply", `${N(200 / (n * n), 2)}%`], ["Widest spacing in budget", best >= 60 ? "60 sites or more" : `${best} sites`], ["Stored result, 238 mW/mm²", `${N(1000 * ck.grid_drop_v, 2)} mV`], ["Hand formula, same case", `${N(1000 * cpad, 2)} mV`]],
    warning: two > lim ? `Too far apart: the supply loses ${N(two, 1)} mV and the budget is ${N(lim, 1)} mV.` : old ? "The grid below is the 45 nm one. The engine has no measured grid for this process." : undefined,
    equations: ["droop = (r I / 2π) ln(L₁ / 2πa)", "        + r_x J L₂² / 8", `r = √(${N(d.grid.rx, 2)} × ${N(d.grid.ry, 2)}) Ω per square`, "2 (droop + I R_pad) ≤ 2.5% of supply"],
    notes: ["Steady current only. Sudden load steps, the package, and electromigration are not included, and they usually ask for more pads.", `The stored result is for ${ck.sites} sites, from the repository's own lattice; this page's solver is within 10% of it.`, "Droop is for one net. The hand formula lets the whole pad touch the grid. The solved map lets it touch only the metal stripes under it, so it is higher. The widest spacing uses the solved map, as the repository does.", "Uniform current at the hottest block's density. Each net has its own pads, and this is one of the two."],
    sources: ["silicon.links: cell_ir_drop, cell_ir_drop_closed_form, power_pad_budget", "Grid: OpenROAD NanGate45 M1, M4, M7 stripes, data/pdn/nangate45_orfs_grid.yaml", "docs/POWER_DELIVERY.md, checked there against ngspice"],
  };
}

export const view: StackView = {
  id: "heat", order: 78, title: "Heat and power delivery", about: "Temperature of every layer of this package, or the voltage lost between supply pads. Both are solved in your browser from this run's power.", chip: true,
  options: { show: "heat", what: "run", cooler: "air", bond: "file", order: "over", apart: 0.7, sites: 0, page: "chip" },
  build: (ctx, o) => {
    if (!ctx.data?.materials) return empty(); const b = bondOf(ctx);
    if (o.show === "supply") { const { s, n } = spacing(ctx, o, b), cell = n * s.p.pitch_um, m = droopMap(ctx.data.grid, s.pad, cell, s.j); return buildDroop(m, cell, s.pad.um, s.pad.shape === "square", ctx.data.grid.landing, ctx.data.grid.landingWidth, 1000 * m.max); }
    const s = solve(ctx, o, b); if (!s) return empty(); const cold = ctx.data.coolers[o.what === "reference" ? "reference" : o.cooler].ambient; return buildHeat(s.r, s.foot, { apart: o.apart, lo: cold, hi: Math.max(...s.r.max), logic: hottest(s, s.logic) });
  },
  controls: (ctx, o, set) => {
    const b = bondOf(ctx), list: Control[] = [sel("Show", [["heat", "Temperature"], ["supply", "Supply voltage"]], o.show, (show) => set({ show })), ...(o.show === "heat" ? [sel("Details", [["chip", "This package"], ["art", "State of the art"]], o.page, (page) => set({ page }))] : []),
      sel("Package", BONDS.map((x) => [KIND[x], NAME[x]]), KIND[b], (k) => ctx.edit([["base", `design:${k}`], ["package", k === KIND.side ? { kind: k, dies: 1, die_to_die: "none" } : { kind: k }], ["floorplan.controller_length_mm", k === KIND.micro ? undefined : 7.25]]))];
    if (o.show === "supply") { const { n } = spacing(ctx, o, b); return [...list, { type: "slider", label: "Supply pad every", min: 2, max: 60, step: 1, value: n, format: (v) => `${v} sites`, set: (sites) => set({ sites }) }]; }
    list.push(sel("Power", [["run", "This run"], ["reference", "Two 50 W test dies"]], o.what, (what) => set({ what })));
    if (o.what === "run") list.push(sel("Cooler", Object.entries(ctx.data?.coolers ?? {}).filter(([k]) => k !== "reference").map(([k, c]: any) => [k, c.label]), o.cooler, (cooler) => set({ cooler })));
    if (b !== "side") list.push(sel("Bond layer", [["file", "Engine's materials file"], ["other", b === "micro" ? "As IBM measured" : "5.1 µm pads at 9 µm"]], o.bond, (bond) => set({ bond })));
    if (b === "micro" && o.what === "run") list.push(sel("Order", [["over", "HBM on top"], ["under", "Logic on top"]], o.order, (order) => set({ order })));
    return list;
  },
  tools: (_, o, set) => (o.show === "supply" ? [] : [{ type: "slider", label: "Take apart", min: 0, max: 1, step: 0.05, value: o.apart, set: (apart) => set({ apart }) }]),
  facts: (ctx, o) => (!ctx.data?.materials ? { warning: ctx.data?.error ?? "This step's data did not load." } : o.show === "supply" ? supplyFacts(ctx, o) : heatFacts(ctx, o)),
  plot: {
    title: (_, o) => (o.show === "supply" ? "Voltage lost against pad spacing" : "Hottest point of the logic die"), height: 128,
    draw: (c, w, h, ctx, o, _s, css) => {
      c.clearRect(0, 0, w, h); if (!ctx.data?.materials) return; const ink = css("--ink"), soft = css("--ink-3"), rule = css("--rule-strong"), now = bondOf(ctx);
      if (o.show === "supply") {
        const s = supply(ctx, now), lim = 1000 * ctx.data.budget * s.vdd, L = 34, B = h - 20, X = 320, Y = lim * 2.2, sx = (u: number) => L + ((w - L - 6) * u) / X, sy = (v: number) => B - (v / Y) * (B - 8); c.strokeStyle = rule; c.beginPath(); c.moveTo(L, 6); c.lineTo(L, B); c.lineTo(w - 4, B); c.stroke();
        c.setLineDash([4, 3]); c.beginPath(); c.moveTo(L, sy(lim)); c.lineTo(w - 4, sy(lim)); c.stroke(); c.setLineDash([]); c.fillStyle = soft; c.fillText(`Budget, ${lim.toFixed(1)} mV`, L + 6, sy(lim) - 5);
        BONDS.forEach((b, i) => { const q = supply(ctx, b), pts: Array<[number, number]> = []; for (let n = 2; n * q.p.pitch_um <= X; n++) pts.push([n * q.p.pitch_um, 1000 * collapse(ctx.data.grid, q.pad, q.p.pitch_um, n, s.j)]); c.strokeStyle = css(`--s${i + 1}`); c.lineWidth = b === now ? 2.4 : 1.2; c.beginPath(); pts.filter(([, v]) => v <= Y).forEach(([u, v], j) => (j ? c.lineTo(sx(u), sy(v)) : c.moveTo(sx(u), sy(v)))); c.stroke(); c.lineWidth = 1; c.fillStyle = css(`--s${i + 1}`); c.fillRect(L + 10, 6 + i * 14, 9, 9); c.fillStyle = soft; c.fillText(`${q.p.pitch_um} µm pitch`, L + 24, 14 + i * 14); });
        c.fillStyle = soft; for (const u of [0, 100, 200, 300]) { c.textAlign = "center"; c.fillText(`${u}${u === 300 ? " µm" : ""}`, sx(u), h - 6); } c.textAlign = "right"; c.fillText("mV", L - 5, 14); c.fillText("0", L - 5, B); c.textAlign = "left"; return;
      }
      const v = BONDS.map((b) => { const s = solve(ctx, o, b); return s ? hottest(s, s.logic) : NaN; }); if (!Number.isFinite(v[0])) { c.fillStyle = soft; c.fillText("Waiting for the first run", 0, 20); return; }
      const amb = ctx.data.coolers[o.what === "reference" ? "reference" : o.cooler].ambient, hi = Math.max(...v, 86) + 4, L = 128, sx = (t: number) => L + ((w - L - 58) * (t - amb)) / (hi - amb), row = 34;
      c.strokeStyle = soft; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(sx(85), 2); c.lineTo(sx(85), 100); c.stroke(); c.setLineDash([]); c.fillStyle = soft; c.textAlign = "center"; c.fillText("85 °C", sx(85), 112); c.fillText(`${amb} °C`, L + 10, 112); c.textAlign = "left";
      BONDS.forEach((b, i) => { const y = 8 + i * row; c.fillStyle = b === now ? ink : soft; c.fillText(NAME[b], 0, y + 13); c.fillStyle = b === now ? css("--s1") : rule; c.fillRect(L, y, sx(v[i]) - L, 18); const t = `${v[i].toFixed(1)} °C`; c.fillStyle = css("--bg"); c.fillRect(sx(v[i]) + 3, y + 2, c.measureText(t).width + 6, 14); c.fillStyle = ink; c.fillText(t, sx(v[i]) + 6, y + 13); });
    },
    note: (_, o) => (o.show === "supply" ? "Hand formula, both nets, at this run's hottest block." : "The same power in each package. 85 °C is the engine's design limit."),
  },
};
