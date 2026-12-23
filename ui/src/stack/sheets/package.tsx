import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { chipScene } from "../views/package";
import { plan } from "../scenes/floorplan";
import { Dim, Ext, Fig, Sheet, T, Table, bw, card, tb } from "./mem";

const W = 600, N = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const SI = "var(--s1)", CU = "var(--s2)", ORG = "var(--s6)", UF = "var(--ink-3)", DRAM = "var(--s7)";
/** HBM on its own: physical/hotspot/materials.yaml, hbm_stack. Micrometres. */
const HBM = { die: 37, gap: 7, dice: 12, base: 199, all: 720 }, GAP = 0.6, C4 = { pitch: 130, h: 65 };

/** The package in this chip file: the kind, the wiring technology and its dimensions. */
export function pack(ctx: Ctx) {
  const s = chipScene(ctx), all = ctx.all.bonds.technologies, key = s.tech === "derived" ? "si_interposer_hbm" : s.tech, tech = all[key] ?? all.si_interposer_hbm, g = tech.geometry, um = (n: string) => tech.layers.find((l: any) => l.layer.includes(n))?.um as number | undefined;
  const side = s.kind === "microbump_3d", own = s.tech === "derived" ? ctx.all.interposer?.lanes?.derived : null, bond = ctx.run?.geometry.links.hbm_bump?.pitch_um as number | undefined;
  return { kind: s.kind as string, key: side ? "microbump" : key, name: (own ? "The engine's silicon interposer lane, 2 µm wires" : tech.name) as string, flat: !side, pitch: side ? bond ?? 50 : ((own?.edge.bump_pitch_um ?? g.bond_pitch_um) as number), bump: side ? 13 : (g.bump_height_um as number), slab: key === "organic_c4" || key === "si_bridge" ? 0 : um("interposer") ?? 100, rdl: key === "rdl_interposer", bridge: key === "si_bridge", c4Only: key === "organic_c4", wire: (own?.lengths["4"].width_um ?? g.wire_width_um) as number, stacks: s.stacks as number, hybrid: all.hybrid_bond.geometry.bond_pitch_um as number, bondUm: all.hybrid_bond.layers.find((l: any) => l.layer === "bond").um as number };
}
type Pack = ReturnType<typeof pack>;

/** The edge of the logic die and the HBM beside it (or on it), 5.6 mm wide, both axes to one scale. */
function Section({ p }: { p: Pack }) {
  const k = 0.1, L = 26, sub = 260, three = p.kind === "microbump_3d", sram = p.kind === "hybrid_bond_3d", top = 28, lidUm = 220, tim = 25, logicUm = three || sram ? 100 : 775, dieTop = three ? p.bump + HBM.all : sram ? p.bondUm + 775 - 100 : 0, stackUm = (p.flat ? p.bump : 0) + logicUm + dieTop, bed = sub + (p.c4Only ? 0 : C4.h + p.slab), all = bed + (p.flat ? 0 : C4.h) + stackUm + tim + lidUm, H = top + all * k + 64, y = (um: number) => top + (all - um) * k, slabTop = p.flat ? bed : sub + C4.h, x = (mm: number) => L + mm * 1000 * k, DIE = 2.1, wide = 5.6;
  const box = (a: number, b: number, lo: number, hi: number, f: string, o = 0.35, key?: string) => <rect key={key} x={x(a)} y={y(hi)} width={x(b) - x(a)} height={Math.max(0.6, (hi - lo) * k)} fill={f} fillOpacity={o} stroke="var(--ink)" strokeWidth={0.6} />, balls = (a: number, b: number, lo: number, h: number, pitch: number) => { const n = Math.floor(((b - a) * 1000) / pitch), out: ReactElement[] = []; for (let i = 0; i < n; i++) out.push(<rect key={i} x={x(a) + (i + 0.25) * pitch * k} y={y(lo + h)} width={pitch * k * 0.5} height={h * k} fill={CU} />); return <g>{out}</g>; };
  const base = p.flat ? bed + p.bump : slabTop, hb = p.flat ? bed + p.bump : base + logicUm + p.bump, hx0 = three ? 0.35 : DIE + GAP;
  const stack = <g><rect x={x(hx0)} y={y(hb + HBM.all)} width={x(wide) - x(hx0)} height={HBM.all * k} fill="var(--bg)" stroke="var(--ink)" strokeWidth={0.6} />{box(hx0, wide, hb, hb + HBM.base, SI, 0.25)}{Array.from({ length: HBM.dice }, (_, i) => { const lo = hb + HBM.base + i * (HBM.die + HBM.gap); return <rect key={i} x={x(hx0)} y={y(lo + HBM.die)} width={x(wide) - x(hx0)} height={HBM.die * k} fill={DRAM} fillOpacity={0.4} />; })}</g>;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Cross-section of the package at the edge of the logic die, to scale">
      {box(0, wide, base + (three ? logicUm + p.bump + HBM.all : Math.max(logicUm + dieTop, HBM.all)) + tim, all, CU, 0.18)}<T x={x(wide / 2)} y={y(all) + 14} at="middle" size={10.5}>copper lid, 1 mm, cut</T>
      <rect x={x(0)} y={y(all - lidUm)} width={x(wide) - x(0)} height={y(base) - y(all - lidUm)} fill={UF} opacity={0.12} />
      {box(0, wide, 0, sub, ORG, 0.2)}<T x={x(0) + 8} y={y(sub / 2) + 4} size={10.5}>substrate, 1 mm, cut</T>
      {!p.c4Only && balls(0, wide, sub, C4.h, C4.pitch)}{p.flat && p.slab > 0 && <g><rect x={x(0)} y={y(bed)} width={x(wide) - x(0)} height={p.slab * k} fill={p.rdl ? ORG : SI} fillOpacity={0.3} stroke="var(--ink)" strokeWidth={0.7} /></g>}{p.bridge && <rect x={x(DIE - 1.2)} y={y(bed)} width={2.4 * 1000 * k + GAP * 100} height={7.5} fill={SI} fillOpacity={0.5} stroke="var(--ink)" strokeWidth={0.7} />}
      {p.flat && <>{balls(0, DIE, bed, p.bump, p.pitch)}{balls(hx0, wide, bed, p.bump, p.pitch)}</>}
      {box(0, three ? wide : DIE, base, base + logicUm, SI, 0.35)}{sram && <>{box(0, DIE, base + logicUm + p.bondUm, base + logicUm + dieTop, "var(--s3)", 0.3)}<path d={`M${x(0)} ${y(base + logicUm)}H${x(DIE)}`} stroke={CU} strokeWidth={1.6} /></>}{three && balls(hx0, wide, base + logicUm, p.bump, p.pitch)}{stack}
      <T x={x(three ? 0.1 : DIE / 2)} y={y(base + logicUm / 2) + 4} at={three ? "start" : "middle"} fill="var(--ink)" bold halo>{logicUm < 200 ? "" : "Logic die"}</T>{sram && <T x={x(DIE / 2)} y={y(base + logicUm + dieTop / 2) + 4} at="middle" fill="var(--ink)" bold halo>SRAM die</T>}
      <T x={x((hx0 + wide) / 2)} y={y(hb + HBM.base + 250)} at="middle" fill="var(--ink)" bold halo>{`HBM4, ${HBM.dice} dice of ${HBM.die} µm`}</T><T x={x((hx0 + wide) / 2)} y={y(hb + HBM.base / 2) + 4} at="middle" size={10.5} halo>base die</T>
      {p.flat ? <><Dim x1={x(DIE)} x2={x(hx0)} y1={y(base + 480)} y2={y(base + 480)} label={`${GAP} mm`} off={5} /><path d={`M${x(DIE - 0.6)} ${y(base)}V${y(bed - 14)}H${x(DIE - 0.6 + 4)}V${y(base)}`} stroke={CU} strokeWidth={1.8} fill="none" /><Ext d={`M${x(DIE - 0.6)} ${y(bed)}V${y(0) + 24}M${x(DIE + 3.4)} ${y(bed)}V${y(0) + 24}`} />{DIE + 3.4 <= wide + 0.2 && <Dim x1={x(DIE - 0.6)} x2={x(DIE + 3.4)} y1={y(0) + 20} y2={y(0) + 20} label="4 mm route from PHY to PHY" off={-14} />}</> : <><path d={`M${x(3)} ${y(base + 50)}V${y(hb + 60)}`} stroke={CU} strokeWidth={2.2} /><T x={x(0.4)} y={y(base) - 1.5} size={10} fill="var(--ink)" halo>{`logic die, thinned to ${logicUm} µm`}</T></>}
      <Dim x1={x(0) - 10} x2={x(0) - 10} y1={y(base)} y2={y(base + logicUm + (sram ? dieTop : 0))} label="" /><T x={x(0) - 15} y={y(base + (logicUm + (sram ? dieTop : 0)) / 2)} at="middle" size={10} fill="var(--ink)" turn>{`${N(logicUm + (sram ? dieTop : 0))} µm`}</T>
      <path d={`M${x(0)} ${y(0) + 22}h${100}m0 -3v6m-100 -6v6`} stroke="var(--ink)" fill="none" /><T x={x(0)} y={y(0) + 38} size={10.5}>1 mm, both axes</T>
    </svg>
  );
}

/** The bump layers at 16 times that scale. */
function Detail({ p }: { p: Pack }) {
  const k = 1.5, X0 = 150, w = W - X0 - 8, top = 8, dieUm = 22, y0 = top, hy = p.kind === "hybrid_bond_3d", three = p.kind === "microbump_3d", rows: Array<{ um: number; t: string; s: string; f: string; o: number; pitch?: number; pad?: number }> = [
    ...(hy ? [{ um: dieUm, t: "SRAM die", s: "cut", f: "var(--s3)", o: 0.3 }, { um: p.bondUm, t: "Hybrid bond", s: "", f: UF, o: 0.12, pitch: p.hybrid, pad: 5.1 / 9 }] : []), { um: hy ? 100 : dieUm, t: three ? "HBM base die" : "Logic die", s: hy ? "thinned to 100 µm, with TSVs" : "cut", f: SI, o: 0.35 }, { um: p.bump, t: three ? "Microbumps" : p.c4Only ? "C4 bumps" : "Microbumps", s: `${p.pitch} µm pitch, ${p.bump} µm tall`, f: UF, o: 0.12, pitch: p.pitch, pad: 0.5 },
    ...(three ? [{ um: 100, t: "Logic die", s: "thinned to 100 µm, with TSVs", f: SI, o: 0.35 }] : p.slab ? [{ um: p.slab, t: p.rdl ? "RDL interposer" : "Silicon interposer", s: `${p.slab} µm (assumed), ${p.wire} µm wires`, f: p.rdl ? ORG : SI, o: 0.25 }] : p.bridge ? [{ um: 75, t: "Silicon bridge", s: `under 75 µm, ${p.wire} µm wires`, f: SI, o: 0.25 }] : []),
    ...(p.c4Only ? [] : [{ um: C4.h, t: p.bridge ? "Substrate" : "C4 bumps", s: p.bridge ? "bridge sits in it" : `${C4.pitch} µm pitch, ${C4.h} µm tall`, f: p.bridge ? ORG : UF, o: p.bridge ? 0.2 : 0.12, ...(p.bridge ? {} : { pitch: C4.pitch, pad: 0.6 }) }]), ...(p.bridge ? [] : [{ um: 18, t: "Organic substrate", s: "cut", f: ORG, o: 0.25 }])];
  let at = y0; const H = top + rows.reduce((s, r) => s + r.um * k, 0) + 30;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Bump layers, to scale">{rows.map((r) => { const y = at, h = r.um * k; at += h; const n = r.pitch ? Math.floor(w / (r.pitch * k)) : 0; return <g key={r.t + r.s}><rect x={X0} y={y} width={w} height={h} fill={r.f} fillOpacity={r.o} stroke="var(--ink)" strokeWidth={0.6} />{Array.from({ length: n }, (_, i) => { const cx = X0 + (i + 0.5) * r.pitch! * k, rw = (r.pitch! * k * r.pad!) / 2; return <path key={i} d={`M${cx - rw * 0.86} ${y}Q${cx - rw * 1.14} ${y + h / 2} ${cx - rw * 0.86} ${y + h}H${cx + rw * 0.86}Q${cx + rw * 1.14} ${y + h / 2} ${cx + rw * 0.86} ${y}Z`} fill={CU} fillOpacity={0.75} />; })}
      {(r.t.includes("interposer") || r.t.includes("bridge")) && [3, 8].map((d) => <path key={d} d={`M${X0} ${y + d * k}H${X0 + w}`} stroke={CU} strokeWidth={1.5} strokeDasharray={d === 3 ? undefined : `${p.wire * k * 1.2} ${p.wire * k * 1.2}`} />)}
      <T x={X0 - 8} y={y + h / 2 + (r.um * k > 30 ? 0 : 4)} at="end" size={11} fill="var(--ink)">{r.t}</T>{r.um * k > 30 && <T x={X0 - 8} y={y + h / 2 + 13} at="end" size={9.5} fill="var(--ink-3)">{r.s.split(", ")[0]}</T>}{r.um * k > 48 && r.s.includes(", ") && <T x={X0 - 8} y={y + h / 2 + 25} at="end" size={9.5} fill="var(--ink-3)">{r.s.split(", ")[1]}</T>}{r.pitch && n > 1 && r.pitch < 20 && <T x={X0 + w} y={y - 5} at="end" size={10.5} fill="var(--ink)" halo>{`${r.pitch} µm pitch, ${r.um} µm layer`}</T>}{r.pitch && r.pitch >= 20 && n > 1 && <Dim x1={X0 + 0.5 * r.pitch * k} x2={X0 + 1.5 * r.pitch * k} y1={y + h / 2} y2={y + h / 2} label={`${r.pitch} µm`} off={3} />}</g>; })}
      <path d={`M${X0} ${H - 12}h${100 * k}m0 -3v6m${-100 * k} -6v6`} stroke="var(--ink)" fill="none" /><T x={X0 + 100 * k + 6} y={H - 8} size={10.5}>100 µm, both axes</T>
    </svg>
  );
}

/** Runs of this chip in each package, Qwen3-8B, decode, 16 users, 4,096 tokens of context, realistic settings. */
export const RUNS: Array<{ kind: string; name: string; tok: number; mj: number; w: number; bus: number; attach: number; note: string }> = [
  { kind: "interposer_25d", name: "2.5D, HBM beside the die", tok: 263.0, mj: 232.1, w: 61.0, bus: 1.127, attach: 0.2496, note: "" },
  { kind: "microbump_3d", name: "3D, HBM on the die", tok: 263.0, mj: 234.7, w: 61.7, bus: 1.53, attach: 0.0236, note: "" },
  { kind: "hybrid_bond_3d", name: "3D, 64 MiB SRAM die bonded", tok: 263.0, mj: 258.8, w: 68.0, bus: 1.127, attach: 0.2496, note: "" },
  { kind: "interposer_4chip", name: "2.5D, four chips", tok: 923.7, mj: 247.2, w: 228.3, bus: 1.127, attach: 0.2496, note: "" }];

export function PackageSheet({ ctx }: { ctx: Ctx; o: Opt }): ReactElement {
  const p = pack(ctx), f = ctx.run && plan(ctx), pins = bw(ctx, "hbm_attachment"), at = ctx.run?.boundaries.find((b) => b.name === "hbm_attachment"), S = ctx.run?.summary, cross = f ? Math.floor((f.blocks.die * 1e6) / p.pitch ** 2) : null, mJ = at?.actual_energy_j && ctx.run ? (1000 * at.actual_energy_j) / ctx.run.tokens_per_step : null, pj = at?.energy_per_bit_j ? at.energy_per_bit_j * 1e12 : null;
  const lead = p.flat ? `HBM sits beside the logic die and every bit crosses two rows of ${p.pitch} µm bumps and 4 mm of ${p.wire} µm wire.${pj && mJ && S ? ` That costs ${pj.toFixed(2)} pJ a bit, ${mJ.toFixed(1)} mJ of the ${(1000 * S.j_per_token).toFixed(0)} mJ in a token.` : ""}` : `HBM sits on a thinned logic die and every bit crosses one ${p.pitch} µm bump.${pj && mJ && S ? ` That costs ${pj.toFixed(3)} pJ a bit, ${mJ.toFixed(1)} mJ of the ${(1000 * S.j_per_token).toFixed(0)} mJ in a token, and all heat must leave through the memory.` : ""}`;
  return (
    <Sheet lead={lead}>
      <Fig title="Cross-section at the edge of the logic die, to one scale" caption={`Vertical and horizontal scales are the same. ${p.flat ? "The orange path is one HBM lane: down a bump, along the wiring, up into the base die." : "The orange line is one HBM lane."} Die, interposer and lid thicknesses are assumed; the HBM stack is 720 µm from Samsung's stated package height, 12 dice of 37 µm and 7 µm gaps, with the rest taken as base die.`}><Section p={p} /></Fig>
      <Fig title="The bump layers, 15 times larger" caption={`${cross ? `At this pitch the die has ${N(cross)} bump sites. ` : ""}A site carries one signal, supply or ground. ${p.flat && !p.c4Only ? "The two lines in the interposer are its routing layers, drawn at their depth and not at their 1 µm thickness." : ""}`}><Detail p={p} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">The same chip in four packages</h3>
        <Table head={["Qwen3-8B, 16 users", "tok/s", "mJ/token", "W", "HBM lane, pJ/bit"]} own={[RUNS.findIndex((r) => r.kind === p.kind)]} rows={RUNS.map((r) => [r.name, N(r.tok, 1), N(r.mj, 0), N(r.w, 1), r.attach.toFixed(r.attach < 0.1 ? 3 : 2)])} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">Runs with this step's default chip. No package changes the speed of one chip, because arrays and SRAM ports set it{pins ? `, not the ${tb(pins)} of HBM pins` : ""}. The bonded SRAM die leaks 6.9 W and holds 66 MB of weights, which removes 0.3% of the HBM traffic. Four chips give 3.5 times the speed at 7% more energy per token.</p></section>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">Published packages</h3>
        <Table head={["", "Pitch, µm", "Edge density, Tb/s per mm", "pJ/bit"]} own={[0]} rows={[["This package, bare lane without a PHY", p.kind === "hybrid_bond_3d" ? `${p.pitch}, ${p.hybrid}` : `${p.pitch}`, p.flat && ctx.run?.geometry.links.hbm_rdl ? N(Number(ctx.run.geometry.links.hbm_rdl.gbps_per_mm) / 1000, 2) : "", pj ? pj.toFixed(pj < 0.1 ? 3 : 2) : ""], ["UCIe on TSMC CoWoS, 3 nm, Cadence, 2026", "", "5.27", "0.29"], ["AIB on Intel EMIB, 2018", "55", "0.26", "0.85"], ["HBM3 PHY, UCIe consortium authors, 2025", "", "", "0.90"], ["AMD 3D V-Cache, hybrid bonded, 2021", "9", "", ""], ["UCIe-3D, hybrid bonded, modelled, 2024", "9", "", "0.03"]]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">{p.flat && at?.bytes_per_step && ctx.run && pj ? `The engine prices driver, wire, pads and receiver only. At the 0.90 pJ/bit of a whole HBM3 PHY the attachment would cost ${N((0.9e-12 * at.bytes_per_step * 8 * 1000) / ctx.run.tokens_per_step, 1)} mJ per token in place of ${N(mJ ?? 0, 1)}.` : "The engine prices driver, contact and receiver only, not a PHY."}</p></section>
    </Sheet>
  );
}
