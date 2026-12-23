import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";

/** Three contacts between two dies, drawn to one scale, with the circuit, the die area and the temperature each one costs. */
const at = (t: Record<string, number>, p: number) => { const k = Object.keys(t).map(Number).sort((a, b) => a - b); if (p <= k[0]) return t[k[0]]; for (let i = 1; i < k.length; i++) if (p <= k[i]) { const f = (p - k[i - 1]) / (k[i] - k[i - 1]); return t[k[i - 1]] * (1 - f) + t[k[i]] * f; } return t[k[k.length - 1]]; };
export interface Contact { key: "c4" | "micro" | "hybrid"; name: string; pitch: number; gap: number; pad: number; esd: number; esdV: number; c: number; fj: number; perMm2: number; rth: number | null; color: string }
/** C = 2 (pad + ESD), E = C V^2 / 4 for random data. Heat: IBM, Pb-free microbumps at 50 um, and imec, hybrid bond with 17% copper (docs/results/engine_fixes.md, section 9). */
export function contacts(d: any, o: Opt): Contact[] {
  const T = d.technologies, make = (key: Contact["key"], name: string, pitch: number, gap: number, pad: number, own: number, rth: number | null, color: string): Contact => { const esdV = o.esd === "own" ? own : Number(o.esd), esd = d.esd_ff_per_v * esdV, c = 2 * (pad + esd); return { key, name, pitch, gap, pad, esd, esdV, c, fj: (c * Number(o.vdd) ** 2) / 4, perMm2: 1e6 / pitch ** 2, rth, color }; };
  return [make("c4", "C4 bump", 130, T.organic_c4.geometry.bump_height_um, T.organic_c4.pad_ff, T.organic_c4.geometry.esd_cdm_v, null, "var(--s4)"),
    make("micro", "Microbump", Number(o.micro), 0.36 * Number(o.micro), at(d.bump_pad_ff, Number(o.micro)), T.microbump_f2f.geometry.esd_cdm_v, 8.0, "var(--s2)"),
    make("hybrid", "Hybrid bond", Number(o.hybrid), 2, at(d.bond_pad_ff, Number(o.hybrid)), T.hybrid_bond.geometry.esd_cdm_v, 0.95, "var(--s1)")];
}
/** Die area under the contacts that carry `tb` TB/s at `rate` Gb/s each, half of all contacts being supply and ground. */
export const landing = (c: Contact, tb: number, rate: number) => (tb * 8000) / rate / 0.5 / c.perMm2;
export const memoryBandwidth = (ctx: Ctx) => (ctx.run?.boundaries.find((b) => b.name === "hbm")?.bandwidth_bytes_per_s ?? 4.096e12) / 1e12;
const f = (v: number, n = 3) => (v >= 1000 ? Math.round(v).toLocaleString() : v >= 100 ? v.toFixed(0) : String(Number(v.toPrecision(n))));

const INK = "var(--ink)", DIM = "var(--ink-3)", SOFT = "var(--ink-2)", mono = "JetBrains Mono, monospace";
function Dim({ x1, x2, y1, y2, label, side = 0 }: { x1: number; x2: number; y1: number; y2: number; label: string; side?: number }) {
  const flat = y1 === y2;
  return <g><path d={`M${x1} ${y1}L${x2} ${y2}`} stroke={SOFT} strokeWidth={1} markerStart="url(#dim)" markerEnd="url(#dim)" /><text x={flat ? (x1 + x2) / 2 : x1 + (side || 8)} y={flat ? y1 - 6 : (y1 + y2) / 2 + 4} textAnchor={flat ? "middle" : side < 0 ? "end" : "start"} fontSize={11} fill={INK} fontFamily={mono}>{label}</text></g>;
}

/** Cross-section: 2 px a micrometre, bottom die at one height. */
function Section({ list }: { list: Contact[] }) {
  const S = 2, W = 130 * S, left = 14, step = 284, base = 236, dieH = 44, beol = 7 * S;
  return (
    <svg viewBox="0 0 860 330" className="block w-full" role="img" aria-label="Cross-sections of a C4 bump, a microbump and a hybrid bond at one scale">
      <defs><marker id="dim" viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto-start-reverse"><path d="M0 1L7 4L0 7" fill="none" stroke={SOFT} /></marker><pattern id="si" width={7} height={7} patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V7" stroke="var(--rule-strong)" strokeWidth={1} /></pattern></defs>
      {list.map((c, i) => {
        const x = left + i * step, gap = c.gap * S, top = base - gap, n = Math.max(1, Math.floor(130 / c.pitch)), p = c.pitch * S, x0 = x + (W - (n - 1) * p) / 2, r = c.key === "c4" ? 33 * S : c.key === "micro" ? 0.27 * p : 0.285 * p;
        const die = (y: number, up: boolean) => <g><rect x={x} y={up ? y - beol - dieH : y + beol} width={W} height={dieH} fill="url(#si)" stroke={DIM} /><rect x={x} y={up ? y - beol : y} width={W} height={beol} fill="var(--bg)" stroke={DIM} />{[0.3, 0.55, 0.8].map((q) => <path key={q} d={`M${x} ${up ? y - beol * q : y + beol * q}h${W}`} stroke="var(--s2)" strokeWidth={1.2} strokeDasharray="9 5" opacity={0.75} />)}</g>;
        return (
          <g key={c.key}>
            <text x={x} y={16} fontSize={13} fontWeight={600} fill={INK}>{c.name}</text>
            {die(base, false)}{die(top, true)}
            <rect x={x} y={top} width={W} height={gap} fill={c.key === "hybrid" ? "var(--s1)" : "var(--s4)"} opacity={0.12} />
            {Array.from({ length: n }, (_, k) => { const cx = x0 + k * p; if (c.key === "hybrid") return <rect key={k} x={cx - r} y={top} width={2 * r} height={gap} fill="var(--s2)" />; const cap = c.key === "c4" ? 5 : gap * 0.34, bulge = r * 0.24; return <g key={k}><path d={`M${cx - r * 0.86} ${top + cap}Q${cx - r - bulge} ${(top + base) / 2} ${cx - r * 0.86} ${base - cap}H${cx + r * 0.86}Q${cx + r + bulge} ${(top + base) / 2} ${cx + r * 0.86} ${top + cap}Z`} fill="var(--ink-3)" opacity={0.55} stroke={SOFT} /><rect x={cx - r * 0.9} y={top} width={r * 1.8} height={cap} fill="var(--s2)" /><rect x={cx - r * 0.9} y={base - cap} width={r * 1.8} height={cap} fill="var(--s2)" /></g>; })}
            {n > 1 ? <Dim x1={x0} x2={x0 + p} y1={top - beol - dieH - 10} y2={top - beol - dieH - 10} label={p > 60 ? `${f(c.pitch)} µm pitch` : ""} /> : <Dim x1={x} x2={x + W} y1={top - beol - dieH - 10} y2={top - beol - dieH - 10} label="130 µm pitch" />}
            {n > 1 && p <= 60 && <text x={x0 + p + 8} y={top - beol - dieH - 6} fontSize={11} fill={INK} fontFamily={mono}>{`${f(c.pitch)} µm pitch`}</text>}
            {gap > 20 ? <Dim x1={x + 8} x2={x + 8} y1={top} y2={base} label="" /> : null}
            <text x={x} y={base + beol + dieH + 18} fontSize={11.5} fill={SOFT}>{c.key === "c4" ? "solder ball in underfill, 65 µm gap" : c.key === "micro" ? `copper pillars, solder cap, ${f(c.gap)} µm gap` : "copper to copper in oxide, 2 µm in all"}</text>
          </g>);
      })}
      <path d={`M${left} 322h${50 * S}`} stroke={INK} strokeWidth={2} /><text x={left + 50 * S + 8} y={326} fontSize={11} fill={INK} fontFamily={mono}>50 µm, all three sections</text>
    </svg>);
}

/** The same 130 um square from above. */
function Plan({ list }: { list: Contact[] }) {
  return <svg viewBox="0 0 420 168" className="block w-full" role="img" aria-label="Contacts in the same square of die">{list.map((c, i) => { const x = 6 + i * 140, n = Math.max(1, Math.floor(130 / c.pitch)), off = (130 - (n - 1) * c.pitch) / 2, r = c.key === "c4" ? 33 : c.pitch * 0.28; return <g key={c.key}><rect x={x} y={4} width={130} height={130} fill="none" stroke={DIM} />{Array.from({ length: n * n }, (_, k) => <circle key={k} cx={x + off + (k % n) * c.pitch} cy={4 + off + Math.floor(k / n) * c.pitch} r={r} fill={c.color} opacity={0.85} />)}<text x={x + 65} y={149} fontSize={11} textAnchor="middle" fill={INK} fontFamily={mono}>{`${Math.round(c.perMm2).toLocaleString()} /mm²`}</text><text x={x + 65} y={163} fontSize={10.5} textAnchor="middle" fill={DIM}>{c.name}</text></g>; })}</svg>;
}

/** What the driver sees: two pads and two ESD cells. */
function Circuit({ c }: { c: Contact }) {
  const cap = (x: number, name: string, v: number) => <g><path d={`M${x} 46v18M${x - 9} 64h18M${x - 9} 70h18M${x} 70v16M${x - 8} 86h16M${x - 5} 90h10M${x - 2} 94h4`} stroke={INK} strokeWidth={1.3} fill="none" /><text x={x} y={110} fontSize={10.5} textAnchor="middle" fill={SOFT}>{name}</text><text x={x} y={123} fontSize={10.5} textAnchor="middle" fill={INK} fontFamily={mono}>{`${f(v)} fF`}</text></g>;
  return <svg viewBox="0 0 420 128" className="block w-full" role="img" aria-label="Circuit of one contact"><path d="M22 28v36l30 -18zM374 28v36l30 -18z" fill="none" stroke={INK} strokeWidth={1.4} /><path d="M52 46H374" stroke={INK} strokeWidth={1.4} /><rect x={196} y={38} width={36} height={16} rx={3} fill={c.color} stroke={INK} /><text x={214} y={30} fontSize={11} textAnchor="middle" fill={INK}>{c.name.toLowerCase()}</text><text x={37} y={20} fontSize={10.5} textAnchor="middle" fill={SOFT}>driver</text><text x={388} y={20} fontSize={10.5} textAnchor="middle" fill={SOFT}>receiver</text>{cap(92, "ESD", c.esd)}{cap(154, "pad", c.pad)}{cap(272, "pad", c.pad)}{cap(334, "ESD", c.esd)}</svg>;
}

export function BondsSheet({ ctx, o, set }: { ctx: Ctx; o: Opt; set: (p: Opt) => void }): ReactElement {
  const d = ctx.data, list = contacts(d, o), sel = list.find((c) => c.key === o.focus) ?? list[1], tb = memoryBandwidth(ctx), rate = Number(o.rate), die = ctx.run?.geometry.dies.find((x) => x.role === "logic")?.area_mm2 ?? 840, side = Math.sqrt(die), q = Number(o.heat), V = Number(o.vdd);
  const beside = d.technologies.si_interposer_hbm, wireC = beside.wire_ff + 2 * (beside.pad_ff + d.esd_ff_per_v * (o.esd === "own" ? beside.geometry.esd_cdm_v : Number(o.esd))), rows = [...list.map((c) => ({ name: c.name, pad: 2 * c.pad, esd: 2 * c.esd, wire: 0, c: c.c })), { name: `${beside.geometry.channel_mm} mm interposer wire`, pad: 2 * beside.pad_ff, esd: wireC - beside.wire_ff - 2 * beside.pad_ff, wire: beside.wire_ff, c: wireC }], big = Math.max(...list.map((c) => c.c)), areas = list.map((c) => landing(c, tb, rate)), px = 150 / side, worst = Math.max(...list.map((c) => (c.rth ?? 0) * q), 1e-9);
  const card = "rounded-[6px] border border-rule bg-bg p-3", h = "mb-2 text-[12.5px] font-medium text-ink", cap = "mt-1.5 text-[11.5px] leading-[1.45] text-ink-3", num = "border-t border-rule py-1.5 pl-3 text-right whitespace-nowrap tabular-nums text-ink";
  return (
    <div className="flex flex-col gap-3 p-3">
      <figure className={card}><h3 className={h}>Cross-section through the joint, two dies face to face</h3><Section list={list} />
        <figcaption className={cap}>Pitch and gap are to scale. Solder and pad widths are drawn at about half the pitch. Dies are cut short: the hatched silicon is 100 to 775 µm thick. Dashed lines are each die's metal.</figcaption></figure>
      <div className="grid grid-cols-2 gap-3 @max-[820px]:grid-cols-1">
        <figure className={card}><h3 className={h}>The same 130 µm square of die, from above</h3><Plan list={list} /><figcaption className={cap}>Density goes as 1 / pitch². A {f(sel.pitch)} µm pitch gives {Math.round(sel.perMm2).toLocaleString()} contacts per mm².</figcaption></figure>
        <figure className={card}><div className="mb-2 flex flex-wrap items-center gap-3"><h3 className="flex-1 text-[12.5px] font-medium text-ink">Load on the driver</h3><span className="inline-flex overflow-hidden rounded-[5px] border border-rule-strong text-[11.5px]">{list.map((c) => <button key={c.key} type="button" aria-pressed={c === sel} onClick={() => set({ focus: c.key })} className={`px-2.5 py-0.5 ${c === sel ? "bg-accent-soft font-medium text-ink" : "text-ink-2"}`}>{c.name}</button>)}</span></div><Circuit c={sel} />
          <figcaption className={cap}>C = 2 × ({f(sel.pad)} + {f(sel.esd)}) = {f(sel.c)} fF. At {V} V a random bit takes C V² / 4 = {f(sel.fj)} fJ. The ESD cells are {f((100 * sel.esd) / (sel.pad + sel.esd), 2)}% of the load.</figcaption></figure>
      </div>
      <figure className={card}><h3 className={h}>Capacitance to switch for one bit</h3>
        <table className="w-full text-[12px]"><thead className="text-left text-[11px] text-ink-3"><tr><th className="font-normal">Path</th><th className="w-[44%] font-normal">pads, ESD cells (bars stop at {f(big, 2)} fF)</th><th className="text-right font-normal">fF</th><th className="text-right font-normal">fJ a bit at {V} V</th></tr></thead><tbody>{rows.map((r) => <tr key={r.name}><td className="border-t border-rule py-1.5 text-ink-2">{r.name}</td><td className="border-t border-rule"><span className="flex h-3 overflow-hidden">{r.wire ? <i className="block h-full w-full bg-ink-3 opacity-40" title="wire" /> : <><i className="block h-full" style={{ width: `${(100 * r.pad) / big}%`, background: "var(--s2)" }} /><i className="block h-full" style={{ width: `${(100 * r.esd) / big}%`, background: "var(--s5)" }} /></>}</span></td><td className={num}>{f(r.c)}</td><td className={num}>{f((r.c * V * V) / 4)}</td></tr>)}</tbody></table>
        <figcaption className={cap}>Orange is pads, pink is ESD. The last row is the wire HBM uses today, {f(wireC / list[2].c, 2)} times the hybrid bond's load, so its bar runs off the scale. Only the charge on the path is counted: clocking, receivers and serialisers are extra and dominate published links.</figcaption></figure>
      <div className="grid grid-cols-2 gap-3 @max-[820px]:grid-cols-1">
        <figure className={card}><h3 className={h}>Die area under the contacts for {f(tb)} TB/s</h3>
          <svg viewBox="0 0 420 176" className="block w-full" role="img" aria-label="Landing area beside the die, to scale"><rect x={8} y={8} width={150} height={150} fill="none" stroke={INK} strokeWidth={1.4} /><text x={12} y={172} fontSize={11} fill={INK} fontFamily={mono}>{`logic die ${f(die)} mm², ${f(side)} mm`}</text>{list.map((c, i) => { const s = Math.sqrt(areas[i]) * px, over = areas[i] > die; return over ? null : <rect key={c.key} x={8} y={158 - s} width={s} height={s} fill={c.color} opacity={0.75} />; })}
            {list.map((c, i) => <g key={c.key}><rect x={190} y={30 + i * 42} width={12} height={12} fill={c.color} /><text x={210} y={40 + i * 42} fontSize={12} fill={INK}>{c.name}</text><text x={210} y={55 + i * 42} fontSize={11} fill={areas[i] > die ? "var(--danger)" : SOFT} fontFamily={mono}>{`${f(areas[i])} mm², ${f((100 * areas[i]) / die, 2)}% of the die`}</text></g>)}</svg>
          <figcaption className={cap}>area = bandwidth / (rate per contact × signal share × density), at {rate} Gb/s each. Half of the contacts are taken as supply and ground, an assumption.</figcaption></figure>
        <figure className={card}><h3 className={h}>Temperature across the joint at {q} W/mm²</h3>
          <table className="w-full text-[12px]"><tbody>{list.map((c) => <tr key={c.key}><td className="border-t border-rule py-2 text-ink-2">{c.name}</td><td className="w-[36%] border-t border-rule">{c.rth && <i className="block h-3" style={{ width: `${(100 * c.rth * q) / worst}%`, background: c.color }} />}</td><td className={num}>{c.rth ? `${f(c.rth * q)} K` : "no measurement"}</td><td className={num}>{c.rth ? `${c.rth} mm²K/W` : ""}</td></tr>)}</tbody></table>
          <figcaption className={cap}>ΔT = R × q. Microbump: IBM, 50 µm pitch, lead-free. Hybrid bond: imec, 17% copper. The rest of the stack comes on top. A DRAM die above logic must stay below 85 to 95 °C.</figcaption></figure>
      </div>
    </div>);
}
