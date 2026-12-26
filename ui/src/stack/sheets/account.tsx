import type { ReactElement } from "react";
import type { Ctx, PointResult } from "../types";
import { CARD, n0, s3 } from "./circuitkit";
import { share } from "./mac";
import { LANES, laneOf, state } from "./token";

/** One line of the account: how often, times how much each, is how much. */
export interface Entry { page: string; part: string; often: string; each: string; mj: number; /** seconds of the step it works */ busy?: number; /** drawn whether or not anything moves */ still?: boolean; off: string }

const big = (v: number, u: string) => (v >= 1e9 ? `${s3(v / 1e9)} G${u}` : v >= 1e6 ? `${s3(v / 1e6)} M${u}` : `${n0(v)} ${u}`);

/** The whole of a token's energy, largest first. The lines add up to the engine's total. */
export function account(ctx: Ctx, r: PointResult): Entry[] {
  const n = r.tokens_per_step, step = r.summary.step_time_s, per = step / n, row = (k: string) => r.boundaries.find((b) => b.name === k && b.present), unit = (k: string) => r.compute.find((c) => c.unit === k), w = Object.entries((r.background.by_component_w ?? {}) as Record<string, number>);
  const watts = (f: (k: string) => boolean) => w.filter(([k]) => f(k)).reduce((a, [, v]) => a + v, 0), slot = `${s3(per * 1e3)} ms`, out: Entry[] = [], cell = ctx.all.cells?.energy, all = watts((k) => k === "static");
  const standing = (page: string, part: string, p: number, off: string) => { if (p > 0) out.push({ page, part, often: slot, each: `${s3(p)} W`, mj: p * per * 1e3, still: true, off }); };
  const hbm = Math.min(all, cell ? (cell.standby_w_per_stack + cell.refresh_w_per_stack) * (Number(ctx.get("memory.hbm.stacks", 2)) || 0) : 0);
  standing("cells", "HBM standby and refresh", hbm, "69% above idle HBM3E"); standing("gating", "Leakage of the logic die", all - hbm, "30% low"); standing("clock", "Clocks", watts((k) => k.startsWith("clock:")), "30% low"); standing("heat", "Lost in the supply grid", watts((k) => k.includes("grid_loss")), "not checked");
  const moved = (page: string, part: string, key: string, off: string) => { const b = row(key); if (b?.actual_energy_j && b.bytes_per_step) out.push({ page, part, often: big(b.bytes_per_step / n, "B"), each: `${s3((b.actual_energy_j / (8 * b.bytes_per_step)) * 1e12)} pJ/bit`, mj: (1e3 * b.actual_energy_j) / n, busy: b.actual_time_s ?? undefined, off }); };
  moved("cells", "HBM transfers", "hbm", "up to 38% low"); moved("interposer", "Wires to HBM", "hbm_attachment", "6 to 13 times low"); moved("die", "HBM controllers", "memory_controller:hbm", "not checked"); moved("wire", "Bus across the die", "logic_controller_to_bank", "21% low to 1% high"); moved("hierarchy", "Shared SRAM", "sram", "60% high"); moved("hierarchy", "SRAM at the arrays", "local", "60% high");
  const mxu = unit("mxu"), m = ctx.all.mac?.gemmini ? share({ ...ctx, data: ctx.all.mac }) : null, arrays = (1e3 * (mxu?.actual_energy_j ?? 0)) / n;
  if (m && arrays) {
    const i8 = (1e3 * m.j8) / n, b16 = (1e3 * m.j16) / n;
    if (m.i8) out.push({ page: "mac", part: "INT8 multiply-adds", often: big(m.i8 / n, ""), each: `${s3(m.e8)} pJ`, mj: i8, busy: mxu?.actual_time_s ?? undefined, off: "1.2 to 2.1 times high" });
    if (m.b16) out.push({ page: "mac", part: "BF16 multiply-adds", often: big(m.b16 / n, ""), each: `${s3(m.e16)} pJ`, mj: b16, busy: mxu?.actual_time_s ?? undefined, off: "14% low to 8% high" });
    if (arrays - i8 - b16 > 0.01) out.push({ page: "array", part: "Writing weights and keys into the arrays", often: "", each: "", mj: arrays - i8 - b16, off: "not checked" });
  } else if (arrays) out.push({ page: "array", part: "Matrix arrays", often: "", each: "", mj: arrays, busy: mxu?.actual_time_s ?? undefined, off: "not checked" });
  const v = unit("vpu"); if (v?.actual_energy_j) out.push({ page: "model", part: "Vector units", often: big((v.flops_per_step ?? 0) / n, "op"), each: v.flops_per_step ? `${s3((v.actual_energy_j / v.flops_per_step) * 1e12)} pJ` : "", mj: (1e3 * v.actual_energy_j) / n, busy: v.actual_time_s ?? undefined, off: "not checked" });
  const rest = 1e3 * r.summary.j_per_token - out.reduce((a, e) => a + e.mj, 0);          // shown, never folded into another line
  if (Math.abs(rest) > 5e-3 * 1e3 * r.summary.j_per_token) out.push({ page: "token", part: rest > 0 ? "Not attributed to a part" : "Counted twice above", often: "", each: "", mj: rest, off: "not checked" });
  return out.filter((e) => e.mj !== 0).sort((a, b) => b.mj - a.mj);
}

interface Piece { name: string; v: number; color: string; text: string }
/** One quantity cut into its parts, to scale. A part too thin for its name keeps it in a tooltip. */
function Whole({ title, total, parts }: { title: string; total: string; parts: Piece[] }) {
  const sum = parts.reduce((a, p) => a + p.v, 0) || 1;
  return (
    <div><div className="mb-1 flex items-baseline justify-between"><span className="text-[12.5px] text-ink-2">{title}</span><span className="num text-[15px] font-semibold text-ink">{total}</span></div>
      <div className="flex h-11 w-full overflow-hidden rounded-[3px]" role="img" aria-label={`${title}: ${parts.map((p) => `${p.name} ${p.text}`).join(", ")}`}>{parts.map((p) => { const wide = p.v / sum; return (
        <div key={p.name} title={`${p.name}: ${p.text}, ${(100 * wide).toFixed(1)}%`} className={`flex min-w-0 flex-col justify-center overflow-hidden border-r border-bg last:border-r-0 ${wide > 0.085 ? "px-1.5" : ""}`} style={{ width: `${100 * wide}%`, background: p.color }}>
          {wide > 0.085 && <><span className="truncate text-[11px] leading-[1.25] font-medium" style={{ color: "#101317" }}>{p.name}</span><span className="num truncate text-[10.5px] leading-[1.25]" style={{ color: "#101317" }}>{p.text}</span></>}</div>); })}</div></div>
  );
}

const go = (page: string) => (window as any).stack?.go(page);

export function AccountSheet({ ctx }: { ctx: Ctx }): ReactElement {
  const r = ctx.run, s = state(ctx, { layer: 0, hbm: null, array: null }); if (!r || !s) return <p className="p-3 text-[12px] text-ink-3">Waiting for the first run.</p>;
  const list = account(ctx, r), total = 1e3 * r.summary.j_per_token, top = list[0]?.mj ?? 1, step = r.summary.step_time_s, by = new Map<string, number>(); for (const o of s.ops) by.set(o.bound, (by.get(o.bound) ?? 0) + o.time - o.rest);
  const waits = [...by].sort((a, b) => b[1] - a[1]), pace = waits[0]?.[0], tone = ["var(--s7)", "var(--s5)"], still = list.filter((e) => e.still), work = list.filter((e) => !e.still || e.mj < 0.01 * total), ms = (v: number) => `${(1e3 * v).toFixed(1)} ms`, rest = work.filter((e) => e.mj < 0.025 * total).reduce((a, e) => a + e.mj, 0);
  const time: Piece[] = [...waits.map(([k, v], i) => ({ name: laneOf(k)?.[1] ?? "Order", v, color: i ? tone[(i - 1) % 2] : "var(--s2)", text: ms(v) })), { name: "Fill, drain, latency", v: s.rest, color: waits.length % 2 ? "var(--s7)" : "var(--s5)", text: ms(s.rest) }].filter((p) => p.v > step * 1e-4);
  const energy: Piece[] = [...still.filter((e) => e.mj >= 0.01 * total).map((e, i) => ({ name: e.part, v: e.mj, color: i % 2 ? "var(--s5)" : "var(--s7)", text: `${s3(e.mj)} mJ` })), ...work.filter((e) => e.mj >= 0.025 * total).map((e, i) => ({ name: e.part, v: e.mj, color: i % 2 ? "var(--s3)" : "var(--s1)", text: `${s3(e.mj)} mJ` })), { name: "The rest", v: rest, color: "var(--s6)", text: `${s3(rest)} mJ` }].filter((p) => p.v > 0);
  const cell = "border-t border-rule py-[7px]", num = `${cell} num text-right whitespace-nowrap`, setter = LANES.find(([k]) => k === pace)?.[1];
  const slow = (e: Entry) => e.busy != null && ((pace === "memory:local" && e.part === "SRAM at the arrays") || (pace === "memory:sram" && e.part === "Shared SRAM") || (pace === "memory:hbm" && e.part === "HBM transfers") || (pace === "compute:mxu" && e.page === "mac") || (pace === "link:logic_controller_to_bank" && e.page === "wire"));
  return (
    <div className="flex flex-col gap-3 p-3">
      <figure className={`${CARD} flex flex-col gap-4`}>
        <Whole title="Energy of one token" total={`${s3(total)} mJ`} parts={energy} />
        <Whole title={`Time of one step, ${r.tokens_per_step} ${r.tokens_per_step === 1 ? "token" : "tokens"}, by what each moment waits for`} total={ms(step)} parts={time} />
        <ul className="flex flex-wrap gap-x-5 gap-y-1 text-[11.5px] text-ink-2">{([["var(--s7)", "drawn whether or not anything moves"], ["var(--s1)", "paid for work"], ["var(--s2)", `sets the pace${setter ? `: ${/^[A-Z]{2}/.test(setter) ? setter : setter.toLowerCase()}` : ""}`]] as const).map(([c, l]) => <li key={l} className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-[2px]" style={{ background: c }} />{l}</li>)}</ul>
      </figure>
      <figure className={CARD}><div className="overflow-x-auto"><table className="w-full border-collapse text-[12.5px]">
        <thead><tr className="text-left text-[11.5px] text-ink-3"><th className="pb-1.5 font-normal">Part</th><th className="pb-1.5 pl-3 text-right font-normal">A token uses</th><th className="pb-1.5 pl-3 text-right font-normal">at</th><th className="pb-1.5 pl-3 text-right font-normal">mJ</th><th className="w-[26%] pb-1.5 pl-2 font-normal" /><th className="pb-1.5 pl-3 text-right font-normal">Works, of the step</th><th className="pb-1.5 pl-3 text-right font-normal">Against real hardware</th></tr></thead>
        <tbody>{list.map((e) => <tr key={e.part} onClick={() => go(e.page)} className="cursor-pointer text-ink-2 hover:bg-hover">
          <td className={`${cell} pr-2`}><button type="button" className="text-left text-ink">{e.part}</button></td><td className={`${num} pl-3`}>{e.often}</td><td className={`${num} pl-3`}>{e.each}</td><td className={`${num} pl-3 font-semibold text-ink`}>{e.mj >= 100 ? e.mj.toFixed(0) : e.mj.toFixed(e.mj >= 1 ? 1 : 2)}</td>
          <td className={`${cell} pl-2`}><i className="block h-[11px] rounded-[1px]" style={{ width: `${Math.max(0.6, (100 * e.mj) / top)}%`, background: e.still ? "var(--s7)" : "var(--s1)" }} /></td>
          <td className={`${num} pl-3`} style={slow(e) ? { color: "var(--s2)", fontWeight: 600 } : undefined}>{e.busy != null ? `${((100 * e.busy) / step).toFixed(0)}%` : e.still ? "always" : ""}</td><td className={`${cell} pl-3 text-right text-[11.5px] ${e.off === "not checked" ? "text-ink-3" : ""}`}>{e.off}</td></tr>)}
          <tr className="font-semibold text-ink"><td className={cell}>One token</td><td className={num} /><td className={num} /><td className={`${num} pl-3`}>{s3(list.reduce((a, e) => a + e.mj, 0))}</td><td className={cell} /><td className={num} /><td className={cell} /></tr></tbody></table></div>
        <figcaption className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">Each line is a count times an energy. Select one for the circuit behind it. The last column is how far our number for that part was from a published or measured one, and says nothing about this chip, which has not been built.</figcaption></figure>
    </div>
  );
}
