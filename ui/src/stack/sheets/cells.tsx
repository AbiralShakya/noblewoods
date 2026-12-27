import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { Axes, Dim, Ext, Fig, Hatch, Sheet, T, Table, bw, card, line, scales, tb, type Axis } from "./mem";
import { cadence, CK_NS, simulate, type Clocks, type Cmd } from "./hbm4";
import { asap5, nodeName, nodeOf } from "./kit";

const STACK = 2.048e12, W = 600, GROUP = ["var(--s1)", "var(--s2)"], pct = (x: number, d = 0) => `${(100 * x).toFixed(d)}%`;
export const gapOf = (ctx: Ctx) => (ctx.get<string>("memory.hbm.timing", "ramulator") === "ramulator_gap_2" ? 2 : 3);
export const clocksOf = (ctx: Ctx, gap = gapOf(ctx)): Clocks => ({ ...ctx.all.cells.hbm4.clocks, nCCDR: gap });
const stored = (ctx: Ctx, gap: number, run: number, queue = 128): number | undefined => ctx.all.cells.hbm4.reads.find((r: number[]) => r[0] === gap && r[1] === queue && r[2] === run)?.[3];
/** Share of the pins from the stored Ramulator runs for this read length and queue, and how it splits. */
export function losses(ctx: Ctx, gap: number, run: number, queue: number) { const c = clocksOf(ctx, gap), got = stored(ctx, gap, run, queue) ?? stored(ctx, gap, run) ?? 0, col = c.nBL / cadence(c, ctx.all.cells.hbm4.stack_ids), ref = 1 - c.nRFC / c.nREFI; return { got, column: 1 - col, refresh: col * (1 - ref), rows: Math.max(0, col * ref - got) }; }

/* ---------- HBM4: commands and data against the clock ---------- */
function Timing({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const c = clocksOf(ctx), sids = ctx.all.cells.hbm4.stack_ids, s = simulate(c, sids, Number(o.run), Number(o.queue) / 2), N = 48, x0 = 88, px = (W - x0 - 10) / N, after = s.cmds.filter((m) => m.clk >= s.from + c.nRFC + 900);
  const pickAct = () => { const a = after.find((m) => m.name === "ACT"); return a ? a.clk - 4 : after[0].clk; }, pickRef = () => s.to - 40;
  const pickCross = () => { const rd = after.filter((m) => m.name === "RD"); for (let i = 12; i < rd.length; i++) if (rd[i].sid !== rd[i - 1].sid) return rd[i].clk - 22; return rd[0]?.clk ?? 0; };
  const t0 = o.window === "row" ? pickAct() : o.window === "refresh" ? pickRef() : pickCross(), X = (clk: number) => x0 + (clk - t0) * px, inside = (m: Cmd, d = 0) => m.clk + d >= t0 && m.clk + d < t0 + N, see = s.cmds.filter((m) => inside(m)), rd = see.filter((m) => m.name === "RD"), data = s.cmds.filter((m) => m.name === "RD" && m.clk + c.nCL + c.nBL > t0 && m.clk + c.nCL < t0 + N);
  const lane = 17, yCk = 18, yRow = 34, yCol = 62, yG = 122, yDq = yG + sids * 2 * lane + 34, H = yDq + 128, laneOf = (m: Cmd) => yG + (m.sid * 2 + m.bg) * lane;
  const pair = (ok: (a: Cmd, b: Cmd) => boolean, next = true): [Cmd, Cmd] | undefined => { for (let i = 1; i < rd.length; i++) for (let j = next ? i - 1 : 0; j < i; j++) if (ok(rd[j], rd[i])) return [rd[j], rd[i]]; };
  const S = pair((a, b) => a.sid === b.sid && a.bg !== b.bg && b.clk - a.clk === c.nCCDS), R = pair((a, b) => a.sid !== b.sid && b.clk - a.clk === c.nCCDR), L = pair((a, b) => a.sid === b.sid && a.bg === b.bg && b.clk - a.clk === c.nCCDL, false), first = rd.find((m) => m.clk + c.nCL + c.nBL <= t0 + N - 1 && m.clk > t0 + 1), act = see.find((m) => m.name === "ACT");
  const opens = new Map<number, number>(), bars: Array<[Cmd, number, number]> = []; for (const m of s.cmds) { if (m.clk > t0 + N) break; const k = m.sid * 16 + m.bg * 8 + m.bank; if (m.name === "ACT") opens.set(k, m.clk); if (m.name === "PRE") { const a = opens.get(k); if (a !== undefined && m.clk > t0) bars.push([m, a, m.clk]); opens.delete(k); } }
  opens.forEach((a, k) => bars.push([{ clk: a, name: "ACT", sid: k >> 4, bg: (k >> 3) & 1, bank: k & 7, row: 0, col: 0 }, a, t0 + N]));
  const covered = data.map((m) => m.clk + c.nCL).sort((a, b) => a - b), gaps: Array<[number, number]> = []; for (let i = 1; i < covered.length; i++) if (covered[i] > covered[i - 1] + c.nBL) gaps.push([covered[i - 1] + c.nBL, covered[i]]);
  const refAt = s.cmds.find((m) => m.name === "REF" && inside(m)), hex = (a: number, b: number, y: number, h: number) => `M${a} ${y + h / 2}L${a + 2.5} ${y}H${b - 2.5}L${b} ${y + h / 2}L${b - 2.5} ${y + h}H${a + 2.5}Z`, sx = (clk: number) => x0 + ((clk - s.from) / (s.to + c.nRFC - s.from)) * (W - x0 - 10);
  const label = (y: number, a: string, b?: string) => <><T x={x0 - 8} y={y} at="end" fill="var(--ink)">{a}</T>{b && <T x={x0 - 8} y={y + 12} at="end" size={9.5} fill="var(--ink-3)">{b}</T>}</>;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Commands and data of one HBM4 pseudochannel against time">
      <defs><Hatch id="idle" color="var(--ink-3)" /></defs>
      {Array.from({ length: N + 1 }, (_, i) => <path key={i} d={`M${x0 + i * px} ${yCk - 4}V${yDq + 26}`} stroke="var(--rule)" strokeWidth={i % 10 ? 0.5 : 1.1} />)}
      {Array.from({ length: Math.floor(N / 10) + 1 }, (_, i) => <T key={i} x={x0 + i * 10 * px} y={yCk - 7} at="middle" size={10} fill="var(--ink-3)">{`${i * 10 * CK_NS} ns`}</T>)}
      <path d={Array.from({ length: N }, (_, i) => `${i ? "" : `M${x0} ${yCk + 8}`}V${yCk}h${px / 2}V${yCk + 8}h${px / 2}`).join("")} stroke="var(--ink-3)" strokeWidth={0.8} fill="none" />{label(yCk + 8, "CK, 2 GHz")}
      {label(yRow + 13, "Row bus")}{label(yCol + 9, "Column bus", "RD, one clock")}<path d={`M${x0} ${yRow + 9}H${W - 10}M${x0} ${yCol + 9}H${W - 10}M${x0} ${yDq + 9}H${W - 10}`} stroke="var(--rule-strong)" />
      {see.filter((m) => m.name === "ACT").map((m) => <g key={`a${m.clk}`}><path d={hex(X(m.clk), X(m.clk + 1.5), yRow, 18)} fill="var(--bg)" stroke="var(--ink)" /><T x={X(m.clk + 1.5) + 4} y={yRow + 13} size={10.5} fill="var(--ink)" halo>{`ACT S${m.sid} G${m.bg} B${m.bank}`}</T></g>)}
      {see.filter((m, i, l) => m.name === "PRE" && (!i || l[i - 1].name !== "PRE")).map((m) => <g key={`p${m.clk}${m.bank}`}><path d={hex(X(m.clk), X(m.clk + 1), yRow, 18)} fill="var(--ink-3)" /><T x={X(m.clk + 1) + 4} y={yRow + 13} size={10.5} halo>PRE</T></g>)}
      {rd.map((m) => <rect key={m.clk} x={X(m.clk) + 0.5} y={yCol} width={px - 1} height={18} fill={GROUP[m.bg]} />)}
      {S && <><Ext d={`M${X(S[0].clk)} ${yCol + 18}V${yCol + 30}M${X(S[1].clk)} ${yCol + 18}V${yCol + 30}`} /><Dim x1={X(S[0].clk)} x2={X(S[1].clk)} y1={yCol + 28} y2={yCol + 28} at="start" label={`tCCDS ${c.nCCDS} ck`} /></>}
      {R && <><Ext d={`M${X(R[0].clk)} ${yCol + 18}V${yCol + 44}M${X(R[1].clk)} ${yCol + 18}V${yCol + 44}`} /><Dim x1={X(R[0].clk)} x2={X(R[1].clk)} y1={yCol + 42} y2={yCol + 42} at="start" label={`tCCDR ${c.nCCDR} ck, stack ID changes`} /></>}
      {Array.from({ length: sids * 2 }, (_, i) => <g key={i}><path d={`M${x0} ${yG + (i + 1) * lane}H${W - 10}`} stroke={i % 2 ? "var(--rule-strong)" : "var(--rule)"} /><T x={x0 - 8} y={yG + i * lane + 12.5} at="end" size={10.5}>{`S${i >> 1}  G${i & 1}`}</T><rect x={x0 - 84} y={yG + i * lane + 4} width={9} height={9} fill={GROUP[i & 1]} /></g>)}
      {bars.filter(([m]) => m.sid >= 0).map(([m, a, z], i) => <rect key={i} x={Math.max(x0, X(a))} y={laneOf(m) + 3} width={Math.max(0, Math.min(W - 10, X(z)) - Math.max(x0, X(a)))} height={lane - 6} fill={GROUP[m.bg]} opacity={0.16} />)}
      {rd.map((m) => <rect key={`g${m.clk}`} x={X(m.clk) + 0.5} y={laneOf(m) + 3} width={px - 1} height={lane - 6} fill={GROUP[m.bg]} />)}
      {L && <Dim x1={X(L[0].clk)} x2={X(L[1].clk)} y1={yG - 7} y2={yG - 7} at="start" label={`tCCDL ${c.nCCDL} ck = ${c.nCCDL * CK_NS} ns, one group`} />}{L && <Ext d={`M${X(L[0].clk)} ${yG - 10}V${laneOf(L[0]) + 3}M${X(L[1].clk)} ${yG - 10}V${laneOf(L[1]) + 3}`} />}
      {o.window === "row" && act && <Dim x1={X(act.clk)} x2={X(act.clk + c.nRCDRD)} y1={yRow + 23} y2={yRow + 23} off={4} label={`tRCD ${c.nRCDRD * CK_NS} ns to its first read`} />}
      {label(yDq + 13, "DQ, 32 pins", "box: stack ID")}
      {gaps.map(([a, b]) => { const l = Math.max(a, t0), r = Math.min(b, t0 + N); return r > l ? <rect key={a} x={X(l)} y={yDq} width={X(r) - X(l)} height={18} fill="url(#idle)" /> : null; })}
      {data.map((m) => { const a = Math.max(x0, X(m.clk + c.nCL)), b = Math.min(W - 10, X(m.clk + c.nCL + c.nBL)); return b - a > 6 ? <g key={`d${m.clk}`}><path d={hex(a, b, yDq, 18)} fill={GROUP[m.bg]} /><T x={(a + b) / 2} y={yDq + 13} at="middle" size={10.5} fill="#111">{m.sid}</T></g> : null; })}
      {first && <><Ext d={`M${X(first.clk)} ${yCol + 18}V${yDq + 38}M${X(first.clk + c.nCL)} ${yDq + 18}V${yDq + 38}`} /><Dim x1={X(first.clk)} x2={X(first.clk + c.nCL)} y1={yDq + 34} y2={yDq + 34} label={`read latency ${c.nCL} ck = ${c.nCL * CK_NS} ns`} /></>}
      {refAt && <g><rect x={X(refAt.clk)} y={yRow} width={W - 10 - X(refAt.clk)} height={yDq + 18 - yRow} fill="var(--ink-3)" opacity={0.14} /><T x={X(refAt.clk) - 6} y={yRow + 13} at="end" fill="var(--ink)" halo>{`REFab, all banks for ${c.nRFC * CK_NS} ns`}</T></g>}
      <g><T x={x0 - 8} y={yDq + 81} at="end" fill="var(--ink)">Refresh</T><rect x={x0} y={yDq + 68} width={W - 10 - x0} height={18} fill="var(--s1)" opacity={0.18} />{s.cmds.filter((m) => m.name === "REF").map((m) => <rect key={m.clk} x={sx(m.clk)} y={yDq + 68} width={sx(m.clk + c.nRFC) - sx(m.clk)} height={18} fill="var(--ink-3)" />)}
        <path d={`M${sx(t0)} ${yDq + 62}v30M${sx(t0 + N)} ${yDq + 62}v30`} stroke="var(--s2)" strokeWidth={1.2} /><T x={Math.min(sx(t0) + 6, W - 150)} y={yDq + 60} size={10.5} halo>{`the ${N * CK_NS} ns above`}</T>
        <Dim x1={sx(s.from)} x2={sx(s.to)} y1={yDq + 100} y2={yDq + 100} label={`tREFI ${(c.nREFI * CK_NS).toLocaleString()} ns`} off={-13} /><Ext d={`M${sx(s.from)} ${yDq + 86}v18M${sx(s.to)} ${yDq + 86}v18`} /><T x={sx(s.from) + 4} y={yDq + 81} size={10} fill="var(--bg)">{`${c.nRFC * CK_NS}`}</T></g>
    </svg>
  );
}

/** What the pins could carry, what takes it away, and what the rest of the chip accepts, on one axis. */
function Budget({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const stacks = Number(ctx.get("memory.hbm.stacks", 2)) || 2, peak = stacks * STACK, x0 = 76, w = W - x0 - 14, bus = bw(ctx, "logic_controller_to_bank"), hb = ctx.run?.boundaries.find((b) => b.name === "hbm"), used = hb?.bytes_per_step && ctx.run ? hb.bytes_per_step / ctx.run.summary.step_time_s : null, own = gapOf(ctx), X = (v: number) => x0 + (v / peak) * w, H = 156;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="Where the bandwidth of the HBM pins goes">
      <defs><Hatch id="col" color="var(--s2)" /><Hatch id="row" color="var(--s4)" gap={3.5} /></defs>
      {[3, 2].map((gap, i) => { const q = losses(ctx, gap, Number(o.run), Number(o.queue)), y = 26 + i * 40; let at = 0; const seg: Array<[string, number, string]> = [["data", q.got, "var(--s1)"], ["column spacing", q.column, "url(#col)"], ["refresh", q.refresh, "var(--ink-3)"], ["rows, queue", q.rows, "url(#row)"]];
        return <g key={gap}><T x={x0 - 8} y={y + 11} at="end" fill="var(--ink)" bold={gap === own}>{`tCCDR ${gap} ck`}</T><T x={x0 - 8} y={y + 23} at="end" size={9.5} fill="var(--ink-3)">{gap === own ? "this run" : ""}</T>{seg.map(([k, v, f]) => { const a = at; at += v; const wide = v * w, dark = k === "refresh"; return v > 0.001 ? <g key={k}><rect x={x0 + a * w} y={y} width={wide} height={26} fill={f} stroke="var(--bg)" opacity={gap === own || k !== "data" ? 1 : 0.55} />{wide > (k === "refresh" ? 44 : 62) && <T x={k === "data" && bus && bus / peak < v * 0.55 ? X(bus) + 8 : x0 + a * w + wide / 2} y={y + 17} at={k === "data" && bus && bus / peak < v * 0.55 ? "start" : "middle"} size={10.5} fill={k === "data" ? "#111" : dark ? "var(--bg)" : "var(--ink)"} halo={k === "column spacing"}>{k === "data" ? `${pct(v)} carries data, ${tb(v * peak)}` : k === "refresh" && wide < 66 ? `ref. ${pct(v)}` : k === "column spacing" && wide < 104 ? `columns ${pct(v)}` : k === "rows, queue" && wide < 100 ? `rows ${pct(v)}` : `${k} ${pct(v)}`}</T>}</g> : null; })}</g>; })}
      <path d={`M${x0} 108H${x0 + w}`} stroke="var(--ink-3)" />{Array.from({ length: Math.floor(peak / 1e12) + 1 }, (_, i) => <g key={i}><path d={`M${X(i * 1e12)} 108v4`} stroke="var(--ink-3)" /><T x={X(i * 1e12)} y={123} at="middle" size={10.5} fill="var(--ink-3)">{i ? (peak - i * 1e12 < 5e11 ? "" : `${i}`) : "0 TB/s"}</T></g>)}
      {bus && <g><path d={`M${X(bus)} 16V108`} stroke="var(--ink)" strokeWidth={1.6} /><T x={X(bus) + 5} y={14} size={10.5} fill="var(--ink)">{`on-die bus accepts ${tb(bus)}`}</T></g>}{used && <g><path d={`M${X(used)} 16V108`} stroke="var(--ink)" strokeDasharray="4 3" strokeWidth={1.4} /><T x={X(used)} y={140} at="middle" size={10.5} fill="var(--ink)">{`step average ${tb(used)}`}</T></g>}
      <T x={x0 + w} y={123} at="end" size={10.5} fill="var(--ink-3)">{`${tb(peak)}, pins`}</T>
    </svg>
  );
}

function Shares({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const own = gapOf(ctx), q = Number(o.queue), run = Number(o.run), A = { x: 50, y: 14, w: 312, h: 146 }, B = { x: 412, y: 14, w: 178, h: 146 }, END = 98304, at = (r: number) => (r ? r : END);
  const Y: Axis = { a: 0, b: 1, ticks: [[0, "0"], [0.25, "25%"], [0.5, "50%"], [0.75, "75%"], [1, "100%"]], title: "Share of the pins" }, X: Axis = { a: 32, b: END * 1.2, log: true, ticks: [[32, "32 B"], [256, "256 B"], [1024, "1 KiB"], [8192, "8 KiB"], [END, "stream"]], title: "Bytes read in a row in one pseudochannel" }, Q: Axis = { a: 26, b: 310, log: true, ticks: [[32, "32"], [64, "64"], [128, "128"], [256, "256"]], title: "Reads queued a channel" }, a = scales(A, X, Y), b = scales(B, Q, Y), rows: number[][] = ctx.all.cells.hbm4.reads;
  const mine = simulate(clocksOf(ctx), ctx.all.cells.hbm4.stack_ids, run, q / 2).share;
  return (
    <svg viewBox={`0 0 ${W} 200`} className="block w-full" role="img" aria-label="Share of the pins against read length and queue depth">
      <Axes b={A} X={X} Y={Y} /><Axes b={B} X={Q} Y={{ ...Y, title: "" }} />
      {[3, 2].map((gap) => { const p = rows.filter((r) => r[0] === gap && r[1] === 128).sort((m, n) => at(m[2]) - at(n[2])), k = rows.filter((r) => r[0] === gap && r[2] === 0), c = gap === own ? "var(--s1)" : "var(--ink-3)"; return <g key={gap}><path d={line(p.map((r) => [a.px(at(r[2])), a.py(r[3])]))} fill="none" stroke={c} strokeWidth={gap === own ? 2 : 1.3} />{p.map((r) => <circle key={r[2]} cx={a.px(at(r[2]))} cy={a.py(r[3])} r={2.4} fill={c} />)}<T x={a.px(5200)} y={a.py(p[p.length - 1][3]) + (gap === 2 ? -9 : 15)} fill={c} size={10.5} halo>{`tCCDR ${gap} ck`}</T>
        <path d={line(k.map((r) => [b.px(r[1]), b.py(r[3])]))} fill="none" stroke={c} strokeWidth={gap === own ? 2 : 1.3} />{k.map((r) => <circle key={r[1]} cx={b.px(r[1])} cy={b.py(r[3])} r={2.4} fill={c} />)}</g>; })}
      <circle cx={a.px(at(run))} cy={a.py(mine)} r={5.5} fill="none" stroke="var(--ink)" strokeWidth={1.6} />{run === 0 && <circle cx={b.px(q)} cy={b.py(mine)} r={5.5} fill="none" stroke="var(--ink)" strokeWidth={1.6} />}
    </svg>
  );
}

/* ---------- SRAM: cell layout, read path, waveforms ---------- */
const LAYERS: Array<[string, string, number]> = [["active", "var(--s6)", 0.55], ["poly", "var(--s2)", 0.75], ["contact", "var(--ink)", 0.9], ["metal1", "var(--s1)", 0.32], ["metal2", "var(--s7)", 0.22]];
function Layout({ ctx }: { ctx: Ctx }) {
  const { cell } = ctx.data, k = 172, ox = 46, oy = 34, H = 292, Y = (v: number) => oy + (cell.height_um - v) * k, w = cell.width_um * k, h = cell.height_um * k;
  return (
    <svg viewBox={`0 0 240 ${H + 40}`} className="block w-full" role="img" aria-label="Layout of the six-transistor cell, to scale"><clipPath id="cellclip"><rect x={ox - 18} y={oy - 14} width={w + 36} height={h + 28} /></clipPath>
      <g clipPath="url(#cellclip)">{LAYERS.map(([l, c, a]) => cell.shapes.filter((s: any[]) => s[0] === l).map((s: any[], i: number) => <rect key={`${l}${i}`} x={ox + s[1] * k} y={Y(s[4])} width={(s[3] - s[1]) * k} height={(s[4] - s[2]) * k} fill={c} opacity={a} />))}</g>
      <rect x={ox} y={oy} width={w} height={h} fill="none" stroke="var(--ink)" strokeDasharray="5 3" /><Dim x1={ox} x2={ox + w} y1={oy - 17} y2={oy - 17} label={`${cell.width_um} µm`} /><Dim x1={ox - 24} x2={ox - 24} y1={oy} y2={oy + h} label="" />
      <T x={ox - 30} y={oy + h / 2} at="middle" size={10.5} fill="var(--ink)" turn>{`${cell.height_um} µm`}</T>
      {([["M0, M1  205 nm", 0.67], ["M3, M2  135 nm", 0.315], ["M4, M5  90 nm", 1.2075]] as Array<[string, number]>).map(([t, y]) => <g key={t}><path d={`M${ox + w + 6} ${Y(y)}h7`} stroke="var(--ink-3)" /><T x={ox + w + 15} y={Y(y) + 3.5} size={10}>{t.split("  ")[0]}</T><T x={ox + w + 15} y={Y(y) + 14} size={10} fill="var(--ink-3)">{t.split("  ")[1]}</T></g>)}
      <path d={`M${ox} ${oy + h + 24}h${0.5 * k}m0 -3v6m${-0.5 * k} -6v6`} stroke="var(--ink)" fill="none" /><T x={ox + 0.5 * k + 6} y={oy + h + 28} size={10.5}>0.5 µm</T>
      <g transform={`translate(4 ${H + 32})`}>{LAYERS.map(([l, c, a], i) => <g key={l} transform={`translate(${[0, 47, 86, 137, 188][i]} 0)`}><rect y={-8} width={8} height={8} fill={c} opacity={a} /><T x={11} y={0} size={9.5}>{["active", "poly", "contact", "M1", "M2"][i]}</T></g>)}</g>
    </svg>
  );
}

/** A MOS transistor with its channel vertical at (x, y), gate on the left (or right). Drain and source leads are 14 long. */
function Mos({ x, y, p, flip, name, w, side = 1 }: { x: number; y: number; p?: boolean; flip?: boolean; name: string; w: string; side?: 1 | -1 }) {
  const s = flip ? 1 : -1, g = x + s * 12; return <g><path d={`M${x} ${y - 16}V${y - 8}H${x + s * 8}M${x} ${y + 16}V${y + 8}H${x + s * 8}M${x + s * 8} ${y - 11}V${y + 11}M${g} ${y - 9}V${y + 9}`} stroke="var(--ink)" fill="none" strokeWidth={1.3} />{p ? <circle cx={g + s * 3} cy={y} r={2.6} fill="var(--bg)" stroke="var(--ink)" /> : null}<path d={`M${g + s * (p ? 5.6 : 0)} ${y}h${s * (p ? 4.4 : 10)}`} stroke="var(--ink)" strokeWidth={1.3} />
    <T x={x + side * 5} y={y - 1} at={side > 0 ? "start" : "end"} size={9.5} fill="var(--ink)" halo>{name}</T><T x={x + side * 5} y={y + 9} at={side > 0 ? "start" : "end"} size={9} fill="var(--ink-3)" halo>{w}</T></g>;
}
/** The same turned a quarter: channel horizontal, gate above. */
function MosH({ x, y, p, name, w }: { x: number; y: number; p?: boolean; name: string; w: string }) { return <g><path d={`M${x - 16} ${y}H${x - 8}V${y - 8}M${x + 16} ${y}H${x + 8}V${y - 8}M${x - 11} ${y - 8}H${x + 11}M${x - 9} ${y - 12}H${x + 9}M${x} ${y - 12 - (p ? 5.6 : 0)}V${y - 24}`} stroke="var(--ink)" fill="none" strokeWidth={1.3} />{p && <circle cx={x} cy={y - 15} r={2.6} fill="var(--bg)" stroke="var(--ink)" />}<T x={x} y={y + 12} at="middle" size={9.5} fill="var(--ink)" halo>{name}</T><T x={x} y={y + 22} at="middle" size={9} fill="var(--ink-3)" halo>{w}</T></g>; }

export function readPath(ctx: Ctx) {
  const { macro: m, wave, devices: d } = ctx.data, cross = (col: number, v: number, up: boolean) => { for (let i = 1; i < wave.length; i++) if (wave[i][0] > 0.25 && (up ? wave[i][col] >= v && wave[i - 1][col] < v : wave[i][col] <= v && wave[i - 1][col] > v)) return wave[i - 1][0] + ((v - wave[i - 1][col]) / (wave[i][col] - wave[i - 1][col])) * 0.01; return NaN; };
  const at = (t: number, col: number) => { const i = Math.min(wave.length - 2, Math.floor(t / 0.01)); return wave[i][col] + ((t - wave[i][0]) / 0.01) * (wave[i + 1][col] - wave[i][col]); };
  const wl = cross(1, 0.5, true), se = 0.55, out = cross(6, 0.5, false), dv = at(se, 3) - at(se, 2), hi = cross(2, 0.9, false), lo = cross(2, 0.7, false), end = at(1.0, 2), cbl = (m.read_current_ua * (lo - hi)) / 0.2;
  return { wl, se, out, dv, cbl, end, mux: m.columns / m.word_bits, /** pJ a read: every column of the row swings, one supply */ swing: (m.columns * cbl * (1 - end) * 1) / 1000, read: m.read_pj_per_bit * m.word_bits, d };
}
function Path({ ctx }: { ctx: Ctx }) {
  const { devices: d } = ctx.data, r = readPath(ctx), c = d.cell, a = d.sense_amp, bl = 84, br = 396, L = 190, R = 290, Lw = { stroke: "var(--ink)", strokeWidth: 1.3, fill: "none" }, dot = (x: number, y: number) => <circle key={`${x},${y}`} cx={x} cy={y} r={2.3} fill="var(--ink)" />, vdd = (x: number, y: number) => <path d={`M${x - 8} ${y}H${x + 8}`} {...Lw} strokeWidth={2} />, gnd = (x: number, y: number) => <path d={`M${x - 8} ${y}H${x + 8}M${x - 5} ${y + 3}H${x + 5}M${x - 2} ${y + 6}H${x + 2}`} {...Lw} />;
  const nm = (n: string, w: number, x: number, y: number, at: "start" | "end") => <><T x={x} y={y - 1} at={at} size={10.5} fill="var(--ink)">{n}</T><T x={x} y={y + 11} at={at} size={10.5}>{w}</T></>;
  return (
    <svg viewBox="0 0 480 470" className="block w-full" role="img" aria-label="Read path: precharge, cell, column multiplexer and sense amplifier">
      <path d={`M${bl} 56V302M${br} 56V302`} {...Lw} strokeWidth={1.8} /><T x={bl - 8} y={76} at="end" fill="var(--ink)" bold>BL</T><T x={br + 8} y={76} fill="var(--ink)" bold>BR</T>
      <Mos x={bl} y={40} p name="" w="" /><Mos x={br} y={40} p flip name="" w="" />{vdd(bl, 24)}{vdd(br, 24)}<path d={`M${bl - 22} 40V8H${br + 22}V40`} stroke="var(--ink-3)" fill="none" /><T x={240} y={22} at="middle" size={10.5}>precharge, p_en_bar</T>
      <path d="M8 104H472" {...Lw} strokeWidth={1.8} /><T x={10} y={98} fill="var(--ink)" bold>WL</T><T x={472} y={98} at="end" size={10.5}>{`${d.wordline_cells} cells`}</T>
      <MosH x={130} y={168} name="" w="" /><MosH x={350} y={168} name="" w="" /><path d={`M130 144V104M350 144V104M${bl} 168H114M366 168H${br}M146 168H${L}M334 168H${R}`} {...Lw} />{dot(130, 104)}{dot(350, 104)}{dot(bl, 168)}{dot(br, 168)}{nm("M3", c.access, 124, 132, "end")}{nm("M2", c.access, 356, 132, "start")}
      <Mos x={L} y={140} p flip name="" w="" /><Mos x={R} y={140} p name="" w="" />{vdd(L, 124)}{vdd(R, 124)}<Mos x={L} y={206} flip name="" w="" /><Mos x={R} y={206} name="" w="" />{gnd(L, 222)}{gnd(R, 222)}<path d={`M${L} 156V190M${R} 156V190M${L + 22} 140V206M${R - 22} 140V206M${L + 22} 163H${R}M${R - 22} 183H${L}`} {...Lw} />{dot(L, 168)}{dot(R, 168)}{dot(R, 163)}{dot(L, 183)}{dot(L + 22, 163)}{dot(R - 22, 183)}
      {nm("M5", c.pull_up, L - 6, 138, "end")}{nm("M4", c.pull_up, R + 6, 138, "start")}{nm("M1", c.pull_down, L - 14, 204, "end")}{nm("M0", c.pull_down, R + 6, 204, "start")}<T x={L - 6} y={163} at="end" size={10.5} fill="var(--s2)" bold>0</T><T x={R + 6} y={163} size={10.5} fill="var(--ink)" bold>1</T><T x={240} y={157} at="middle" size={10.5}>Q̄</T><T x={240} y={196} at="middle" size={10.5}>Q</T>
      <path d={`M${bl + 5} 176H${L - 8}V220`} stroke="var(--s2)" strokeWidth={2} fill="none" strokeDasharray="6 3" /><T x={bl + 8} y={194} size={10.5} fill="var(--s2)" bold>{`${ctx.data.macro.read_current_ua.toFixed(0)} µA`}</T>
      {[bl, br].map((x) => { const q = x === bl ? -26 : 26; return <g key={x}><path d={`M${x} 246h${q}v6m-9 0h18m-18 5h18m-9 0v6`} {...Lw} />{gnd(x + q, 263)}</g>; })}<T x={bl - 42} y={250} at="end" size={10.5}>C_BL</T><T x={bl - 42} y={263} at="end" size={10.5} fill="var(--ink)">{`${r.cbl.toFixed(0)} fF`}</T><T x={br + 40} y={250} size={10.5}>{d.bitline_cells}</T><T x={br + 40} y={263} size={10.5}>cells</T>
      <rect x={bl - 22} y={284} width={44} height={20} fill="var(--bg)" stroke="var(--ink)" /><rect x={br - 22} y={284} width={44} height={20} fill="var(--bg)" stroke="var(--ink)" /><T x={bl} y={298} at="middle" size={10.5} fill="var(--ink)">{`${r.mux}:1`}</T><T x={br} y={298} at="middle" size={10.5} fill="var(--ink)">{`${r.mux}:1`}</T><T x={240} y={298} at="middle" size={10.5}>{`column multiplexer, sel[${r.mux - 1}:0]`}</T>
      <MosH x={130} y={372} p name="" w="" /><MosH x={350} y={372} p name="" w="" /><path d={`M${bl} 304V372H114M${br} 304V372H366M146 372H${L}M334 372H${R}`} {...Lw} /><T x={130} y={342} at="middle" size={10.5}>s_en</T><T x={350} y={342} at="middle" size={10.5}>s_en</T><T x={117} y={360} at="end" size={10.5}>{a.isolate_p}</T><T x={363} y={360} size={10.5}>{a.isolate_p}</T>
      <Mos x={L} y={344} p flip name="" w="" /><Mos x={R} y={344} p name="" w="" />{vdd(L, 328)}{vdd(R, 328)}<Mos x={L} y={406} flip name="" w="" /><Mos x={R} y={406} name="" w="" /><path d={`M${L} 360V390M${R} 360V390M${L + 22} 344V406M${R - 22} 344V406M${L + 22} 366H${R}M${R - 22} 384H${L}M${L} 422H${R}M240 422V428`} {...Lw} />{dot(L, 372)}{dot(R, 372)}{dot(R, 366)}{dot(L, 384)}{dot(L + 22, 366)}{dot(R - 22, 384)}{dot(240, 422)}
      <T x={L - 6} y={348} at="end" size={10.5}>{a.pair_p}</T><T x={L - 6} y={410} at="end" size={10.5}>{a.pair_n}</T><T x={R + 6} y={410} size={10.5}>{a.pair_n}</T><T x={R + 6} y={348} size={10.5}>{a.pair_p}</T><Mos x={240} y={444} name="" w="" />{gnd(240, 460)}<T x={212} y={448} at="end" size={10.5}>s_en</T><T x={248} y={448} size={10.5}>{a.tail}</T>
      <path d={`M${R - 22} 384H396M396 375L411 384L396 393ZM418 375L433 384L418 393ZM414 384H418M437 384H446`} {...Lw} /><circle cx={412.6} cy={384} r={1.8} {...Lw} /><circle cx={435} cy={384} r={1.8} {...Lw} /><T x={449} y={388} fill="var(--ink)" bold size={10.5}>dout</T><T x={396} y={408} size={10.5}>{`${a.out_p} / ${a.out_n}`}</T>
    </svg>
  );
}
function Waves({ ctx }: { ctx: Ctx }) {
  const { wave } = ctx.data, r = readPath(ctx), B = { x: 50, y: 20, w: 505, h: 170 }, X: Axis = { a: 0.2, b: 1.05, ticks: [0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, `${v.toFixed(1)}`]), title: "Time, ns" }, Y: Axis = { a: -0.02, b: 1.12, ticks: [[0, "0"], [0.5, "0.5"], [1, "1.0"]], title: "Volts" }, { px, py } = scales(B, X, Y), L: Array<[number, string, string]> = [[1, "word line", "var(--ink-2)"], [2, "BL", "var(--s1)"], [3, "BR", "var(--s3)"], [7, "s_en", "var(--ink-3)"], [6, "dout", "var(--s2)"]], ends: Record<number, number> = { 1: 0.1, 2: 0.17, 3: 1.06, 7: 0.93, 6: 0 }, ww = wave.filter((q: number[]) => q[0] >= 0.2 && q[0] <= 1.05);
  return (
    <svg viewBox="0 0 600 232" className="block w-full" role="img" aria-label="Voltages of one read, solved in SPICE"><Axes b={B} X={X} Y={Y} />
      {L.map(([c, n, col]) => <g key={n}><path d={line(ww.map((q: number[]) => [px(q[0]), py(q[c])]))} fill="none" stroke={col} strokeWidth={c === 7 ? 1.2 : 1.9} strokeDasharray={c === 7 ? "5 3" : undefined} />{c !== 1 && c !== 7 ? <T x={B.x + B.w + 6} y={py(ends[c]) + 4} fill={col} size={11}>{n}</T> : <T x={c === 1 ? px(0.285) : px(r.se) - 5} y={py(0.12)} at={c === 1 ? "start" : "end"} fill={col} size={10.5} halo>{n}</T>}</g>)}
      <Ext d={`M${px(r.wl)} ${py(0.5)}V${B.y - 8}M${px(r.se)} ${py(1.02)}V${B.y - 8}M${px(r.out)} ${py(0.5)}V${B.y - 8}`} /><Dim x1={px(r.wl)} x2={px(r.se)} y1={B.y - 5} y2={B.y - 5} label={`${((r.se - r.wl) * 1000).toFixed(0)} ps for the bit line`} /><Dim x1={px(r.se)} x2={px(r.out)} y1={B.y - 5} y2={B.y - 5} at="start" label={`${((r.out - r.se) * 1000).toFixed(0)} ps for the latch`} />
      <Dim x1={px(r.se)} x2={px(r.se)} y1={py(1.008)} y2={py(1.008 - r.dv)} label={`ΔV ${(r.dv * 1000).toFixed(0)} mV at s_en`} side={1} off={26} />
    </svg>
  );
}

/* ---------- The sheet ---------- */
const PUBLISHED_SRAM: string[][] = [["Intel 45 nm product cell, 2007", "0.346 µm²", "", ""], ["TSMC N2 macro, 2025", "", "38.1 Mb/mm²", ""]];
export function CellsSheet({ ctx, o }: { ctx: Ctx; o: Opt }): ReactElement {
  const run = ctx.run, S = run?.summary, hb = run?.boundaries.find((b) => b.name === "hbm");
  if (o.view === "sram") {
    const r = readPath(ctx), { macro: m, cell, cacti } = ctx.data, area = cell.width_um * cell.height_um, share = (m.rows * m.columns * area) / m.area_um2, mxu = run?.compute.find((c) => c.unit === "mxu"), clock = mxu?.peak_flops_per_s ? mxu.peak_flops_per_s / (2 * 4096 * (Number(ctx.get("compute.arrays.count", 8)) || 8)) : null;
    // at another node: the density of the compiled chip's own SRAM, which the engine scales from the macro drawn
    const mm2 = run?.geometry.dies.find((x) => x.role === "logic")?.sram_mm2, held = run?.levels.filter((l) => l.name === "local" || l.name === "sram").reduce((a, l) => a + (l.capacity_bytes ?? 0), 0);
    const own = nodeOf(ctx) !== "45" && mm2 && held ? [[`This chip, ${nodeName(ctx)}, scaled`, "", `${((held * 8) / (mm2 * 1e6)).toFixed(2)} Mb/mm²`, ""]] : [];
    return (
      <Sheet>
        <div className="grid grid-cols-[minmax(0,0.56fr)_minmax(0,1fr)] gap-3 @max-[600px]:grid-cols-1">
          <Fig title="Six-transistor cell, layout to scale" caption={`Bit lines and supplies run vertically on M2, the word line across on M1. Pull-down over access width is ${(205 / 135).toFixed(2)}, which holds node Q at ${(1000 * 0.129).toFixed(0)} mV during the read.`}><Layout ctx={ctx} /></Fig>
          <Fig title="Read path of one column" caption={`Widths in nm, all gates 50 nm long. The cell pulls BL down through M3 and M1 while BR stays high. ${r.mux} columns share a sense amplifier, so ${r.mux} bit-line pairs swing for each bit read.`}><Path ctx={ctx} /></Fig>
        </div>
        <Fig title="One read, solved in SPICE" caption={`The column has ${ctx.data.devices.bitline_cells} cells on each bit line; TT, 1.0 V, 25 °C. The latch is enabled 300 ps after the word line rises, a time set by the test bench. BL keeps falling after that, to ${r.end.toFixed(2)} V, because the word line stays high until 0.91 ns.${clock ? ` The macro needs ${(ctx.data.devices.min_period_ns * 1.92).toFixed(2)} ns between reads at the slow corner${nodeOf(ctx) === "45" ? "" : ", which the engine keeps at every node,"} and ${1e9 / clock < ctx.data.devices.min_period_ns * 1.92 ? `an array clock is only ${(1e9 / clock).toFixed(2)} ns, so the macro sets its own rate` : `gets ${(1e9 / clock).toFixed(2)} ns, one array clock`}.` : ""}`}><Waves ctx={ctx} /></Fig>
        <Fig title="Against other SRAM" caption={`${nodeOf(ctx) === "45" ? "" : `Drawn is the 45 nm macro: ${asap5(ctx) ? "ASAP5 has bit cells and no macro" : "no macro of this node was solved here"}. `}The open 45 nm cell is 2.7 times the area of a product cell and the macro 3.2 times the area CACTI gives, so SRAM areas at 45 nm are high. Bit-line charge sets the read energy, C_BL × ΔV × V_DD for each column, so it grows with rows per bit line and with the columns that share one sense amplifier.`}>
          <Table head={["", "Cell", "Macro density", "Read energy"]} own={[0]} rows={[...own, [nodeOf(ctx) === "45" ? "This chip, OpenRAM 4 KiB" : "The macro drawn, OpenRAM 4 KiB at 45 nm", `${area.toFixed(3)} µm²`, `${((m.bytes * 8) / m.area_um2).toFixed(2)} Mb/mm², cells ${pct(share)}`, `${m.read_pj_per_bit.toFixed(3)} pJ/bit`], ["CACTI 7, the same macro", "", `${((4096 * 8) / (cacti["4096"].area_mm2 * 1e6)).toFixed(2)} Mb/mm²`, `${cacti["4096"].read_pj_per_bit.toFixed(3)} pJ/bit`], ...PUBLISHED_SRAM]} /></Fig>
      </Sheet>
    );
  }
  const stacks = Number(ctx.get("memory.hbm.stacks", 2)) || 2, l = losses(ctx, gapOf(ctx), Number(o.run), Number(o.queue)), stand = (ctx.data.energy.standby_w_per_stack + ctx.data.energy.refresh_w_per_stack) * stacks, used = hb?.bytes_per_step && S ? hb.bytes_per_step / S.step_time_s : null, dyn = hb?.actual_energy_j && run ? (1000 * hb.actual_energy_j) / run.tokens_per_step : null, idle = S ? (1000 * stand) / S.tokens_per_s : null, sum = S ? 1000 * S.j_per_token : null;
  return (
    <Sheet>
      <Fig title="HBM4 at 8 Gb/s, one pseudochannel: commands and data against the clock" caption={`S is the stack ID (four dice each), G the bank group. Reads in one group must be ${ctx.all.cells.hbm4.clocks.nCCDL} clocks apart and a burst lasts 2, so two groups fill 4 of every 5 clocks. Hatching marks pins with no data. ${gapOf(ctx) === 3 ? "At a tCCDR of 3 clocks, changing the stack ID gains nothing." : "At a tCCDR of 2 clocks, a third group in another stack ID fills the empty clock."} The schedule is solved here clock by clock and holds ${pct(simulate(clocksOf(ctx), ctx.all.cells.hbm4.stack_ids, Number(o.run), Number(o.queue) / 2).share, 1)}; Ramulator 2.1 gives ${pct(l.got, 1)}.`}><Timing ctx={ctx} o={o} /></Fig>
      <Fig title={`Bandwidth of ${stacks} stack${stacks > 1 ? "s" : ""}: what the pins offer and what is left`} caption="Column spacing comes from bank-group limits, refresh from tRFC / tREFI, and the rest from row changes and a finite queue. The solid line is what the bus to the arrays takes, the dashed line what this decode step reads and writes on average."><Budget ctx={ctx} o={o} /></Fig>
      <Fig title="Share of the pins against read length and queue depth" caption="Left: 128 reads queued. Runs of 512 B to 2 KiB lose pins because two pages in one bank group can be open together. Right: an endless stream. Dots are stored Ramulator 2.1 runs, the ring is the schedule drawn above."><Shares ctx={ctx} o={o} /></Fig>
      <section className={card}><h3 className="mb-2 text-[12.5px] font-medium text-ink">What HBM costs this chip, and published parts</h3>
        <Table head={["", "Pins, TB/s", "Device, pJ/bit"]} own={[0]} rows={[[`This chip, ${stacks} × HBM4 at 8 Gb/s`, ((stacks * STACK) / 1e12).toFixed(2), ctx.data.energy.read_pj_per_bit.toFixed(2)], ...ctx.data.published.hbm.map((p: any) => [`${p.maker} ${p.part}, ${p.year}`, p.value.toFixed(2), ""]), ["Google TPU7x (Ironwood), 192 GiB, 2025", "7.38", ""], ...ctx.data.published.dram.map((p: any) => [`${p.maker} ${p.part}, ${p.year}`, "", p.value.toFixed(2)])]} />
        <p className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">{used && idle && dyn && sum ? `A token costs ${dyn.toFixed(0)} mJ in HBM transfers and ${idle.toFixed(0)} mJ in HBM standby and refresh, of ${sum.toFixed(0)} mJ in all. The pins are busy ${pct(used / (stacks * STACK), 1)} of the step.` : ""} Published device energies use other voltages and access patterns.</p></section>
    </Sheet>
  );
}
