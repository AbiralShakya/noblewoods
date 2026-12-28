import type { ReactElement } from "react";
import type { Ctx, OpRow } from "../types";
import { chip } from "../scenes/chip";
import { Arrow, Axes, BG, Box, Dim, EDGE, INK, INK2, INK3, Key, Lead, Ln, Pair, Plate, type Pt, RULE, Sheet, Slash, T, Table, curve, lin, log, n0, s3 } from "./circuitkit";
import { nodeName } from "./kit";

type Size = { m: number; k: number; n: number; copies: number; fmt: string };
export interface Picked { id: string; size: Size; row: OpRow | null }
export type Arrives = "skewed" | "together" | "dot_tiles";

/** The schedule of one operation on one array, in array clocks. Every figure is drawn from this. */
export interface Plan {
  R: number; C: number; count: number; hz: number | null; os: boolean; buffer: string; arrives: Arrives; bf: boolean; bits: number;
  /** Rows of weights written a clock; clocks an operand or sum takes to pass one row and one column. */
  n: number; hop: number; hc: number;
  /** Rows of A, folds along K, output folds and tiles for each array, and the rows of A that stream (K when sums stay). */
  M: number; len: number; folds: number; outs: number; tiles: number;
  load: number; bus: number; sums: number; overwrite: number; fill: number; port: number; level: "local" | "shared";
  /** Clocks from one tile's start to the next, and the resource that sets it. */
  T: number; why: string; arrayClk: number; sumsClk: number; opClk: number;
  /** Tiles between two drains, and passes the engine cuts the rows of A into (attention). */
  run: number; passes: number;
}
const up = Math.ceil;
export function planOf(c: { shape: [number, number]; count: number; load: number; hz: number | null; bus: number; sums: number; flow: string; buffer: string }, s: Size, arrives: Arrives, level: "local" | "shared" = "local", whole = false): Plan {
  const bf = s.fmt !== "int8", os = c.flow === "output_stationary", R = c.shape[0], C = bf ? c.shape[1] / 2 : c.shape[1], tile = arrives === "dot_tiles" && !bf, hop = tile ? 1 / 8 : bf ? 3 : 1, hc = tile ? 1 / 8 : 1, n = Math.min(c.load, R), bytes = bf ? 2 : 1;
  const M = os ? Math.min(s.m, R) : s.m, folds = os ? 1 : up(s.k / R), outs = up((s.copies * up(s.n / C) * (os ? up(s.m / R) : 1)) / c.count), tiles = folds * outs, len = os ? s.k : M, port = c.sums * (level === "shared" ? 2 : 1);
  const load = os ? 0 : up(R / n), bus = Number.isFinite(c.bus) ? (R * C * bytes) / c.bus : 0, sums = folds > 1 && Number.isFinite(port) ? (8 * M * C * (folds - 1)) / folds / port : 0, overwrite = !os && arrives === "together" && c.buffer === "pipelined" ? C + hop * (n - 1) : 0;
  const fill = tile ? R / 8 + C / 8 : Math.round(os ? R + C - 2 : bf && hop === 3 ? 3 * R + C : R + C - 2);
  const space = os ? Math.max(s.k, R) : c.buffer === "single" ? M + load + fill : c.buffer === "double" ? Math.max(M + fill, load) : Math.max(M, load, overwrite);
  const run = whole && !os ? tiles / Math.max(1, up(s.copies / c.count)) : folds, arrayClk = tiles * space + (c.buffer === "pipelined" || os ? (tiles / run) * fill : 0), sumsClk = tiles * sums, T = Math.max(space, sums, os ? 0 : bus);
  const why = T === space ? (os || space === M ? "rows of A" : space === overwrite ? "weights still in use" : space === load ? "weight loader" : "drain between tiles") : T === sums ? "partial-sum port" : "weights over the bus";
  return { R, C, count: c.count, hz: c.hz, os, buffer: c.buffer, arrives, bf, bits: 8 * bytes, n, hop, hc, M, len, folds, outs, tiles, load, bus, sums, overwrite, fill, port, level, T, why, arrayClk, sumsClk, opClk: Math.max(arrayClk, sumsClk, tiles * bus), run, passes: 1 };
}
/** First clock in which cell (r, c) works on tile b. Clock 0 is the first multiply of tile 0. */
export const starts = (p: Plan, b: number, r: number, c: number) => b * p.T + r * p.hop + c * p.hc;
/** Clock in which the spare weight register of cell (r, c) is written for tile b. */
export function writes(p: Plan, b: number, r: number, c: number) {
  const g = Math.floor(r / p.n); if (p.buffer === "single") return b * p.T - p.load + g;
  return p.arrives === "together" ? b * p.T + Math.floor(g * p.n * p.hop) - 1 : b * p.T - p.load + g + r * p.hop + c * p.hc;
}
export const arrivesOf = (ctx: Ctx): Arrives => { const a = ctx.get<string>("accuracy.weight_load", "skewed"); return a === "together" || a === "dot_tiles" ? a : "skewed"; };
export function plan(ctx: Ctx, op: Picked): Plan {
  const t = op.row?.terms_s, c = chip(ctx), att = op.row?.name === "attention", level = t && (t["memory:sram"] ?? 0) > (t["memory:local"] ?? 0) ? "shared" : "local", at = (q: number) => ({ ...planOf(c, { ...op.size, m: op.size.m / q, copies: op.size.copies * q }, arrivesOf(ctx), level, att), passes: q }), one = at(1);
  // Attention is one kernel of two products with equal tile counts. The engine may run the queries of a head in several passes, each with its own fill.
  if (!att || !op.row || !t?.["compute:mxu"] || !c.hz) return one;
  const clk = (t["compute:mxu"] / op.row.count) * c.hz; for (let q = 2; q <= op.size.m; q++) if (op.size.m % q === 0 && Math.abs(2 * at(q).arrayClk / clk - 1) < 0.01) return at(q);
  return one;
}
const HUE = ["var(--s1)", "var(--s3)"], LOADC = "var(--s4)";

function SpaceTime({ p }: { p: Plan }) {
  const last = p.fill + p.len, lead = p.os ? 0 : p.load, span = Math.max(last + 1.6 * p.T, 2.4 * p.T + p.len, 24);
  const gantt: Array<[string, number, number, string]> = [[p.os ? "Cell (0, 0) multiplies" : "Cell (0, 0) multiplies", 0, p.len, "var(--ink-2)"], ...(p.os ? [] : [["Weight loader writes", -p.load, p.load, LOADC] as [string, number, number, string]]), ...(!p.os && p.bus ? [["HBM bus brings weights", -p.load, p.bus, "var(--s7)"] as [string, number, number, string]] : []), ...(p.sums ? [["Partial-sum port, read and write", (p.R - 1) * p.hop, p.sums, "var(--s2)"] as [string, number, number, string]] : [])];
  const HR = 236, HC = 70, top = 58, yc = top + HR + 34, yg = yc + HC + 10, H = yg + gantt.length * 28 + 44, narrow = 640;
  return <Plate n={1} height={H} title={p.os ? "Space-time diagram: weights and activations stream, sums stay" : `Space-time diagram of one ${p.R} × ${p.C} array, to scale in rows, columns and clocks`}
    caption={`Read down for distance through the array and right for time. ${p.os ? "" : `Each tile of weights is written ${p.arrives === "together" ? "a whole row at once" : "just ahead of the activation wave"} into the spare register of every cell. `}The start-to-start spacing is ${s3(p.T)} clocks and is set by the ${p.why === "rows of A" ? "rows of A themselves" : p.why}. In the lower strip the resource whose bars touch is the limit. ${p.sums > p.M ? `The gap between bands is ${s3(p.T - p.M)} clocks in which no new row can enter.` : ""}`}
    draw={(w) => {
      const L = 58, x = lin(-lead - span * 0.015, span, L, w - 64, w > narrow ? 9 : 5), y = (r: number) => top + (r / p.R) * HR, yC = (c: number) => yc + (c / p.C) * HC, B: number[] = []; for (let b = 0; starts(p, b, 0, 0) - lead < span && b < 60; b++) B.push(b);
      const band = (b: number, c: number) => { const a = starts(p, b, 0, c), e = p.R * p.hop; return `M${x(a)} ${y(0)}L${x(a + p.len)} ${y(0)}L${x(a + p.len + e)} ${y(p.R)}L${x(a + e)} ${y(p.R)}Z`; };
      const load = (b: number, c: number) => { let d = ""; for (let r = 0; r < p.R; r++) { const t = writes(p, b, r, c); d += `M${x(t)} ${y(r)}H${x(t + 1)}V${y(r + 1) + 0.2}H${x(t)}Z`; } return d; };
      const clip = "st-rows", clipC = "st-cols", t0 = (p.R - 1) * p.hop, edge = p.C * p.hc, wideT = x(p.T) - x(0), wideM = x(p.len) - x(0), far = p.C - 1;
      return <>
        <defs><clipPath id={clip}><rect x={L} y={top} width={w - 64 - L} height={HR} /></clipPath><clipPath id={clipC}><rect x={L} y={yc} width={w - 64 - L} height={HC} /></clipPath></defs>
        {x.ticks.map((t) => <g key={t}><Ln d={`M${x(t)} ${top}V${top + HR}M${x(t)} ${yc}V${yc + HC}M${x(t)} ${yg}V${H - 40}`} c={RULE} /><T x={x(t)} y={H - 24} a="middle" s={10.5} c={INK3}>{n0(t)}</T></g>)}
        <g clipPath={`url(#${clip})`}>
          {B.map((b) => <path key={`f${b}`} d={band(b, far)} fill={HUE[b & 1]} fillOpacity={0.1} stroke={HUE[b & 1]} strokeWidth={1} strokeDasharray="4 3" />)}
          {B.map((b) => <path key={b} d={band(b, 0)} fill={HUE[b & 1]} fillOpacity={0.62} />)}
          {!p.os && B.map((b) => <path key={`w${b}`} d={load(b, 0)} fill={LOADC} />)}
        </g>
        <g clipPath={`url(#${clipC})`}>{B.map((b) => { const a = b * p.T + t0, s = p.os ? 1 : p.len, a0 = p.os ? b * p.T + p.len : a; return <path key={b} d={`M${x(a0)} ${yC(0)}L${x(a0 + s * (p.os ? p.R : 1))} ${yC(0)}L${x(a0 + s * (p.os ? p.R : 1) + edge)} ${yC(p.C)}L${x(a0 + edge)} ${yC(p.C)}Z`} fill={HUE[b & 1]} fillOpacity={0.62} />; })}</g>
        <rect x={L} y={top} width={w - 64 - L} height={HR} fill="none" stroke={INK3} /><rect x={L} y={yc} width={w - 64 - L} height={HC} fill="none" stroke={INK3} />
        {[0, p.R / 4, p.R / 2, (3 * p.R) / 4, p.R - 1].map((r) => <T key={r} x={L - 6} y={y(r + 0.5) + 3.5} a="end" s={10.5} c={INK3}>{r}</T>)}{[0, p.C - 1].map((c, i) => <T key={c} x={L - 6} y={yC(c + 0.5) + (i ? 1 : 7)} a="end" s={10.5} c={INK3}>{c}</T>)}
        <T x={14} y={top + HR / 2} a="middle" rot={-90}>Row, one weight of K each</T><T x={14} y={yc + HC / 2} a="middle" rot={-90}>Column</T>
        <T x={L} y={yc - 8}>{p.os ? "Finished sums shifted out" : `Partial sums leaving row ${p.R - 1}`}</T>
        {/* dimensions above the first tiles */}
        <Dim x1={x(0)} y1={top - 10} x2={x(p.len)} y2={top - 10} label={`${p.os ? "K" : "M"} = ${n0(p.len)}`} out={wideM < 62 ? "end" : undefined} c={INK2} />
        <Dim x1={x(0)} y1={top - 34} x2={x(p.T)} y2={top - 34} label={`tile to tile, T = ${s3(p.T)} clocks`} out={wideT < 160 ? "end" : undefined} />
        <Ln d={`M${x(0)} ${top - 38}V${top}M${x(p.T)} ${top - 38}V${top}`} c={EDGE} />
        <Dim x1={x(0)} y1={top + HR + 12} x2={x(t0 + (p.C - 1) * p.hc)} y2={top + HR + 12} label={`fill and drain, ${n0(p.fill)} clocks`} side={15} out={w - 64 - x(t0 + (p.C - 1) * p.hc) > 160 ? "end" : x(t0 + (p.C - 1) * p.hc) - x(0) > 370 ? undefined : "end"} />
        {(() => { const r = p.R * 0.6, a = x(starts(p, 0, r, far) + p.len * 0.5); return a < w - 74 && p.T > 11 ? <Lead x={a} y={y(r)} tx={Math.min(w - 210, a + 34)} ty={y(p.R * 0.42)}>{`tile 0, column ${far}`}</Lead> : null; })()}
        {(() => { const r = p.R * 0.36, a = x(starts(p, 0, r, 0)); return <T x={Math.max(L + 6, a - 12)} y={y(r) + 16} a={a - 12 > L + 110 ? "end" : "start"} halo>{a - 12 > L + 110 ? "tile 0, column 0" : ""}</T>; })()}
        {/* who is busy */}
        {gantt.map(([name, at, len, c], i) => { const gy = yg + i * 28 + 11, share = Math.min(1, len / p.T); return <g key={name}><rect x={L} y={gy} width={w - 64 - L} height={11} fill="var(--hover)" />{B.concat(B.length).map((b) => { const a = Math.max(x(at + b * p.T), L), e = Math.min(x(at + b * p.T + len), w - 64); return e > a ? <rect key={b} x={a} y={gy} width={Math.max(0.8, e - a - 0.8)} height={11} fill={c} opacity={share > 0.999 ? 0.95 : 0.5} /> : null; })}
          <T x={L} y={gy - 4} s={10.5}>{name}</T><T x={w - 58} y={gy + 9.5} c={share > 0.999 ? INK : INK2} b={share > 0.999}>{`${(100 * share).toFixed(0)}%`}</T></g>; })}
        <T x={(L + w - 64) / 2} y={H - 8} a="middle">{`Array clocks${p.hz ? ` of ${s3(1e9 / p.hz)} ns` : ""}`}</T>
      </>;
    }}>
    <Key items={[[<rect width={16} height={10} fill={HUE[0]} opacity={0.62} />, "Column 0 multiplying, tiles 0, 2, 4"], [<rect width={16} height={10} fill={HUE[1]} opacity={0.62} />, "tiles 1, 3, 5"], [<rect x={0.5} y={0.5} width={15} height={9} fill={HUE[0]} fillOpacity={0.1} stroke={HUE[0]} strokeDasharray="4 3" />, `The same tile in column ${p.C - 1}`], ...(p.os ? [] : [[<rect width={16} height={10} fill={LOADC} />, `Weight written into the spare register, ${p.n} rows a clock`] as [ReactElement, string]])]} />
  </Plate>;
}

/** The array's four edges in bits a clock, and one cell with its registers. */
function Edges({ p, mm2, whole }: { p: Plan; mm2: number; whole: number | null }) {
  const B = (bits: number) => { const b = bits / 8, s = p.hz ? (b * p.hz) / 1e9 : null; return `${n0(b)} B a clock${s ? `, ${s3(s)} GB/s` : ""}`; }, wide = Math.sqrt((mm2 * p.C) / p.R), tall = (wide * p.R) / p.C, sum = 32;
  return <Plate n={2} height={306} title="What crosses each edge of the array, and one cell" caption={`The bottom edge needs ${n0((2 * p.C * sum) / 8)} B a clock, a read and a write of every sum, while rows enter back to back.${Number.isFinite(p.port) ? ` The ${p.level} SRAM gives one array ${n0(p.port)} B a clock.` : ""} Edges grow with the side of the array and multipliers with its area.`}
    draw={(w) => {
      const ax = 60, ay = 76, aw = Math.min(150, w * 0.27), AH = Math.min(146, Math.max(56, (aw * p.R) / p.C)), px = ax + aw + 52, py = 66, pw = Math.min(250, w - px - 26), ph = 188, yA = py + 72, x1 = px + 12, xs = x1 + 58, xm = px + pw * 0.62, xw = Math.min(px + pw - 26, xm + 44), grey = INK3, hop = (y: number) => `V${y - 5}a5 5 0 0 1 0 10`;
      return <>
        <rect x={ax} y={ay} width={aw} height={AH} fill="var(--shell)" stroke={INK} />{[1, 2, 3, 4, 5, 6, 7].map((i) => <Ln key={i} d={`M${ax + (aw * i) / 8} ${ay}v${AH}M${ax} ${ay + (AH * i) / 8}h${aw}`} c={RULE} />)}
        <T x={ax + aw / 2} y={ay + AH / 2 - 3} a="middle" c={INK} halo>{`${p.R} × ${p.C} cells`}</T><T x={ax + aw / 2} y={ay + AH / 2 + 12} a="middle" s={10.5} halo>{p.bf ? "BF16 mesh" : `INT8 mesh, ${s3(mm2)} mm²`}</T>{whole && !p.bf && AH > 100 && <T x={ax + aw / 2} y={ay + AH / 2 + 27} a="middle" s={10.5} halo>{`of ${s3(whole)} with BF16`}</T>}
        {!p.os && p.arrives !== "together" && <path d={`M${ax} ${ay - 5}H${ax + aw}V${ay - 21}Z`} fill={LOADC} fillOpacity={0.35} stroke={INK2} />}<path d={`M${ax - 5} ${ay}V${ay + AH}H${ax - 19}Z`} fill={HUE[0]} fillOpacity={0.3} stroke={INK2} />
        <T x={8} y={14} c={INK}>{p.os ? `B, ${p.C} × ${p.bits} b` : `Weights, ${p.n} rows × ${p.C} × ${p.bits} b`}</T><T x={8} y={28} s={10.5} c={grey}>{B((p.os ? 1 : p.n) * p.C * p.bits)}</T><Arrow x1={ax + aw / 2} y1={34} x2={ax + aw / 2} y2={ay - 16} c={INK} />
        <T x={12} y={ay + AH / 2} a="middle" rot={-90} c={INK}>{`A, ${p.R} × ${p.bits} b`}</T><T x={26} y={ay + AH / 2} a="middle" rot={-90} s={10.5} c={grey}>{B(p.R * p.bits)}</T><Arrow x1={30} y1={ay + AH * 0.86} x2={ax - 18} y2={ay + AH * 0.86} c={INK} />
        {!p.bf && <Dim x1={ax} y1={ay + AH + 12} x2={ax + aw} y2={ay + AH + 12} label={`${s3(wide)} mm`} side={14} />}{!p.bf && Math.abs(tall / wide - 1) > 0.01 && <Dim x1={ax + aw + 9} y1={ay} x2={ax + aw + 9} y2={ay + AH} label={s3(tall)} side={5} />}
        <Arrow x1={ax + aw / 2} y1={ay + AH + 30} x2={ax + aw / 2} y2={ay + AH + 48} c={INK} /><T x={ax + aw / 2} y={ay + AH + 62} a="middle" c={INK}>{`Sums, ${p.C} × ${sum} b, read and write`}</T><T x={ax + aw / 2} y={ay + AH + 76} a="middle" s={10.5} c={grey}>{B(2 * p.C * sum)}</T>
        {/* the cell */}
        <rect x={px} y={py} width={pw} height={ph} fill="none" stroke={INK} strokeWidth={1.3} />
        <T x={px} y={py - 58} c={INK}>{`One ${p.bf ? "BF16" : "INT8"} cell`}</T>
        <T x={xs} y={py - 30} a="middle" s={10}>sum in</T><T x={xw} y={py - 30} a="middle" s={10}>weight in</T><T x={px - 8} y={yA - 24} a="end" s={10}>A in</T>
        {!p.os && <><Arrow x1={xw} y1={py - 24} x2={xw} y2={py + 10} c={INK} /><Slash x={xw} y={py - 12} n="" /><T x={xw + 7} y={py - 9} s={10}>{p.bits}</T><Box x={xw - 21} y={py + 10} w={42} h={18} fill="color-mix(in srgb, var(--s4) 30%, var(--bg))">next</Box><Arrow x1={xw} y1={py + 28} x2={xw} y2={py + 42} c={INK} /></>}
        <Box x={xw - 21} y={py + 42} w={42} h={18}>{p.os ? "B" : "W"}</Box>
        <Arrow x1={px - 24} y1={yA} x2={x1} y2={yA} c={INK} /><Slash x={px - 13} y={yA} n={String(p.bits)} /><Box x={x1} y={yA - 9} w={36} h={18} fill="color-mix(in srgb, var(--s1) 24%, var(--bg))">A</Box><Arrow x1={x1 + 36} y1={yA} x2={px + pw + 22} y2={yA} c={INK} /><circle cx={xm} cy={yA} r={2} fill={INK} />
        <Ln d={`M${xm} ${yA}V${yA + 16}`} c={INK} /><Ln d={`M${xw} ${py + 60}${hop(yA)}V${yA + 28}H${xm + 12}`} c={INK} />
        <circle cx={xm} cy={yA + 28} r={12} fill={BG} stroke={INK} /><T x={xm} y={yA + 32.5} a="middle" s={14} c={INK}>×</T>
        <Arrow x1={xm} y1={yA + 40} x2={xm} y2={yA + 52} c={INK} /><circle cx={xm} cy={yA + 64} r={12} fill={BG} stroke={INK} /><T x={xm} y={yA + 68.5} a="middle" s={14} c={INK}>+</T>
        <Ln d={`M${xs} ${py - 24}${hop(yA)}V${yA + 64}H${xm - 18}`} c={INK} /><Arrow x1={xm - 20} y1={yA + 64} x2={xm - 12} y2={yA + 64} c={INK} /><Slash x={xs} y={py - 12} n="" /><T x={xs + 7} y={py - 9} s={10}>{sum}</T>
        <Arrow x1={xm} y1={yA + 76} x2={xm} y2={yA + 88} c={INK} /><Box x={xm - 30} y={yA + 88} w={60} h={18} fill="color-mix(in srgb, var(--s2) 24%, var(--bg))">{p.bf ? "sum, 3 regs" : "sum"}</Box><Arrow x1={xm} y1={yA + 106} x2={xm} y2={py + ph + 22} c={INK} /><T x={xm + 8} y={py + ph + 16} s={10}>to the next row</T>
        <T x={px + pw + 4} y={yA + 14} s={10}>out</T>
      </>;
    }} />;
}

/** Share of peak against M, for this shape and for the same multipliers in taller or shorter arrays. */
export function busyAt(p: Plan, M: number, k = 1) {
  const R = p.R * k, folds = Math.max(1, (p.folds * p.R) / R), port = p.port * k, load = up(R / p.n), over = p.overwrite, fill = p.fill + (k - 1) * p.R * p.hop, sums = folds > 1 && Number.isFinite(port) ? (8 * M * p.C * (folds - 1)) / folds / port : 0;
  const space = p.os ? Math.max(M, load) : p.buffer === "single" ? M + load + fill : p.buffer === "double" ? Math.max(M + fill, load) : Math.max(M, load, over); return M / Math.max(space + (p.buffer === "pipelined" ? fill / Math.max(1, p.run / k) : 0), sums, p.bus * k);
}
function Busy({ p }: { p: Plan }) {
  const roof = Number.isFinite(p.port) ? Math.min(1, p.port / (8 * p.C)) : 1, now = busyAt(p, p.M);
  return <Plate n={3} height={306} title="Share of the multipliers in use, against rows of A per tile" caption={`At M = ${n0(p.M)} the array does ${(100 * now).toFixed(0)}% of its peak multiply-adds. Left of the knee it waits for weights. ${roof < 0.995 ? `Right of it the partial sums cap it at ${(100 * roof).toFixed(0)}%, whatever the batch. ` : "Right of it only the drain is lost. "}A column twice as tall adds twice as many products to a sum between two visits to SRAM, so it asks half as much of the SRAM port.`}
    draw={(w, h) => {
      const x = log(1, 1024, 50, w - 14, 2), y = lin(0, 1, h - 42, 34, 4), pts = (k: number): Pt[] => Array.from({ length: 121 }, (_, i) => { const m = 2 ** (i / 12); return [x(m), y(busyAt(p, m, k))]; }), X = Math.min(1024, p.M), knee = p.load;
      return <><Axes x={x} y={y} xl="M, rows of A streamed per tile (batch size in decode)" yl="Multiply-adds done / peak" fx={(v) => (w > 420 || Math.log2(v) % 2 === 0 ? n0(v) : "")} fy={(v) => `${Math.round(100 * v)}%`} />
        {!p.os && <><Ln d={curve(Array.from({ length: 61 }, (_, i) => { const m = 2 ** ((i / 60) * Math.log2(Math.max(1.01, knee))); return [x(m), y(m / knee)] as Pt; }))} c={LOADC} dash="5 3" w={1.3} /><T x={x(Math.max(1.05, knee * 0.8)) - 8} y={y(0.8)} a={x(Math.max(1.05, knee * 0.8)) > 150 ? "end" : "start"} c={LOADC} halo>{`loader, M / ${p.load}`}</T></>}
        {roof < 1 && <><Ln d={`M${x.r[0]} ${y(roof)}H${x.r[1]}`} c="var(--s2)" dash="5 3" w={1.3} /><T x={x.r[1]} y={y(roof) + (now >= roof ? 15 : -6)} a="end" s={10.5} halo>{`sum port, ${n0(p.port)} B / (8 B × ${p.C} columns)`}</T></>}
        {p.R < 256 && !p.os && <><Ln d={curve(pts(2))} c={INK3} w={1.4} /><T x={x(1024)} y={y(busyAt(p, 1024, 2) * 0.7)} a="end" halo>{`${2 * p.R} rows, half as many arrays`}</T></>}
        <Ln d={curve(pts(1))} c="var(--s1)" w={2.2} />
        <circle cx={x(X)} cy={y(now)} r={4} fill="var(--s1)" stroke={BG} strokeWidth={1.5} /><T x={x(X) + 2} y={y(now) + (now < 0.3 ? -12 : 21)} c={INK} b halo>{`this operation: M = ${n0(p.M)}, ${(100 * now).toFixed(0)}%`}</T></>;
    }} />;
}

export function ArraySheet({ ctx, op, p }: { ctx: Ctx; op: Picked; p: Plan }) {
  const r = ctx.run, d = ctx.data, us = (clk: number) => (p.hz ? `${s3((clk / p.hz) * 1e6)} µs` : "–"), mm2 = p.bf ? NaN : (d.int8_mesh_mm2 * p.R * p.C) / 4096, u = r?.compute.find((x) => x.unit === "mxu"), tok = r?.tokens_per_step ?? 1, clkW = Number((r?.background.by_component_w as Record<string, number> | undefined)?.["clock:mxu"] ?? NaN), peak = p.hz ? (p.count * p.R * p.C * p.hz) / 1e12 : null, term = op.row?.terms_s, per = (k: string) => (term?.[k] && op.row ? (term[k] / op.row.count) * 1e6 : null), fused = op.row?.name === "attention", engine = per("compute:mxu"), port = per(p.level === "shared" ? "memory:sram" : "memory:local");
  const s = op.size, use = u?.flops_per_step && u.peak_flops_per_s && r ? u.flops_per_step / u.peak_flops_per_s / r.summary.step_time_s : null, cost = r && u?.actual_energy_j ? [(u.actual_energy_j / tok) * 1e3, (clkW * r.summary.step_time_s * 1e3) / tok] : null;
  return <Sheet>
    <p className="text-[13px] text-ink"><code className="font-mono text-[12px]">{op.id}</code> {`(${n0(s.m)} × ${n0(s.k)}) × (${n0(s.k)} × ${n0(s.n)})${s.copies > 1 ? `, ${n0(s.copies)} copies` : ""}, ${s.fmt.toUpperCase()}: ${n0(p.tiles)} tiles on each of ${p.count} arrays, ${n0(p.run)} between drains. Array ${us(p.arrayClk)}, partial sums ${p.sumsClk ? us(p.sumsClk) : "none"}.`}{fused && p.passes > 1 ? <span className="text-ink-2">{` The engine runs the ${n0(s.m)} queries of a head in ${p.passes} passes of ${n0(p.M)}.`}</span> : null}{engine && port && !fused ? <span className="text-ink-2"> {`The engine's own terms are ${s3(engine)} µs and ${s3(port)} µs.`}</span> : null}</p>
    <SpaceTime p={p} />
    <Pair><Edges p={p} mm2={Number.isFinite(mm2) ? mm2 : p.R * p.C * 0.00355} whole={ctx.run?.geometry.mxu_mm2 ? ctx.run.geometry.mxu_mm2 / p.count : null} /><Busy p={p} /></Pair>
    <Table title="The same quantities on built machines" head={["", "Arrays", "Clock", "Clocks to load a tile", "Fill and drain", "Peak"]} rows={[
      { on: true, cells: [`This chip, ${nodeName(ctx)}`, `${p.count} of ${p.R} × ${p.C}`, p.hz ? `${n0(p.hz / 1e6)} MHz` : "–", p.os ? "–" : n0(p.load), n0(p.fill), peak ? `${s3(peak)} TMAC/s` : "–"] },
      ...d.published.map((x: any) => { const [a, , k] = x.size.split(/ of | x /), rows = Number(x.size.split(" of ")[1].split(" x ")[0]); return { cells: [`${x.maker} ${x.part}, ${x.year}, ${x.node}`, `${a} of ${rows} × ${k}`, `${n0(x.mhz)} MHz`, x.part === "TPU v1" ? "256" : "not published", n0(2 * rows - 2), `${s3((Number(a) * rows * Number(k) * x.mhz) / 1e6)} TMAC/s`] }; })]}
      note={<>{cost && use ? `On this chip and workload the arrays do ${(100 * use).toFixed(0)}% of their peak multiply-adds over the step. The multiply-adds and weight writes take ${s3(cost[0])} mJ per token, and the arrays' clock tree and registers another ${s3(cost[1])} mJ. ${r?.geometry.mxu_mm2 ? `The arrays fill ${n0(r.geometry.mxu_mm2)} mm² of the ${n0(r.geometry.dies[0].area_mm2)} mm² die. ` : ""}` : ""}Fill for the TPUs is rows + columns − 2, our arithmetic. NVIDIA publishes no pipeline depth for a tensor core, and describes no systolic array.</>} />
  </Sheet>;
}
