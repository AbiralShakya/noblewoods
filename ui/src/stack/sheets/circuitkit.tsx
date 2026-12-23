import type { CSSProperties, ReactElement, ReactNode } from "react";
import { useElementWidth } from "../../util";

/** What the circuit sheets share: plates measured in real pixels, axes, dimension lines and schematic symbols. */
export const INK = "var(--ink)", INK2 = "var(--ink-2)", INK3 = "var(--ink-3)", RULE = "var(--rule)", EDGE = "var(--rule-strong)", BG = "var(--bg)";
export type Pt = [number, number];
export const CARD = "min-w-0 rounded-[6px] border border-rule bg-bg p-3";
export const n0 = (v: number) => Math.round(v).toLocaleString("en-US");
/** Three significant digits, no exponent. */
export const s3 = (v: number) => (!Number.isFinite(v) ? "none" : v === 0 ? "0" : Math.abs(v) >= 1000 ? n0(v) : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : String(+v.toPrecision(3)));

/** One figure. `draw` gets the width in px, so type stays 11 px at every page width. */
export function Plate({ n, title, caption, height, draw, children }: { n: number; title: string; caption?: ReactNode; height: number | ((w: number) => number); draw: (w: number, h: number) => ReactNode; children?: ReactNode }) {
  const [ref, w] = useElementWidth<HTMLDivElement>(), h = typeof height === "number" ? height : height(w);
  return (
    <figure className={CARD}><h3 className="mb-1.5 text-[12px] font-medium text-ink"><span className="text-ink-3">Fig. {n}</span>{"  "}{title}</h3>
      <div ref={ref} className="w-full"><svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="block" role="img" aria-label={title} fontSize={11}>{draw(w, h)}</svg></div>
      {children}{caption && <figcaption className="mt-1.5 text-[11.5px] leading-[1.45] text-ink-3">{caption}</figcaption>}</figure>
  );
}
export const Sheet = ({ children }: { children: ReactNode }) => <div className="flex flex-col gap-3 p-3">{children}</div>;
export const Pair = ({ children, cols = "grid-cols-2" }: { children: ReactNode; cols?: string }) => <div className={`grid ${cols} gap-3 @max-[760px]:grid-cols-1`}>{children}</div>;

interface TP { x: number; y: number; children: ReactNode; s?: number; a?: "start" | "middle" | "end"; c?: string; b?: boolean; halo?: boolean; rot?: number; mono?: boolean }
export const T = ({ x, y, children, s = 11, a = "start", c = INK2, b, halo, rot, mono }: TP) => <text x={x} y={y} fontSize={s} textAnchor={a} fill={c} fontWeight={b ? 600 : undefined} fontFamily={mono ? "var(--font-mono)" : undefined} transform={rot ? `rotate(${rot} ${x} ${y})` : undefined} style={halo ? HALO : undefined}>{children}</text>;
const HALO: CSSProperties = { paintOrder: "stroke", stroke: "var(--bg)", strokeWidth: 4, strokeLinejoin: "round" };
export const Ln = ({ d, c = INK2, w = 1, dash, o }: { d: string; c?: string; w?: number; dash?: string; o?: number }) => <path d={d} fill="none" stroke={c} strokeWidth={w} strokeDasharray={dash} opacity={o} />;

/** A dimension line with 45 degree ticks. Horizontal when y1 = y2. The label sits on the line, or outside when the gap is small. */
export function Dim({ x1, y1, x2, y2, label, side = -5, c = INK2, out }: { x1: number; y1: number; x2: number; y2: number; label: string; side?: number; c?: string; out?: "start" | "end" }) {
  const tick = (x: number, y: number) => `M${x - 3} ${y + 3}L${x + 3} ${y - 3}`, flat = y1 === y2, mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  return <g><Ln d={`M${x1} ${y1}L${x2} ${y2}${tick(x1, y1)}${tick(x2, y2)}`} c={c} />
    {flat ? <T x={out === "end" ? x2 + 7 : out === "start" ? x1 - 7 : mx} y={out ? y1 + 4 : y1 + side} a={out === "end" ? "start" : out === "start" ? "end" : "middle"} c={INK} halo>{label}</T> : <T x={x1 + side} y={my + 4} a={side < 0 ? "end" : "start"} c={INK} halo>{label}</T>}</g>;
}
export const Arrow = ({ x1, y1, x2, y2, c = INK2, w = 1 }: { x1: number; y1: number; x2: number; y2: number; c?: string; w?: number }) => { const L = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / L, uy = (y2 - y1) / L, k = 6; return <g><Ln d={`M${x1} ${y1}L${x2 - ux * k} ${y2 - uy * k}`} c={c} w={w} /><path d={`M${x2} ${y2}L${x2 - ux * k - uy * 2.6} ${y2 - uy * k + ux * 2.6}L${x2 - ux * k + uy * 2.6} ${y2 - uy * k - ux * 2.6}Z`} fill={c} /></g>; };
/** A leader from a point on the drawing to its label. */
export const Lead = ({ x, y, tx, ty, children, a = "start", c = INK2 }: { x: number; y: number; tx: number; ty: number; children: ReactNode; a?: "start" | "middle" | "end"; c?: string }) => <g><Ln d={`M${x} ${y}L${tx} ${ty}`} c={INK3} w={0.8} /><circle cx={x} cy={y} r={1.7} fill={INK3} /><T x={tx + (a === "end" ? -4 : a === "start" ? 4 : 0)} y={ty + 4} a={a} c={c} halo>{children}</T></g>;

export type Scale = ((v: number) => number) & { d: [number, number]; r: [number, number]; ticks: number[] };
export function lin(d0: number, d1: number, r0: number, r1: number, want = 5): Scale {
  const f = ((v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0)) as Scale, raw = (d1 - d0) / want, p = 10 ** Math.floor(Math.log10(raw || 1)), q = raw / p, step = (q < 1.5 ? 1 : q < 3.5 ? 2 : q < 7.5 ? 5 : 10) * p;
  f.d = [d0, d1]; f.r = [r0, r1]; f.ticks = []; for (let v = Math.ceil(d0 / step - 1e-9) * step; v <= d1 + step * 1e-6; v += step) f.ticks.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12)); return f;
}
export function log(d0: number, d1: number, r0: number, r1: number, base = 10): Scale {
  const L = Math.log(d1 / d0), f = ((v: number) => r0 + (Math.log(Math.max(v, 1e-300) / d0) / L) * (r1 - r0)) as Scale;
  f.d = [d0, d1]; f.r = [r0, r1]; f.ticks = []; for (let e = Math.ceil(Math.log(d0) / Math.log(base) - 1e-9); base ** e <= d1 * 1.0001; e++) f.ticks.push(+(base ** e).toPrecision(10)); return f;
}
/** Left and bottom axes with ticks, light grid lines, names and units. */
export function Axes({ x, y, xl, yl, fx = s3, fy = s3, grid = true }: { x: Scale; y: Scale; xl: string; yl: string; fx?: (v: number) => string; fy?: (v: number) => string; grid?: boolean }) {
  const [l, r] = x.r, [b, t] = y.r;
  return <g>{grid && <Ln d={y.ticks.map((v) => `M${l} ${y(v)}H${r}`).join("")} c={RULE} />}<Ln d={`M${l} ${t}V${b}H${r}${x.ticks.map((v) => `M${x(v)} ${b}v4`).join("")}${y.ticks.map((v) => `M${l} ${y(v)}h-4`).join("")}`} c={INK3} />
    {x.ticks.map((v) => <T key={v} x={x(v)} y={b + 15} a="middle" s={10.5} c={INK3}>{fx(v)}</T>)}{y.ticks.map((v) => <T key={v} x={l - 7} y={y(v) + 3.5} a="end" s={10.5} c={INK3}>{fy(v)}</T>)}
    <T x={(l + r) / 2} y={b + 30} a="middle">{xl}</T><T x={l} y={t - 8} a="start">{yl}</T></g>;
}
export const curve = (p: Pt[]) => p.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join("");

/** Schematic symbols. Transistors: gate at (x, y), channel to the right; returns drain and source at x + 16. */
export const Mos = ({ x, y, p, size, name, c = INK, flip }: { x: number; y: number; p?: boolean; size?: string; name?: string; c?: string; flip?: boolean }) => { const k = flip ? -1 : 1, X = (v: number) => x + k * v; return <g><Ln d={`M${X(p ? 1 : 0)} ${y}H${X(p ? 1 : 7)}M${X(7)} ${y - 8}V${y + 8}M${X(10)} ${y - 9}V${y + 9}M${X(10)} ${y - 7}H${X(16)}V${y - 14}M${X(10)} ${y + 7}H${X(16)}V${y + 14}`} c={c} w={1.2} />{p && <circle cx={X(4.4)} cy={y} r={2.4} fill={BG} stroke={c} strokeWidth={1.1} />}
  {(size || name) && <T x={X(20)} y={y + (name && size ? -1 : 4)} a={flip ? "end" : "start"} s={10} c={INK2}>{name ?? size}</T>}{name && size && <T x={X(20)} y={y + 10} a={flip ? "end" : "start"} s={10} c={INK2}>{size}</T>}</g>; };
export const Gnd = ({ x, y, c = INK }: { x: number; y: number; c?: string }) => <Ln d={`M${x} ${y}v4M${x - 6} ${y + 4}h12M${x - 4} ${y + 7}h8M${x - 2} ${y + 10}h4`} c={c} w={1.1} />;
export const Vdd = ({ x, y, t = "VDD", c = INK }: { x: number; y: number; t?: string; c?: string }) => <g><Ln d={`M${x} ${y}v-5M${x - 7} ${y - 5}h14`} c={c} w={1.2} /><T x={x} y={y - 9} a="middle" s={10}>{t}</T></g>;
export const Inv = ({ x, y, k = 1, c = INK, fill = BG }: { x: number; y: number; k?: number; c?: string; fill?: string }) => <g><path d={`M${x} ${y - 9 * k}L${x + 16 * k} ${y}L${x} ${y + 9 * k}Z`} fill={fill} stroke={c} strokeWidth={1.2} /><circle cx={x + 16 * k + 2.4} cy={y} r={2.4} fill={fill} stroke={c} strokeWidth={1.1} /></g>;
export const Res = ({ x, y, w = 34, c = INK }: { x: number; y: number; w?: number; c?: string }) => { const n = 6, d = (w - 8) / n; return <Ln d={`M${x} ${y}h4l${d / 2} -4${Array.from({ length: n - 1 }, (_, i) => `l${d} ${i % 2 ? -8 : 8}`).join("")}l${d / 2} ${n % 2 ? 4 : -4}`.replace(/$/, `L${x + w} ${y}`)} c={c} w={1.1} />; };
export const Cap = ({ x, y, h = 16, c = INK }: { x: number; y: number; h?: number; c?: string }) => <Ln d={`M${x} ${y}v${h / 2 - 2}M${x - 6} ${y + h / 2 - 2}h12M${x - 6} ${y + h / 2 + 2}h12M${x} ${y + h / 2 + 2}v${h / 2 - 2}`} c={c} w={1.1} />;
export const Box = ({ x, y, w, h, children, c = INK2, fill = BG, s = 10.5 }: { x: number; y: number; w: number; h: number; children?: ReactNode; c?: string; fill?: string; s?: number }) => <g><rect x={x} y={y} width={w} height={h} fill={fill} stroke={c} strokeWidth={1.1} />{children && <T x={x + w / 2} y={y + h / 2 + 3.8} a="middle" c={INK} s={s}>{children}</T>}</g>;
/** A bus slash with its width in bits. */
export const Slash = ({ x, y, n, up = -7 }: { x: number; y: number; n: string; up?: number }) => <g><Ln d={`M${x - 3} ${y + 5}L${x + 3} ${y - 5}`} c={INK} /><T x={x} y={y + up} a="middle" s={10} halo>{n}</T></g>;

/** A plain engineering table. The row flagged `on` is this chip. */
export function Table({ head, rows, note, title }: { title: string; head: string[]; rows: Array<{ on?: boolean; cells: ReactNode[] }>; note?: ReactNode }): ReactElement {
  return <figure className={CARD}><h3 className="mb-2 text-[12px] font-medium text-ink">{title}</h3><div className="overflow-x-auto"><table className="w-full text-[12px]"><thead><tr className="text-left text-ink-3">{head.map((h, i) => <th key={h} className={`pb-1 pr-3 align-bottom font-normal last:pr-0 ${i ? "text-right" : ""}`}>{h}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i} className={r.on ? "font-medium text-ink" : "text-ink-2"}>{r.cells.map((c, j) => <td key={j} className={`border-t border-rule py-1.5 pr-3 last:pr-0 ${j ? "num text-right" : ""}`}>{c}</td>)}</tr>)}</tbody></table></div>{note && <figcaption className="mt-2 text-[11.5px] leading-[1.45] text-ink-3">{note}</figcaption>}</figure>;
}
export const Key = ({ items }: { items: Array<[swatch: ReactNode, label: string]> }) => <ul className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-ink-2">{items.map(([s, l]) => <li key={l} className="flex items-center gap-1.5"><svg width={16} height={10}>{s}</svg>{l}</li>)}</ul>;
