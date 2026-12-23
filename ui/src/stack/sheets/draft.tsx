import type { ReactElement, ReactNode } from "react";
import { useElementSize } from "../../util";

/** Drafting parts shared by the link, rack and token sheets: figures laid out in real pixels, so text keeps its size at any width. */
export type Box = { x: number; y: number; w: number; h: number };
export type Tick = [at: number, label: string];
export const CARD = "min-w-0 rounded-[6px] border border-rule bg-bg p-3";

export function Fig({ title, caption, right, children }: { title: string; caption?: ReactNode; right?: ReactNode; children: ReactNode }) {
  return <figure className={CARD}><div className="mb-1 flex flex-wrap items-baseline gap-x-3"><h3 className="flex-1 text-[12px] font-medium text-ink">{title}</h3>{right && <span className="num text-[11px] text-ink-3">{right}</span>}</div>{children}{caption && <figcaption className="mt-1.5 text-[11px] leading-[1.45] text-ink-3">{caption}</figcaption>}</figure>;
}
/** An SVG whose units are pixels of the page. `draw` gets the width there is. */
export function Sized({ label, height, draw }: { label: string; height: number | ((w: number) => number); draw: (w: number, h: number) => ReactNode }) {
  const [ref, size] = useElementSize<HTMLDivElement>({ width: 620, height: 0 }), w = Math.max(240, size.width), h = typeof height === "number" ? height : height(w);
  return <div ref={ref} className="w-full overflow-hidden"><svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="block" role="img" aria-label={label} fontSize={11} fill="var(--ink-2)">{draw(w, h)}</svg></div>;
}
export const lin = (a: number, b: number, p: number, q: number) => (v: number) => p + ((v - a) / (b - a)) * (q - p);
export const log = (a: number, b: number, p: number, q: number) => { const f = lin(Math.log10(a), Math.log10(b), p, q); return (v: number) => f(Math.log10(Math.max(v, 1e-30))); };
export const path = (pts: Array<readonly [number, number]>) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
/** 1, 2 or 5 times a power of ten, giving about `n` steps from 0 to max. */
export const step = (max: number, n = 4) => { const r = max / n, p = 10 ** Math.floor(Math.log10(r)), m = r / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; };
export const ticks = (max: number, n = 4, f: (v: number) => string = (v) => String(Number(v.toPrecision(3)))): Tick[] => { const s = step(max, n); return Array.from({ length: Math.floor(max / s + 1e-9) + 1 }, (_, i) => [i * s, f(i * s)]); };

/** A plot frame: grid, tick labels, axis names. */
export function Axes({ b, X, Y, xt, yt, xl, yl, grid = true }: { b: Box; X: (v: number) => number; Y: (v: number) => number; xt: Tick[]; yt: Tick[]; xl?: string; yl?: string; grid?: boolean }): ReactElement {
  return <g>
    {grid && yt.map(([v]) => <path key={v} d={`M${b.x} ${Y(v)}H${b.x + b.w}`} stroke="var(--rule)" />)}
    <path d={`M${b.x} ${b.y}V${b.y + b.h}H${b.x + b.w}`} fill="none" stroke="var(--ink-3)" />
    {yt.map(([v, t]) => <g key={v}><path d={`M${b.x} ${Y(v)}h-4`} stroke="var(--ink-3)" /><text x={b.x - 7} y={Y(v) + 3.5} textAnchor="end" fill="var(--ink-3)">{t}</text></g>)}
    {xt.map(([v, t]) => <g key={v}><path d={`M${X(v)} ${b.y + b.h}v4`} stroke="var(--ink-3)" /><text x={X(v)} y={b.y + b.h + 16} textAnchor="middle" fill="var(--ink-3)">{t}</text></g>)}
    {xl && <text x={b.x + b.w} y={b.y + b.h + 30} textAnchor="end" fill="var(--ink-2)">{xl}</text>}
    {yl && <text x={b.x - 34} y={b.y - 8} fill="var(--ink-2)">{yl}</text>}
  </g>;
}
export function Key({ x, y, items, gap = 16 }: { x: number; y: number; items: Array<[color: string, text: string, kind?: "line" | "dash" | "box" | "dot"]>; gap?: number }): ReactElement {
  let at = x; return <g>{items.map(([c, t, k = "line"]) => { const p = at; at += 18 + t.length * 5.8 + gap; return <g key={t}>{k === "box" ? <rect x={p} y={y - 8} width={12} height={9} fill={c} /> : k === "dot" ? <circle cx={p + 6} cy={y - 4} r={3.4} fill={c} /> : <path d={`M${p} ${y - 4}h14`} stroke={c} strokeWidth={1.8} strokeDasharray={k === "dash" ? "4 3" : undefined} />}<text x={p + 18} y={y}>{t}</text></g>; })}</g>;
}
/** A dimension line between two points on a row or a column, with its measure. */
export function Dim({ x1, y1, x2, y2, text, side = 1, color = "var(--ink-2)" }: { x1: number; y1: number; x2: number; y2: number; text: string; side?: 1 | -1; color?: string }): ReactElement {
  const flat = Math.abs(y1 - y2) < 0.5, t = 3.5;
  return <g stroke={color} fill="none"><path d={flat ? `M${x1} ${y1}H${x2}M${x1} ${y1 - t}v${2 * t}M${x2} ${y1 - t}v${2 * t}` : `M${x1} ${y1}V${y2}M${x1 - t} ${y1}h${2 * t}M${x1 - t} ${y2}h${2 * t}`} /><text stroke="var(--bg)" strokeWidth={3} paintOrder="stroke" fill={color} x={flat ? (x1 + x2) / 2 : x1 + 6 * side} y={flat ? y1 - 5 * side + (side < 0 ? 8 : 0) : (y1 + y2) / 2 + 4} textAnchor={flat ? "middle" : side > 0 ? "start" : "end"}>{text}</text></g>;
}

// ---- schematic symbols. Every one starts at (x, y) and ends at the returned length to the right, or down to ground.
const INK = "var(--ink)";
export const Wire = ({ d, dash, color = INK }: { d: string; dash?: string; color?: string }) => <path d={d} fill="none" stroke={color} strokeWidth={1.2} strokeDasharray={dash} />;
export const Node = ({ x, y }: { x: number; y: number }) => <circle cx={x} cy={y} r={2.2} fill={INK} />;
export const Gnd = ({ x, y }: { x: number; y: number }) => <path d={`M${x - 6} ${y}h12M${x - 4} ${y + 3}h8M${x - 1.5} ${y + 6}h3`} stroke={INK} fill="none" />;
/** A capacitor from the wire at (x, y) down to ground. */
export const Shunt = ({ x, y, name, value, drop = 44 }: { x: number; y: number; name: string; value: string; drop?: number }) => { const m = y + drop / 2 - 2; return <g><Node x={x} y={y} /><path d={`M${x} ${y}V${m - 2.5}M${x - 7} ${m - 2.5}h14M${x - 7} ${m + 2.5}h14M${x} ${m + 2.5}V${y + drop}`} stroke={INK} strokeWidth={1.2} fill="none" /><Gnd x={x} y={y + drop} /><text x={x + 10} y={m - 1}>{name}</text><text x={x + 10} y={m + 11} fill="var(--ink-3)">{value}</text></g>; };
export const Coil = ({ x, y, w, name, value }: { x: number; y: number; w: number; name: string; value: string }) => { const r = 4.5, s = x + (w - 6 * r) / 2; return <g><path d={`M${x} ${y}H${s}${`a${r} ${r} 0 0 1 ${2 * r} 0`.repeat(3)}H${x + w}`} stroke={INK} strokeWidth={1.2} fill="none" /><text x={x + w / 2} y={y - 20} textAnchor="middle">{name}</text><text x={x + w / 2} y={y - 9} textAnchor="middle" fill="var(--ink-3)">{value}</text></g>; };
export const Res = ({ x, y, w, name, value }: { x: number; y: number; w: number; name: string; value: string }) => { const s = x + (w - 24) / 2; return <g><path d={`M${x} ${y}H${s}l2 -5l4 10l4 -10l4 10l4 -10l4 10l2 -5H${x + w}`} stroke={INK} strokeWidth={1.2} fill="none" /><text x={x + w / 2} y={y - 20} textAnchor="middle">{name}</text><text x={x + w / 2} y={y - 9} textAnchor="middle" fill="var(--ink-3)">{value}</text></g>; };
/** A transmission line as a coaxial section. */
export const Line = ({ x, y, w, name, value }: { x: number; y: number; w: number; name: string; value: string }) => <g><path d={`M${x} ${y}h5M${x + w - 5} ${y}h5`} stroke={INK} strokeWidth={1.2} /><path d={`M${x + 8} ${y - 6}H${x + w - 8}a3 6 0 0 1 0 12H${x + 8}a3 6 0 0 1 0 -12a3 6 0 0 1 0 12`} fill="var(--shell)" stroke={INK} strokeWidth={1.2} /><text x={x + w / 2} y={y - 21} textAnchor="middle">{name}</text><text x={x + w / 2} y={y - 10} textAnchor="middle" fill="var(--ink-3)">{value}</text></g>;
export const Block = ({ x, y, w, h = 34, name, value, on = true }: { x: number; y: number; w: number; h?: number; name: string; value?: string; on?: boolean }) => <g opacity={on ? 1 : 0.38}><rect x={x} y={y - h / 2} width={w} height={h} fill="var(--bg)" stroke={INK} strokeWidth={1.2} strokeDasharray={on ? undefined : "3 3"} /><text x={x + w / 2} y={value ? y - 2 : y + 4} textAnchor="middle" fill={INK}>{name}</text>{value && <text x={x + w / 2} y={y + 11} textAnchor="middle" fill="var(--ink-3)">{value}</text>}</g>;
export const Amp = ({ x, y, w = 30, name, value, on = true }: { x: number; y: number; w?: number; name?: string; value?: string; on?: boolean }) => <g opacity={on ? 1 : 0.38}><path d={`M${x} ${y - 15}V${y + 15}L${x + w} ${y}Z`} fill="var(--bg)" stroke={INK} strokeWidth={1.2} />{name && <text x={x + w / 2} y={y - 21} textAnchor="middle">{name}</text>}{value && <text x={x + w / 2} y={y + 28} textAnchor="middle" fill="var(--ink-3)">{value}</text>}</g>;
export const Sum = ({ x, y }: { x: number; y: number }) => <g stroke={INK} fill="none" strokeWidth={1.2}><circle cx={x} cy={y} r={8} fill="var(--bg)" /><path d={`M${x - 4} ${y}h8M${x} ${y - 4}v8`} /></g>;
export const Arrow = ({ x, y, to, down = false, color = INK }: { x: number; y: number; to: number; down?: boolean; color?: string }) => <g stroke={color} fill={color}><path d={down ? `M${x} ${y}V${to}` : `M${x} ${y}H${to}`} strokeWidth={1.2} /><path d={down ? `M${x - 3} ${to - 6 * Math.sign(to - y)}L${x} ${to}L${x + 3} ${to - 6 * Math.sign(to - y)}Z` : `M${to - 6 * Math.sign(to - x)} ${y - 3}L${to} ${y}L${to - 6 * Math.sign(to - x)} ${y + 3}Z`} stroke="none" /></g>;
/** The boundary of a die, package or board. */
export const Zone = ({ b, name }: { b: Box; name: string }) => <g><rect x={b.x} y={b.y} width={b.w} height={b.h} fill="none" stroke="var(--ink-3)" strokeDasharray="6 4" /><text x={b.x + 6} y={b.y + 13} fill="var(--ink-3)">{name}</text></g>;
/** A probe on a node, with what the signal is there. */
export const Probe = ({ x, y, text, up = 26, end }: { x: number; y: number; text: string; up?: number; end?: boolean }) => <g><path d={`M${x} ${y}v${up}`} stroke="var(--s1)" strokeDasharray="2 2" /><circle cx={x} cy={y} r={3} fill="var(--bg)" stroke="var(--s1)" strokeWidth={1.6} /><text x={end ? x - 5 : x + 5} y={y + up + 2} textAnchor={end ? "end" : "start"} fill="var(--s1)">{text}</text></g>;

export const Table = ({ head, rows, on }: { head: string[]; rows: Array<Array<ReactNode>>; on?: number }) => <div className="overflow-x-auto"><table className="w-full text-[12px]"><thead><tr className="text-ink-3">{head.map((h, i) => <th key={i} className={`pb-1 align-bottom font-normal ${i ? "pl-3 text-right" : "text-left"}`}>{h}</th>)}</tr></thead><tbody>{rows.map((r, i) => <tr key={i} className={i === on ? "font-medium text-ink" : "text-ink-2"}>{r.map((c, j) => <td key={j} className={`border-t border-rule py-1.5 ${j ? "num pl-3 text-right" : ""}`}>{c}</td>)}</tr>)}</tbody></table></div>;
