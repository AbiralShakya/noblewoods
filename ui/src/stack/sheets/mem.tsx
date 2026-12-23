import type { ReactElement, ReactNode } from "react";

/** Drawing parts shared by the memory and package sheets: figures with a caption, dimension lines, axes, hatching. */
export const card = "rounded-[6px] border border-rule bg-bg p-3";
export function Fig({ title, caption, children, right }: { title: string; caption: string; children: ReactNode; right?: ReactNode }) {
  return <figure className={`${card} min-w-0`}><div className="mb-1 flex flex-wrap items-baseline justify-between gap-2"><h3 className="text-[12.5px] font-medium text-ink">{title}</h3>{right}</div>{children}<figcaption className="mt-2 text-[11.5px] leading-[1.45] text-ink-2">{caption}</figcaption></figure>;
}
export const Sheet = ({ lead, children }: { lead: string; children: ReactNode }) => <div className="flex flex-col gap-3 p-3"><p className="text-[13.5px] leading-[1.45] font-medium text-ink">{lead}</p>{children}</div>;

type TP = { x: number; y: number; children: ReactNode; size?: number; fill?: string; at?: "start" | "middle" | "end"; bold?: boolean; turn?: boolean; halo?: boolean; mono?: boolean };
/** Text in a drawing. `halo` keeps it readable across lines. */
export const T = ({ x, y, children, size = 11, fill = "var(--ink-2)", at = "start", bold, turn, halo, mono }: TP) => <text x={x} y={y} fontSize={size} fill={fill} textAnchor={at} fontWeight={bold ? 600 : 400} fontFamily={mono ? "var(--font-mono, monospace)" : undefined} transform={turn ? `rotate(-90 ${x} ${y})` : undefined} {...(halo ? { stroke: "var(--bg)", strokeWidth: 3.5, paintOrder: "stroke", strokeLinejoin: "round" as const } : {})}>{children}</text>;

/** A dimension line with arrow heads between two points on one axis. Short ones carry their arrows outside. */
export function Dim({ x1, x2, y1, y2, label, side = 0, off = 5, fill = "var(--ink)", at = "middle" }: { x1: number; x2: number; y1: number; y2: number; label: string; side?: number; off?: number; fill?: string; at?: "start" | "middle" | "end" }) {
  const flat = Math.abs(y1 - y2) < 0.01, len = Math.hypot(x2 - x1, y2 - y1), tight = len < 16, ux = (x2 - x1) / (len || 1), uy = (y2 - y1) / (len || 1), head = (x: number, y: number, s: number) => <path d={`M${x} ${y}L${x - s * ux * 5 - uy * 2.4} ${y - s * uy * 5 + ux * 2.4}L${x - s * ux * 5 + uy * 2.4} ${y - s * uy * 5 - ux * 2.4}Z`} fill={fill} />, e = tight ? 9 : 0;
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  return <g><path d={tight ? `M${x1 - ux * e} ${y1 - uy * e}L${x1} ${y1}M${x2} ${y2}L${x2 + ux * e} ${y2 + uy * e}` : `M${x1} ${y1}L${x2} ${y2}`} stroke={fill} strokeWidth={0.9} fill="none" />{tight ? <>{head(x1, y1, 1)}{head(x2, y2, -1)}</> : <>{head(x1, y1, -1)}{head(x2, y2, 1)}</>}
    {flat ? <T x={at === "start" ? x2 + e + 4 : at === "end" ? x1 - e - 4 : mx} y={at === "middle" ? y1 - off : y1 + 3.8} at={at} fill={fill} size={10.5} halo>{label}</T> : <T x={mx + (side < 0 ? -off : off)} y={my + 3.8} at={side < 0 ? "end" : "start"} fill={fill} size={10.5} halo>{label}</T>}</g>;
}
/** Extension line from an edge to a dimension. */
export const Ext = ({ d }: { d: string }) => <path d={d} stroke="var(--ink-3)" strokeWidth={0.7} strokeDasharray="2.5 2.5" fill="none" />;
export const Hatch = ({ id, color, gap = 5 }: { id: string; color: string; gap?: number }) => <pattern id={id} width={gap} height={gap} patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d={`M0 0V${gap}`} stroke={color} strokeWidth={1.1} /></pattern>;

export interface Axis { a: number; b: number; ticks: Array<[number, string]>; title: string; log?: boolean }
/** Axes of a plot in the box, returning the two scales. */
export function scales(b: { x: number; y: number; w: number; h: number }, X: Axis, Y: Axis) { const f = (v: number, q: Axis) => (q.log ? Math.log(v / q.a) / Math.log(q.b / q.a) : (v - q.a) / (q.b - q.a)); return { px: (v: number) => b.x + f(v, X) * b.w, py: (v: number) => b.y + b.h - f(v, Y) * b.h }; }
export function Axes({ b, X, Y }: { b: { x: number; y: number; w: number; h: number }; X: Axis; Y: Axis }): ReactElement {
  const { px, py } = scales(b, X, Y);
  return <g>{Y.ticks.map(([v, l]) => <g key={`y${v}`}><path d={`M${b.x} ${py(v)}H${b.x + b.w}`} stroke="var(--rule)" /><T x={b.x - 6} y={py(v) + 3.8} at="end" fill="var(--ink-3)" size={10.5}>{l}</T></g>)}
    {X.ticks.map(([v, l]) => <g key={`x${v}`}><path d={`M${px(v)} ${b.y + b.h}v4`} stroke="var(--ink-3)" /><T x={px(v)} y={b.y + b.h + 16} at="middle" fill="var(--ink-3)" size={10.5}>{l}</T></g>)}
    <path d={`M${b.x} ${b.y}V${b.y + b.h}H${b.x + b.w}`} stroke="var(--ink-3)" fill="none" /><T x={b.x + b.w / 2} y={b.y + b.h + 32} at="middle" size={11}>{X.title}</T><T x={b.x - 38} y={b.y + b.h / 2} at="middle" size={11} turn>{Y.title}</T></g>;
}
export const line = (p: Array<[number, number]>) => p.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join("");

/** A plain table: first column text, the others numbers. */
export function Table({ head, rows, own }: { head: string[]; rows: string[][]; own?: number[] }) {
  return <div className="overflow-x-auto"><table className="w-full text-[12px]"><thead><tr className="text-ink-3">{head.map((h, i) => <th key={h} className={`pb-1 align-bottom font-normal ${i ? "pl-3 text-right" : "text-left"}`}>{h}</th>)}</tr></thead><tbody>{rows.map((r, j) => <tr key={j} className={own?.includes(j) ? "font-medium text-ink" : "text-ink-2"}>{r.map((c, i) => <td key={i} className={`border-t border-rule py-1.5 ${i ? "num pl-3 text-right" : ""}`}>{c}</td>)}</tr>)}</tbody></table></div>;
}
export const bw = (ctx: { run: { boundaries: Array<{ name: string; bandwidth_bytes_per_s: number | null }> } | null }, n: string) => ctx.run?.boundaries.find((b) => b.name === n)?.bandwidth_bytes_per_s ?? null;
export const tb = (v: number, d = 2) => `${(v / 1e12).toFixed(d)} TB/s`;
