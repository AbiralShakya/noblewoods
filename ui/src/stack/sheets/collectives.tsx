import type { ReactElement } from "react";
import { type Coll, type Schedule, type Topo, busiest, coords, dimsOf, index, shape, wraps } from "../scenes/schedule";

const TOPO: Record<Topo, string> = { switch: "Switch", full: "Every pair linked", ring: "Ring", mesh2d: "2D mesh", torus2d: "2D torus", torus3d: "3D torus" };
const bytes = (v: number) => { const u = ["B", "KiB", "MiB", "GiB"]; let i = 0; while (v >= 1024 && i < 3) { v /= 1024; i++; } return `${v >= 100 || Number.isInteger(v) ? v.toFixed(0) : v.toPrecision(2)} ${u[i]}`; };
const secs = (s: number) => (s >= 1e-3 ? `${(s * 1e3).toPrecision(3)} ms` : s >= 1e-6 ? `${(s * 1e6).toPrecision(3)} µs` : `${(s * 1e9).toPrecision(3)} ns`);

/** Bytes each directed link carries over the whole exchange. A switch's links are "chip to switch" and back. */
function loads(q: Schedule, S: number) {
  const l = new Map<string, number>(), add = (a: number, b: number, x: number) => l.set(`${a},${b}`, (l.get(`${a},${b}`) ?? 0) + x);
  for (const st of q.steps) for (const m of st.moves) { const x = ((m.half ? 0.5 : 1) * S) / q.n; if (q.topo === "switch" && m.s < q.n && m.d < q.n) { add(m.s, q.n, x); add(q.n, m.d, x); } else add(m.s, m.d, x); }
  return l;
}

export interface Row { t: Topo; name: string; links: number; far: number; latency: number; bytes: number }
/** Same chips, same bandwidth out of each chip, wired five ways. Closed forms: ring, mesh and torus as vlsr/backends/astrasim.py; a switch is two hops and a full port. */
export function compare(n: number, coll: Coll, S: number, port: number, hop: number, textbook: (t: Topo, d: number[], B: number) => { latency: number; bytes: number }): Row[] {
  return (["switch", "ring", "mesh2d", "torus2d", "torus3d"] as Topo[]).flatMap((t): Row[] => {
    const d = dimsOf(t, n); if (!d) return []; const sh = shape(t, n, d);
    if (t === "switch") {
      const row = (name: string, hops: number, b: number): Row => ({ t, name, links: 1, far: 2, latency: hops * hop, bytes: b / port }), part = ((n - 1) / n) * S, lg = Math.ceil(Math.log2(n));
      if (coll === "all_reduce") return [row("Switch, chips add in a tree", 4 * lg, 2 * part), row("Switch that adds", 4, S)];
      return [row("Switch", 2, coll === "broadcast" ? S : part)];
    }
    const x = textbook(t, d, port / sh.links); return [{ t, name: `${TOPO[t]}${d.length > 1 ? `, ${d.join(" × ")}` : ", both ways round"}`, links: sh.links, far: sh.hops, ...x }];
  });
}

function Wiring({ q, S }: { q: Schedule; S: number }) {
  const { n, topo, dims } = q, W = 300, H = 268, load = loads(q, S), most = Math.max(...load.values(), 1), P: Array<[number, number]> = [];
  if (topo === "mesh2d" || topo === "torus2d") for (let i = 0; i < n; i++) { const [a, b] = coords(i, dims), g = Math.min(230 / Math.max(1, dims[1] - 1), 190 / Math.max(1, dims[0] - 1), 56); P.push([W / 2 + (b - (dims[1] - 1) / 2) * g, 128 + (a - (dims[0] - 1) / 2) * g]); }
  else if (topo === "torus3d") for (let i = 0; i < n; i++) { const [a, b, c] = coords(i, dims), g = Math.min(28, 86 / dims[2]), cx = a % 2 ? 222 : 78, rows = Math.ceil(dims[0] / 2), cy = rows > 1 ? (a < 2 ? 70 : 186) : 128; P.push([cx + (c - (dims[2] - 1) / 2) * g, cy + (b - (dims[1] - 1) / 2) * g]); }
  else if (topo === "switch") for (let i = 0; i < n; i++) { const cols = Math.min(n, 16), r = Math.floor(i / cols), k = Math.min(cols, n - r * cols); P.push([W / 2 + ((i % cols) - (k - 1) / 2) * Math.min(34, 270 / cols), 150 + r * 24]); }
  else for (let i = 0; i < n; i++) { const a = (2 * Math.PI * i) / n - Math.PI / 2; P.push([W / 2 + 104 * Math.cos(a), 128 + 104 * Math.sin(a)]); }
  const hub: [number, number] = [W / 2, 48], at = (i: number) => (i === n ? hub : P[i]), size = n <= 8 ? 24 : n <= 16 ? 18 : n <= 32 ? 13 : 10, seen = new Set<string>(), lines: ReactElement[] = [];
  const shade = (x: number) => `color-mix(in srgb, var(--s2) ${Math.round((100 * x) / most)}%, var(--rule-strong))`;
  const pairs: Array<[number, number, boolean]> = topo === "switch" ? P.map((_, i) => [i, n, false]) : topo === "full" ? P.flatMap((_, i) => P.slice(i + 1).map((__, j) => [i, i + 1 + j, false] as [number, number, boolean])) : P.flatMap((_, i) => dims.flatMap((k, a) => { const c = coords(i, dims), up = c[a] + 1 < k; if ((!up && !wraps(topo)) || k < 2) return []; const e = [...c]; e[a] = (c[a] + 1) % k; return [[i, index(e, dims), !up && topo !== "ring" && k > 2] as [number, number, boolean]]; }));
  for (const [i, j, bend] of pairs) { const key = [Math.min(i, j), Math.max(i, j)].join(); if (seen.has(key)) continue; seen.add(key); const x = Math.max(load.get(`${i},${j}`) ?? 0, load.get(`${j},${i}`) ?? 0), [a, b] = [at(i), at(j)], w = topo === "full" ? 0.6 + (1.4 * x) / most : 1 + (3 * x) / most;
    const stub = topo === "torus3d" && coords(i, dims)[0] !== coords(j, dims)[0]; if (stub) continue; const dx = b[0] - a[0], dy = b[1] - a[1], r = Math.hypot(dx, dy) || 1, k = bend ? 0.2 : 0;
    lines.push(<path key={key} d={bend ? `M${a[0]} ${a[1]}Q${(a[0] + b[0]) / 2 - (dy / r) * r * k} ${(a[1] + b[1]) / 2 + (dx / r) * r * k} ${b[0]} ${b[1]}` : `M${a[0]} ${a[1]}L${b[0]} ${b[1]}`} fill="none" stroke={shade(x)} strokeWidth={w} />); }
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={`${n} chips wired as ${TOPO[topo]}`}>
      {lines}{topo === "switch" && <g><rect x={hub[0] - 62} y={hub[1] - 15} width={124} height={30} rx={3} fill="var(--bg)" stroke="var(--ink-2)" /><text x={hub[0]} y={hub[1] + 4} textAnchor="middle" fontSize={11} fill="var(--ink)">Switches</text></g>}
      {topo === "torus3d" && Array.from({ length: dims[0] }, (_, a) => { const rows = Math.ceil(dims[0] / 2); return a < 4 ? <text key={a} x={a % 2 ? 222 : 78} y={(rows > 1 ? (a < 2 ? 70 : 186) : 128) + (dims[1] * Math.min(28, 86 / dims[2])) / 2 + 12} textAnchor="middle" fontSize={10} fill="var(--ink-3)">layer {a}</text> : null; })}
      {P.map(([x, y], i) => <g key={i}><rect x={x - size / 2} y={y - size / 2} width={size} height={size} rx={2} fill="var(--bg)" stroke="var(--ink-2)" />{n <= 16 && <text x={x} y={y + 3.5} textAnchor="middle" fontSize={10} fill="var(--ink-2)">{i}</text>}</g>)}
      <text x={W / 2} y={H - 4} textAnchor="middle" fontSize={11} fill="var(--ink-3)">{`Darkest link: ${bytes(most)} each way`}{topo === "torus3d" ? ". Links between layers not drawn" : ""}</text>
    </svg>
  );
}

function SpaceTime({ q, hop, wire, follow }: { q: Schedule; hop: number; wire: number; follow: number }) {
  const { n } = q, W = 720, x0 = 54, H0 = Math.max(150, Math.min(290, n * 20)), rh = H0 / n, cost = q.steps.map((s) => hop + (busiest(q, s) / n) * wire), all = cost.reduce((a, b) => a + b, 0), sc = (W - x0 - 8) / all, a2a = q.coll === "all_to_all", out: ReactElement[] = []; let t = 0;
  const top = 18, few = q.steps.length <= 40, path: Array<[number, number]> = [];
  q.steps.forEach((st, k) => {
    const x = x0 + t * sc, w = cost[k] * sc, lat = Math.min(w, hop * sc), add = st.part === "reduce", hue = a2a || !add ? "var(--s1)" : "var(--s2)", by = new Map<number, typeof st.moves>();
    for (const m of st.moves) by.set(m.s, [...(by.get(m.s) ?? []), m]);
    for (const [s, ms] of by) { if (s >= n) continue; const hot = ms.some((m) => (a2a ? Math.floor(m.b / n) : m.b) === follow), y = top + s * rh; out.push(<rect key={`${k}-${s}`} x={x + 0.5} y={y + 1} width={Math.max(0.6, lat - 1)} height={rh - 2} fill={hue} opacity={hot ? 0.32 : 0.12} />, <rect key={`${k}-${s}b`} x={x + lat} y={y + 1} width={Math.max(0.6, w - lat - 0.5)} height={rh - 2} fill={hue} opacity={hot ? 1 : 0.35} />);
      if (few && rh > 14 && w > 20 && !a2a) out.push(<text key={`${k}-${s}t`} x={x + w / 2} y={y + rh / 2 + 3.5} textAnchor="middle" fontSize={10} fill="var(--ink)">{ms.length > 2 ? (w > 52 ? `${ms.length} blocks` : ms.length) : ms.map((m) => m.b).join(", ")}</text>); }
    if (!a2a) { const m = st.moves.find((v) => v.b === follow && v.s < n && v.half !== 2); if (m) path.push([x + w * 0.02, top + (m.s + 0.5) * rh], [x + w * 0.98, top + ((m.d < n ? m.d : m.s) + 0.5) * rh]); }
    t += cost[k];
  });
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <svg viewBox={`0 0 ${W} ${H0 + 58}`} className="block w-full" role="img" aria-label="What every chip sends, against time">
      {ticks.map((f) => <g key={f}><path d={`M${x0 + f * (W - x0 - 8)} ${top}V${top + H0 + 4}`} stroke="var(--rule)" /><text x={x0 + f * (W - x0 - 8)} y={top + H0 + 18} textAnchor={f === 1 ? "end" : "middle"} fontSize={11} fill="var(--ink-3)">{f ? secs(f * all) : "0"}</text></g>)}
      {out}{path.length > 2 && n <= 16 && q.algo !== "tree" && <polyline points={path.map((p) => p.join()).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeDasharray="4 3" />}
      {Array.from({ length: n }, (_, i) => (n <= 16 || i % 8 === 0 ? <text key={i} x={x0 - 8} y={top + (i + 0.5) * rh + 3.5} textAnchor="end" fontSize={11} fill="var(--ink-2)">{n <= 16 ? `chip ${i}` : i}</text> : null))}
      <g transform={`translate(${x0} ${top + H0 + 34})`} fontSize={11} fill="var(--ink-2)">{(a2a ? [["var(--s1)", 0.6, "bytes on the link"], ["var(--s1)", 0.14, "waiting for the step to start"]] : [["var(--s2)", 0.75, "sending, to be added"], ["var(--s1)", 0.75, "sending finished sums"], ["var(--ink-3)", 0.2, "waiting for the step to start"]]).map(([c, o, l], i) => <g key={i} transform={`translate(${i * 200} 0)`}><rect width={12} height={10} y={-9} fill={c as string} opacity={o as number} /><text x={18}>{l as string}</text></g>)}</g>
    </svg>
  );
}

export interface SheetProps { q: Schedule; S: number; hop: number; wire: number; rows: Row[]; follow: number }
/** Chips and collectives as an architect draws them: the wiring with its loads, the exchange against time, and the same exchange on other wirings. */
export function CollectiveSheet({ q, S, hop, wire, rows, follow }: SheetProps) {
  const cost = q.steps.map((s) => hop + (busiest(q, s) / q.n) * wire), all = cost.reduce((a, b) => a + b, 0), wait = (hop * q.steps.length) / all, best = Math.min(...rows.map((r) => r.latency + r.bytes));
  const say = wait > 0.8 ? `${Math.round(100 * wait)}% of this time is waiting for one step after another. Faster links would hardly help. Fewer steps would.` : wait < 0.2 ? `${Math.round(100 * (1 - wait))}% of this time is bytes on the links. Fewer steps would hardly help. More bandwidth would.` : `Waiting for steps takes ${Math.round(100 * wait)}% of this time and moving bytes takes the rest, so both matter.`;
  const card = "rounded-[6px] border border-rule bg-bg p-3";
  return (
    <div className="flex flex-col gap-3 p-3">
      <p className="text-[14px] font-medium text-ink">{say}</p>
      <div className="grid grid-cols-[minmax(0,0.62fr)_minmax(0,1.6fr)] gap-3 @max-[640px]:grid-cols-1">
        <figure className={card}><h3 className="mb-1 text-[12px] font-medium text-ink">Wiring, and the bytes on each link</h3><Wiring q={q} S={S} /></figure>
        <figure className={card}><h3 className="mb-1 text-[12px] font-medium text-ink">What each chip sends, against time</h3><SpaceTime q={q} hop={hop} wire={wire} follow={follow} /><figcaption className="mt-1 text-[11px] text-ink-3">{q.coll === "all_to_all" ? "One row per chip. Darker bars carry chip 0's data." : `One row per chip. The array is cut into ${q.n} blocks, and the numbers say which block is sent. Darker bars${q.n <= 16 && q.algo !== "tree" ? " and the dashed line" : ""} follow block ${follow} from chip to chip.`}</figcaption></figure>
      </div>
      <figure className={card}><h3 className="mb-2 text-[12px] font-medium text-ink">The same exchange, the same bandwidth out of each chip, wired differently</h3>
        <table className="w-full text-[12px]"><thead><tr className="text-left text-ink-3"><th className="pb-1 font-normal">Wiring</th><th className="pb-1 text-right font-normal">Links per chip</th><th className="pb-1 text-right font-normal">Farthest chip</th><th className="pb-1 text-right font-normal">Waiting</th><th className="pb-1 text-right font-normal">Moving bytes</th><th className="pb-1 text-right font-normal">Total</th><th className="w-[28%] pb-1 pl-4 font-normal">Against the fastest</th></tr></thead>
          <tbody>{rows.map((r) => { const T = r.latency + r.bytes, worst = Math.max(...rows.map((x) => x.latency + x.bytes)); return <tr key={r.name} className={r.t === q.topo ? "font-medium text-ink" : "text-ink-2"}><td className="border-t border-rule py-1.5">{r.name}</td><td className="num border-t border-rule text-right">{r.links}</td><td className="num border-t border-rule text-right">{r.far} {r.far === 1 ? "link" : "links"}</td><td className="num border-t border-rule text-right">{secs(r.latency)}</td><td className="num border-t border-rule text-right">{secs(r.bytes)}</td><td className="num border-t border-rule text-right">{secs(T)}</td><td className="border-t border-rule pl-4"><span className="flex items-center gap-2"><i className="flex h-2.5 overflow-hidden rounded-[2px]" style={{ width: `${(76 * T) / worst}%` }}><i style={{ width: `${(100 * r.latency) / T}%`, background: "var(--ink-3)", opacity: 0.45 }} /><i className="flex-1" style={{ background: "var(--s1)" }} /></i><span className="num text-ink-3">{(T / best).toFixed(1)}×</span></span></td></tr>; })}</tbody></table>
        <figcaption className="mt-2 text-[11px] text-ink-3">{`Grey is waiting, blue is moving bytes. Textbook times with no software delay, so real systems are slower.${q.coll === "all_to_all" || q.coll === "broadcast" ? "" : " A torus is charged one axis at a time. Splitting the array over all of its axes divides the blue part by their number."}`}</figcaption></figure>
    </div>
  );
}
