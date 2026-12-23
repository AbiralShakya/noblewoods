import type { ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { type RackAnswer, type Shape, type Strategy, WIDTH, bytesText, chipOf, levels, pct, rackStep, refusal, si } from "../scenes/scale";
import { Arrow, Axes, Block, CARD, Dim, Fig, Key, Node, Sized, Table, Wire, lin, step, ticks } from "./draft";

export const SIZES = [8, 16, 32, 64, 72, 144, 288, 576], SHELF_KW = 33, BUS_V = 50, BUS_A = 1400;
export const shapeOf = (ctx: Ctx): Shape | undefined => ctx.all.parallel?.models?.[ctx.workload.model]?.shape;
/** The chip count chosen, or before a choice the most in one rack that this split allows. */
export const count = (ctx: Ctx, o: Opt): number => { const shape = shapeOf(ctx); return Number(o.n) || (shape && [...SIZES].reverse().find((n) => n <= 72 && !refusal(shape, o.strategy, n))) || 8; };
export function priced(ctx: Ctx, o: Opt, change: Opt = {}): { r: RackAnswer | null; refused: string | null; shape: Shape | null } {
  const q = { ...o, ...change }, shape = shapeOf(ctx) ?? null, one = chipOf(ctx, shapeOf(ctx)), K = ctx.all.collectives, n = count(ctx, q); if (!shape || !K?.terms) return { r: null, refused: null, shape };
  const refused = refusal(shape, q.strategy as Strategy, n); if (refused || !one) return { r: null, refused, shape };
  try { return { r: rackStep(K, shape, one, n, q.strategy, q.algo, { topology: "nvl72", port: Number(q.port), latency: q.latency, switchFactor: Number(q.sw) }, WIDTH), refused: null, shape }; } catch (e) { return { r: null, refused: (e as Error).message, shape }; }
}
const kw = (w: number) => (w >= 1000 ? `${Number((w / 1000).toPrecision(3))} kW` : `${Number(w.toPrecision(3))} W`), amps = (w: number) => `${Number((w / BUS_V).toPrecision(3)).toLocaleString("en-US")} A`, s3 = (x: number) => si(x, "s");
/** Leaf and spine switches between racks stand outside the switch trays. */
const fabric = (r: RackAnswer) => (r.levels[1] ? r.levels[1].switches * r.levels[1].switchW : 0);
/** Watts of each kind of load, averaged over the step. */
export const loads = (r: RackAnswer) => ({ chips: (r.energy["Chips, working"] + r.energy["Chips, waiting"]) / r.step, links: (r.energy["Links, moving bits"] + r.energy["Links, idle"]) / r.step, switches: r.energy.Switches / r.step - fabric(r), fabric: fabric(r), cards: r.energy["Network cards"] / r.step });

/** The rack from the front, at one scale. The unused units' places are not published and are split top and bottom. */
function Elevation({ d, n, r, h }: { d: any; n: number; r: RackAnswer | null; h: number }): ReactElement {
  const H = d.outline_mm.height, W = d.outline_mm.width, U = d.unit_mm, k = (h - 64) / H, x = 32, y = 26, tw = d.tray_mm.width * k, th = d.tray_mm.height * k, units = d.order.reduce((s: number, q: any) => s + q[1], 0), spare = Math.floor(H / U) - units, racks = Math.max(1, Math.ceil(n / 72)), used = Math.ceil(Math.min(n, 72) / d.chips_per_tray), L = r ? loads(r) : null, tx = x + (W * k - tw) / 2;
  const names: Record<string, string> = { management: "management", power: "power shelves", compute: "compute trays", switch: "switch trays" }, fill: Record<string, string> = { management: "var(--ink-3)", power: "var(--s4)", compute: "var(--s1)", switch: "var(--s7)" }; let at = y + (Math.floor(spare / 2) * U + (H - Math.floor(H / U) * U) / 2) * k, seen = 0; const out: ReactElement[] = [];
  d.order.forEach(([kind, c]: [string, number], g: number) => {
    const top = at, first = seen; for (let i = 0; i < c; i++) { const lit = kind !== "compute" || seen < used; if (kind === "compute") seen++; out.push(<g key={`${g}-${i}`}><rect x={tx} y={at + 0.6} width={tw} height={th - 1.2} fill={lit ? fill[kind] : "var(--bg)"} opacity={lit ? 0.75 : 1} stroke={lit ? "none" : "var(--ink-3)"} strokeWidth={0.7} />{kind === "compute" && [0, 1, 2, 3].map((q) => <rect key={q} x={tx + tw * (0.12 + q * 0.2)} y={at + th * 0.28} width={tw * 0.13} height={th * 0.44} fill="var(--bg)" opacity={0.85} />)}</g>); at += U * k; }
    const lx = x + W * k + 10, mid = (top + at) / 2, each = kind === "compute" && L ? (first < used ? `${kw(L.chips / racks / used)} a tray` : "empty") : kind === "switch" && L ? `${kw(L.switches / racks / 9)} each` : kind === "power" ? `${SHELF_KW} kW each` : "";
    out.push(<g key={`l${g}`}><path d={`M${lx} ${top + 1}h5V${at - 1}h-5`} stroke="var(--ink-3)" fill="none" /><text x={lx + 11} y={each ? mid - 2 : mid} fill="var(--ink)">{`${c} ${names[kind]}`}</text><text x={lx + 11} y={mid + 11} fill="var(--ink-3)">{each}</text></g>);
  });
  return <g><rect x={x} y={y} width={W * k} height={H * k} fill="var(--shell)" stroke="var(--ink)" strokeWidth={1.2} />{out}
    <Dim x1={x} y1={y - 8} x2={x + W * k} y2={y - 8} text={`${W} mm`} /><g transform={`translate(${x - 14} ${y + (H * k) / 2}) rotate(-90)`}><path d={`M${(-H * k) / 2} 0H${(H * k) / 2}M${(-H * k) / 2} -4v8M${(H * k) / 2} -4v8`} stroke="var(--ink-2)" /><text y={-6} textAnchor="middle">{`${H.toLocaleString("en-US")} mm`}</text></g>
    <path d={`M${x} ${y + H * k + 16}h${500 * k}m0 -4v8m${-500 * k} 0v-8`} stroke="var(--ink)" fill="none" /><text x={x + 500 * k + 8} y={y + H * k + 20}>500 mm</text></g>;
}

/** Power as a one-line diagram: shelves, the 50 V bus bar, and each load with its current. */
function OneLine({ r, racks, w, h }: { r: RackAnswer | null; racks: number; w: number; h: number }): ReactElement {
  const L = r ? loads(r) : { chips: 0, links: 0, switches: 0, fabric: 0, cards: 0 }, all = (L.chips + L.links + L.switches + L.fabric + L.cards) / racks, bx = 92, top = 74, rows: Array<[string, number]> = [["Chips and their HBM", L.chips / racks], ["Copper lanes", L.links / racks], ["Switch chips", L.switches / racks], ...(L.cards ? [["Leaf, spine: share", L.fabric / racks], ["Network cards", L.cards / racks]] as Array<[string, number]> : [])], gap = (h - top - 96) / rows.length, big = Math.max(...rows.map((q) => q[1]), 1), room = w - bx - 34;
  return <g><text x={0} y={14} fill="var(--ink-3)">AC feed</text><Arrow x={52} y={10} to={bx - 28} /><Block x={bx - 28} y={14} w={56} h={26} name="shelves" /><text x={bx + 36} y={11}>{`6 × ${SHELF_KW} kW`}</text><text x={bx + 36} y={24} fill="var(--ink-3)">{r ? `${pct(all / (6 * SHELF_KW * 1000))} loaded` : ""}</text>
    <path d={`M${bx} 27V${h - 60}`} stroke="var(--ink)" strokeWidth={4} /><text x={bx - 10} y={48} textAnchor="end">bus bar</text><text x={bx - 10} y={61} textAnchor="end" fill="var(--ink-3)">{`${BUS_V} V`}</text><text x={bx - 10} y={74} textAnchor="end" fill="var(--ink-3)">{`${BUS_A.toLocaleString("en-US")} A`}</text>
    {rows.map(([name, v], i) => { const y = top + 14 + i * gap; return <g key={name}><Node x={bx} y={y} /><Wire d={`M${bx} ${y}H${bx + 22}`} /><path d={`M${bx + 22} ${y - 5}h10v10h-10z`} stroke="var(--ink)" fill="none" /><text x={bx + 40} y={y - 4} fill="var(--ink)">{name}</text><text x={bx + 40} y={y + 10}>{r ? `${kw(v)}, ${amps(v)}` : "no run yet"}</text><rect x={bx + 40} y={y + 16} width={Math.max(1, (room * v) / big)} height={8} fill={i === 0 ? "var(--s1)" : i === 1 ? "var(--s2)" : i === 2 ? "var(--s7)" : "var(--s5)"} opacity={0.8} /></g>; })}
    <path d={`M0 ${h - 46}H${w}`} stroke="var(--rule-strong)" /><text y={h - 28} fill="var(--ink)" fontWeight={600}>{r ? `${kw(all)}${racks > 1 ? " in each rack" : ""}, ${amps(all)}` : "Waiting for a run"}</text><text y={h - 13} fill="var(--ink-3)">Hosts, pumps, conversion not counted</text></g>;
}

/** One chip's ports, its share of the cable cartridge, and the switch chips, with the load on each. */
function Wiring({ r, K, w, n }: { r: RackAnswer | null; K: any; w: number; n: number }): ReactElement {
  const up = (r?.levels ?? levels(K, "nvl72", n))[0], out = (r?.levels ?? [])[1], ports = Math.round(up.ports / (up.gpus * (out ? out.gpus : 1))), lanes = (ports * K.nvswitch.lanes) / K.nvswitch.radix, domains = out ? out.gpus : 1, sw = up.switches / domains, y = 62, bw = 118, x2 = w * 0.5 - 62, x3 = w - bw - 4, busy = r ? r.busy[0] : 0;
  const pipe = (x: number, to: number, text: string, sub: string) => <g><path d={`M${x} ${y - 7}H${to}M${x} ${y + 7}H${to}`} stroke="var(--ink)" strokeWidth={1.2} /><path d={`M${to - 6} ${y - 10}l6 3l-6 3M${x + 6} ${y + 4}l-6 3l6 3`} stroke="var(--ink)" fill="none" /><text x={(x + to) / 2} y={y - 14} textAnchor="middle">{text}</text><text x={(x + to) / 2} y={y + 23} textAnchor="middle" fill="var(--ink-3)">{sub}</text></g>;
  return <g><Block x={2} y={y} w={bw} h={52} name={`Chip, 1 of ${up.gpus}`} value={`${ports} ports × 25 GB/s`} />{pipe(2 + bw, x2, `${lanes} pairs`, "each way")}
    <g><rect x={x2} y={y - 26} width={124} height={52} fill="var(--shell)" stroke="var(--ink)" strokeWidth={1.2} /><text x={x2 + 62} y={y - 2} textAnchor="middle" fill="var(--ink)">Cable cartridges</text><text x={x2 + 62} y={y + 11} textAnchor="middle" fill="var(--ink-3)">{`${(2 * lanes * up.gpus).toLocaleString("en-US")} pairs`}</text></g>
    {pipe(x2 + 124, x3, `${K.copper_pj.toFixed(2)} pJ/bit`, "0.8 m or less")}<Block x={x3} y={y} w={bw} h={52} name={`${sw} switch chips`} value={`${K.nvswitch.radix} ports each`} />
    <text x={2} y={y + 46}>{`${si(up.rate, "B/s")} each way`}</text><text x={x3 + bw} y={y + 46} textAnchor="end">{`${((100 * up.ports) / domains / (sw * K.nvswitch.radix)).toFixed(0)}% of switch ports wired`}</text><text x={w / 2} y={y + 46} textAnchor="middle" fill="var(--ink)">{r ? `ports busy ${pct(busy)} of the step` : ""}</text></g>;
}

/** What one chip's port carries through one half layer (work, then its exchange), to scale. */
function PortTime({ r, runs, w, h }: { r: RackAnswer; runs: number; w: number; h: number }): ReactElement {
  const p = r.parts[0], per = r.ops[0]?.[2] ?? 2 * runs, C = (r.compute + r.bubble) / per, lat = p.latency / per, byt = p.bandwidth / per, T = C + lat + byt, full = r.levels[0].rate / 1e9, high = p.bandwidth ? p.bytes / p.bandwidth / 1e9 : 0, b = { x: 44, y: 28, w: w - 56, h: h - 66 }, X = lin(0, T, b.x, b.x + b.w), Y = lin(0, full * 1.08, b.y + b.h, b.y), st = step(T * 1e6, 5), wide = X(T) - X(C + lat);
  return <g><Key x={b.x + 28} y={13} gap={10} items={[["var(--s1)", "chip working", "box"], ["var(--ink-3)", "waiting on latency", "box"], ["var(--s2)", "bytes on the port", "box"]]} />
    <Axes b={b} X={X} Y={Y} xt={Array.from({ length: Math.floor((T * 1e6) / st) + 1 }, (_, i) => [i * st * 1e-6, String(Number((i * st).toPrecision(4)))])} yt={ticks(full, 3)} xl="µs, one exchange and the work before it" yl="GB/s" />
    <rect x={X(0)} y={b.y + b.h - 9} width={X(C) - X(0)} height={9} fill="var(--s1)" opacity={0.8} /><rect x={X(C)} y={b.y + b.h - 9} width={X(C + lat) - X(C)} height={9} fill="var(--ink-3)" opacity={0.5} /><rect x={X(C + lat)} y={Y(high)} width={Math.max(1.2, wide)} height={b.y + b.h - Y(high)} fill="var(--s2)" />
    <path d={`M${b.x} ${Y(full)}H${b.x + b.w}`} stroke="var(--ink-3)" strokeDasharray="4 3" /><text x={b.x + 6} y={Y(full) + 14}>{`port, ${si(full * 1e9, "B/s")}`}</text><text x={X(C + lat) - 7} y={Y(high) + 12} textAnchor="end" fill="var(--ink)">{`${bytesText(p.bytes / per)} in ${s3(byt)}`}</text><text x={X(C / 2)} y={b.y + b.h - 15} textAnchor="middle" fill="var(--ink)">{s3(C)}</text>{X(C + lat) - X(C) > 46 && <text x={X(C + lat / 2)} y={b.y + b.h - 15} textAnchor="middle" fill="var(--ink)">{s3(lat)}</text>}</g>;
}

const PORT = [1, 0.5, 0.25, 0.125, 0.0625];
export function RackSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const { r, refused, shape } = priced(ctx, o), d = ctx.data, K = ctx.all.collectives, n = count(ctx, o), racks = Math.max(1, Math.ceil(n / 72)); if (!K?.terms) return <p className="p-3 text-[12px] text-ink-3">The network data could not be read.</p>;
  const L = r && loads(r), all = L ? L.chips + L.links + L.switches + L.fabric + L.cards : 0, net = L ? all - L.chips : 0, alone = ctx.run ? 1000 * ctx.run.summary.j_per_token : 0;
  return <div className="flex flex-col gap-3 p-3">
    <p className="text-[14px] font-medium text-ink">{r ? `${n} chips draw ${kw(L!.chips)}. The network between them draws ${kw(net)}, ${pct(net / all)} of the total, and its ports are busy ${pct(r.busy[0])} of the step.` : refused ? `This split is refused. ${refused}` : "Waiting for this chip's own run."}</p>
    <div className="grid grid-cols-2 gap-3 @max-[600px]:grid-cols-1">
      <Fig title="Rack, front elevation to scale" caption={`Outline, tray sizes and counts are published for GB200 NVL72. Outlined trays are empty.${racks > 1 ? ` One of ${racks} racks.` : ""}`}><Sized label="Front elevation of the rack" height={520} draw={(_, h) => <Elevation d={d} n={n} r={r} h={h} />} /></Fig>
      <Fig title="Power, one-line diagram" caption={`Shelf rating, bus voltage and bus bar rating are published for this rack. Three shelves feed the bar from each end. Load currents are power divided by ${BUS_V} V.`}><Sized label="One-line diagram of the rack's power" height={504} draw={(w, h) => <OneLine r={r} racks={racks} w={w} h={h} />} /></Fig>
    </div>
    <Fig title="Wiring and port utilisation" right={r?.ops.length ? `${r.ops[0][2]} exchanges a step` : undefined} caption={r?.comm ? `The pulse at the right is the only time the port carries data. ${pct(r.parts[0].latency / Math.max(1e-30, r.comm))} of the exchange time is latency${o.latency === "a100" ? ", from terms fitted on A100 boards" : ", from times published for GB200"}${r.parts[0].latency > 0.8 * r.comm ? ", so a wider port would hardly shorten the step" : ""}.` : "This split sends nothing between chips while serving."}><Sized label="Wiring of one chip" height={116} draw={(w) => <Wiring r={r} K={K} w={w} n={n} />} />{r && r.comm > 0 && shape && <Sized label="Traffic of one port against time" height={196} draw={(w, h) => <PortTime r={r} runs={shape.runs} w={w} h={h} />} />}</Fig>
    <div className={CARD}><h3 className="mb-1 text-[12px] font-medium text-ink">What the port size costs each token</h3>
      <Table head={["Port, each way", "Switch chips", "Port busy", "Speed", "Network", "Energy per token"]} on={PORT.indexOf(Number(o.port))} rows={PORT.map((port) => { const q = priced(ctx, o, { port }).r; if (!q) return [`${900 * port} GB/s`, "", "", "", "", ""]; const l = loads(q); return [`${Number((900 * port).toPrecision(3))} GB/s`, String(q.levels[0].switches), pct(q.busy[0]), `${Math.round(q.tokens_per_s).toLocaleString("en-US")} tok/s`, kw(l.links + l.switches + l.fabric + l.cards), `${(1000 * q.j_per_token).toFixed(0)} mJ`]; })} />
      <p className="mt-1.5 text-[11px] leading-[1.45] text-ink-3">{`One chip alone takes ${alone ? `${alone.toFixed(0)} mJ per token` : "a run to know"}. Every installed lane and switch stays on for the whole step. Switch power is an assumption: ${Math.round(K.nvswitch_w * Number(o.sw))} W a chip, scaled by lanes from a published InfiniBand switch.`}</p></div>
    <Fig title="Published racks" caption="The published racks hold chips of about 1 kW on 4 nm class processes, so their power is not a target for this chip. The engine builds the network from 3.2 TB/s switch chips and 100 Gb/s pairs. The published rack uses 7.2 TB/s switch chips and 200 Gb/s pairs, so it needs half the pairs per chip. Ironwood also has 96 fibre links a rack.">
      <Table head={["Rack", "Chips", "Port, each way", "Switch chips", "Copper pairs", "Power"]} on={0} rows={[["This rack, modelled", String(Math.min(n, 72)), si(levels(K, "nvl72", Math.min(n, 72), Number(o.port))[0].rate, "B/s"), String(levels(K, "nvl72", Math.min(n, 72), Number(o.port))[0].switches), (() => { const u = levels(K, "nvl72", Math.min(n, 72), Number(o.port))[0]; return ((2 * u.ports * K.nvswitch.lanes) / K.nvswitch.radix).toLocaleString("en-US"); })(), r ? kw(all / racks) : "no run yet"], ["GB300 NVL72", "72", "900 GB/s", String(d.published_switch_chips), "5,184", `up to ${d.published_rack_kw} kW`], ["Ironwood torus", "64", "600 GB/s", "none", "80 cables", "not stated"]]} /></Fig>
  </div>;
}
