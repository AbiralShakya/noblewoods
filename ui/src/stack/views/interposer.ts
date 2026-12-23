import type { Ctx, Opt, Scene, StackView } from "../types";
import { buildInterposer, patterns, voltage } from "../scenes/interposer";
import { axes, clipTo, key, line } from "../scenes/links";
import { WIRING } from "./package";

const techOf = (ctx: Ctx): string => { const t = ctx.get<string>("package.technology", "derived"); return ctx.data.lanes[t] ? t : "derived"; };
function pick(ctx: Ctx, o: Opt) {
  const tech = techOf(ctx), row = ctx.data.lanes[tech], keys = Object.keys(row.lengths), mm = keys.includes(String(o.mm)) ? String(o.mm) : "4";
  return { tech, edge: row.edge, lengths: keys, mm: Number(mm), lane: row.lengths[mm], hbm: row.lengths["4"], organic: tech === "organic_c4", oxide: !["organic_c4", "rdl_interposer"].includes(tech) };
}
const flat = (ctx: Ctx) => ["interposer_25d", "interposer_4chip"].includes(ctx.get("package.kind", "interposer_25d"));
const NEAR: Array<[string, string]> = [["random", "Own random data"], ["quiet", "Held still (shielded)"], ["opposite", "Always opposite"], ["same", "Always the same"]];

export const view: StackView = {
  id: "interposer", order: 65, title: "Wires in the package", about: "The wires that carry data from one die to the next, cut open at the receiving die. Thickness, width and pitch are to scale.",
  options: { mm: 4, rate: 8, near: "random", zoom: "all" },
  build: (ctx, o) => buildInterposer(pick(ctx, o), o) as unknown as Scene,
  controls: (ctx, o, set) => {
    const p = pick(ctx, o);
    return [
      { type: "select", label: "Wiring", options: WIRING, value: p.tech, set: (k) => ctx.edit([["package.technology", k === "derived" ? undefined : k]]) },
      { type: "select", label: "Length", options: p.lengths.map((k) => [k, `${k} mm${k === "4" ? ", the HBM route" : ""}`]), value: String(p.mm), set: (v) => set({ mm: Number(v) }) },
      { type: "select", label: "Data rate", options: [4, 8, 12, 16, 32].map((r) => [r, `${r} Gb/s${r === 8 ? ", HBM4" : ""}`]), value: o.rate, set: (v) => set({ rate: Number(v) }) },
      { type: "select", label: "Neighbours", options: NEAR, value: o.near, set: (near) => set({ near }) },
    ];
  },
  tools: (_, o, set, look, scene) => [{ type: "select", label: "Zoom to", options: [["all", "Bumps"], ["wires", "Wires"]], value: o.zoom, set: (zoom) => { set({ zoom }); if (scene) look(scene.views[zoom]); } }],
  facts: (ctx, o) => {
    const p = pick(ctx, o), { lane, edge, hbm } = p, d = ctx.data, eye = lane.eyes[o.rate], die = ctx.run?.geometry.dies.find((x) => x.role === "logic" || x.name === "logic") ?? ctx.run?.geometry.dies[0], side = die ? d.edge_share * Math.sqrt(die.area_mm2) : null;
    const phys = d.phys.filter((x: any) => x.compare === p.tech), shown = phys.length ? phys : d.phys.slice(0, 1), slow = hbm.rate_gbps < 7.999, wide = side !== null && edge.hbm_edge_mm > side, us = hbm.energy_pj;
    const late = lane.delays_ps.quiet, warning = !flat(ctx) ? "This chip stacks its dies, so these wires are not in it. Choose a 2.5D package to use them." : slow ? `The engine refuses this wiring for HBM4: over 4 mm its lane closes at ${hbm.rate_gbps.toFixed(2)} Gb/s, and HBM4 needs 8.` : wide ? `The engine refuses this wiring for HBM4: one stack needs ${edge.hbm_edge_mm.toFixed(1)} mm of die edge, and a side has ${side!.toFixed(1)} mm to give.` : undefined;
    return {
      warning,
      rows: [
        ["Resistance", `${lane.r_ohm_per_mm.toPrecision(3)} Ω/mm`], ["Capacitance", `${lane.c_ff_per_mm.toFixed(0)} fF/mm`], ["Share to the two neighbours", `${(100 * lane.coupling).toFixed(0)}%`],
        ["Signals per mm of die edge", `${edge.wires_per_mm.toFixed(0)}, set by the ${edge.binding === "bump field" ? "bumps" : "wires"}`], ["Edge for one HBM4 stack", `${edge.hbm_edge_mm.toFixed(1)} mm`], ...(side ? [[`Usable on one side, ${(100 * d.edge_share).toFixed(0)}%`, `${side.toFixed(1)} mm`] as [string, string]] : []),
        ["Worst eye, neighbours random", eye.height > 0 ? `${(100 * eye.height).toFixed(0)}% high, ${(100 * eye.width_ui).toFixed(0)}% wide` : "closed"], ["Worst eye, neighbours still", eye.height_quiet > 0 ? `${(100 * eye.height_quiet).toFixed(0)}% high` : "closed"],
        ["Bare lane energy, 45 nm, 4 mm", `${us.toFixed(2)} pJ/bit`], ["Published links, with their PHY", ""],
        ...shown.map((x: any) => [`${x.maker}, ${x.part}, ${x.year}`, `${x.pj_per_bit} pJ/bit at ${x.gbps} Gb/s`] as [string, string]), ...shown.map((x: any) => [`${x.maker} ${x.year}, per mm of edge`, `${x.tbps_per_mm} Tb/s`] as [string, string]),
      ],
      bars: { unit: "ps", parts: [["Flip-flops at each end", hbm.flop_ps], ["Driver, wire and receiver", hbm.delay_ps], ["Guard band, 20%", hbm.guard_ps]] },
      equations: [`bit time allowed = ${(hbm.flop_ps + hbm.delay_ps + hbm.guard_ps).toFixed(1)} ps → ${(1000 / (hbm.flop_ps + hbm.delay_ps + hbm.guard_ps)).toFixed(2)} Gb/s`, "R = ρ / (w t)     L C = ε / c²", "C_seen = C_ground + m C_neighbours", "m = 0 same, 1 still, 2 opposite"],
      notes: [
        "The bars are the engine's timing for the 4 mm HBM route. It allows one bit on the wire at a time, so their sum must fit in one bit. A source-synchronous link such as HBM or UCIe does not have that limit; its limit is the eye.",
        `The curves are ours: three coupled lines with resistance, inductance and skin effect, driven by the engine's own driver. The wave takes ${late.solved.toFixed(0)} ps to cross with the neighbours still; the engine's formula gives ${late.elmore.toFixed(0)} ps${late.solved > 1.3 * late.elmore ? ", because it leaves out the time light needs to cover the length" : ""}.`,
        `Weights in INT8 move neighbours together often enough to give an average m of ${d.miller.delay.miller_delay_mean.toFixed(2)}, but some transfers do put a wire at m = 2, so timing must allow for it.`,
        "The worst eye takes the worst value of every earlier bit and every neighbour bit at once. It has no noise or jitter. The driver is the one the engine sized for 8 Gb/s. Length, rate and neighbours change only this page.",
        "A PHY adds clocks, serialisers, receivers that find the eye, spare lanes and training. The published links are at 3 nm and lower voltage (AIB is older), so the gap to our bare 45 nm lane is not only the PHY.",
        "Every wire here is a signal, as in the engine. The two published HBM routes in the sources put ground wires between signals, which is close to the case with still neighbours.",
        `Check: our 2 µm RDL line loses ${d.channels.ours_cowos_r_db_per_mm.toFixed(2)} dB/mm at 4.6 GHz; TSMC's CoWoS-R line is reported at ${d.channels.cowos_r.db_per_mm} dB/mm. Its exact size is not given.`,
      ],
      sources: ["Dimensions and their status, published or assumed: data/packaging/technologies.json", "Capacitance: FasterCap field solutions, data/fastercap", "Driver, timing and energy: silicon/links.py", "Real-data m: data/derivations/link_coupling.json", ...shown.map((x: any) => `${x.authors} ${x.title}. ${x.venue}. ${x.url}. "${x.sentence}"`), d.channels.cowos_r.source, d.channels.hbm_edge.source],
    };
  },
  plot: {
    height: 300, title: (_, o) => `Voltage at the receiver: one step, then random data at ${o.rate} Gb/s`,
    draw(c, w, _h, ctx, o, _s, css) {
      const { lane } = pick(ctx, o), a = { x: 34, y: 22, w: w - 42, h: 88 }, b = { x: 34, y: 158, w: w - 42, h: 122 }, end = Math.min(2000, Math.max(300, Math.ceil((lane.delays_ps.opposite.solved * 3) / 100) * 100));
      const cols = [["--s1", -1, "opposite"], ["--ink-2", 0, "still"], ["--s2", 1, "same"]] as const;
      const [X, Y] = axes(c, css, a, { min: 0, max: end, ticks: [0, .25, .5, .75, 1].map((f) => [f * end, `${Math.round(f * end)}${f === 1 ? " ps" : ""}`]) }, { min: -.05, max: 1.45, ticks: [[0, "0"], [.5, "½"], [1, "1"]] }) as any;
      key(c, css, a.x, 8, cols.map(([k, , t]) => [css(k), `neighbours ${t}`]));
      clipTo(c, a, () => cols.forEach(([k, m]) => line(c, css(k), lane.own.slice(0, end / 5 + 1).map((v: number, i: number) => [X(i * 5), Y(v + m * lane.both[i])]))));
      const ui = 1000 / o.rate, p = patterns(o.near, 420, 5), e = lane.eyes[o.rate], [U, V] = axes(c, css, b, { min: 0, max: 2, ticks: [[0, "0"], [1, "1 bit"], [2, "2 bits"]] }, { min: -.45, max: 1.45, ticks: [[0, "0"], [.5, "½"], [1, "1"]] }) as any, off = e.phase_ui - .5;
      c.fillStyle = css("--ink-2"); c.fillText("Eye", b.x, b.y - 8);
      clipTo(c, b, () => { c.globalAlpha = .2; for (let n = 30; n < 410; n += 2) line(c, css("--s1"), Array.from({ length: 33 }, (_, i) => [U(i / 16), V(voltage(lane, p, ui, n + off + i / 16))]), 1); c.globalAlpha = 1; });
    },
    note: (_, o) => (o.near === "random" ? "380 random bits. The worst case in the table is rarer than what is drawn." : `Neighbours: ${NEAR.find(([k]) => k === o.near)![1].toLowerCase()}. In volts per volt of supply.`),
  },
};
