import { Group } from "three";
import type { Control, Ctx, Facts, StackView } from "../types";
import { chip } from "../scenes/chip";
import { buildDie, type Bus } from "../scenes/die";
import { busy, plan, powers, SIDES, type Kind, type Plan, type Side } from "../scenes/floorplan";

const N = (v: number, d = 0) => v.toLocaleString("en-US", { maximumFractionDigits: d }), KINDS: Kind[] = ["int8", "bf16", "vpu", "local", "sram", "ctrl"];

function bus(ctx: Ctx, p: Plan): (Bus & { cut: number; sides: number; clock: number }) | null {
  const c = chip(ctx), d = ctx.data?.bus, bw = ctx.run?.boundaries.find((b) => b.name === "logic_controller_to_bank")?.bandwidth_bytes_per_s; if (!c.hz || !bw || !d) return null;
  const clock = c.hz * Number(ctx.get("floorplan.bus_clock_ratio", 1)), said = Number(ctx.get<unknown>("floorplan.controller_length_mm", NaN) as number);
  return { wires: Math.round((bw * 8) / clock), pitchMm: d.pitch_um / 1000, lengthMm: Number.isFinite(said) ? said : p.side / 2, layer: d.layer, cut: p.side * p.ctrlSides.length, sides: p.ctrlSides.length, clock };
}
function density(ctx: Ctx, p: Plan): Record<Kind, number> {
  const w = powers(ctx, ctx.all.heat?.hbm_standby_w ?? 0), b = p.blocks, over = w.rest / b.die, d = (x: number, a: number) => (a ? 1000 * (x / a + over) : 0), m = d(w.mxu, b.mxu);
  return { int8: m, bf16: m, vpu: d(w.vpu, b.vpu), local: d(w.local, b.local), sram: d(w.sram, b.sram), ctrl: d(w.ctrl, b.ctrl) };
}
function setup(ctx: Ctx) { const p = plan(ctx); return p && { p, bus: bus(ctx, p), power: density(ctx, p), busy: busy(ctx) }; }

/** Banks on the die, from the peak rate. The engine keeps this number when the array count changes. */
const vectorBanks = (ctx: Ctx, d: any) => { const hz = chip(ctx).hz, peak = ctx.run?.compute.find((x) => x.unit === "vpu")?.peak_flops_per_s; return hz && peak ? Math.round(peak / hz / d.bank_flops) : 0; };
const sel = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });

export const view: StackView = {
  id: "die", order: 72, title: "Die floorplan", about: "The logic die from above. Block areas are the engine's; where each block sits is ours.", chip: true,
  options: { colour: "block", bus: false, page: "chip" },
  build: (ctx, o) => {
    const s = setup(ctx); if (!s) return waiting();
    const { p } = s, c = chip(ctx), d = ctx.data, sides = ctx.run!.geometry.dies.find((x) => x.role === "logic")!.sides, values = o.colour === "power" ? s.power : s.busy, a = p.blocks, area: Record<Kind, number> = { int8: a.mxu * a.int8Share, bf16: a.mxu * (1 - a.int8Share), vpu: a.vpu, local: a.local, sram: a.sram, ctrl: a.ctrl }, link = ctx.run!.geometry.links.hbm_rdl?.gbps_per_mm as number | undefined, cap = ctx.run!.levels.reduce((t, l) => t + (l.name === "local" || l.name === "sram" ? l.capacity_bytes ?? 0 : 0), 0);
    const stacks = SIDES.flatMap((side: Side) => { const list = (sides[side] ?? []).filter((x): x is [number, number] => Array.isArray(x)); return list.map((outline, i) => ({ side, outline, at: (i - (list.length - 1) / 2) * Math.max(p.side / Math.max(list.length, 2), outline[0] + 0.2) })); });
    const facts = Object.fromEntries(KINDS.map((k) => [k, [["Area", `${N(area[k], 1)} mm²`], ["Share of the die", `${N((100 * area[k]) / a.die, 1)}%`], ["Power density", `${N(s.power[k], 0)} mW/mm²`], ["Busy", `${N(100 * s.busy[k], 0)}% of the step`]]])) as Record<Kind, Array<[string, string]>>;
    return buildDie(p, s.bus, { colour: o.colour, bus: o.bus, values, max: o.colour === "busy" ? 1 : Math.max(...KINDS.map((k) => s.power[k])), arrayRows: c.shape[0], arrayCols: c.shape[1], banks: Math.max(1, Math.round(vectorBanks(ctx, d) / c.count)), sfuShare: ctx.get<string>("compute.special_units.sfu", "") === "measured" ? d.sfu_mm2 / d.bank_mm2 : 0, macros: cap / d.macro_bytes, stacks, phyMm: link ? d.hbm_gbps / link : 0, facts });
  },
  controls: (ctx, o, set) => [
    sel("Details", [["chip", "This die"], ["art", "State of the art"]], o.page, (page) => set({ page })),
    sel("Process", [["nangate45", "45 nm"], [7, "7 nm, predictive"], [5, "5 nm, scaling rules"], [3, "3 nm, scaling rules"]], ctx.get<string | number>("process.node", "nangate45"), (v) => ctx.edit([["process.node", v === "nangate45" ? v : Number(v)]])),
    sel("Matrix arrays", [2, 4, 6, 8].map((n) => [n, String(n)]), chip(ctx).count, (n) => ctx.edit([["compute.arrays.count", Number(n)]])),
    sel("Vector banks", [1, 2, 4, 8].map((n) => [n, `${8 * n} in all`]), ctx.get("compute.vector.banks_per_array", 1), (n) => ctx.edit([["compute.vector.banks_per_array", Number(n)]])),
    sel("HBM stacks", [1, 2, 3, 4].map((n) => [n, String(n)]), ctx.get("memory.hbm.stacks", 2), (n) => ctx.edit([["memory.hbm.stacks", Number(n)]])),
    sel("Bus clock", [[1, "Same as the arrays"], [2, "Twice the arrays"]], ctx.get("floorplan.bus_clock_ratio", 1), (n) => ctx.edit([["floorplan.bus_clock_ratio", Number(n)]])),
  ],
  tools: (_, o, set) => [sel("Colour by", [["block", "Block"], ["power", "Power density"], ["busy", "Time busy"]], o.colour, (colour) => set({ colour })), { type: "check", label: "Bus wires", value: o.bus, set: (b) => set({ bus: b }) }],
  facts: (ctx, o) => {
    const s = setup(ctx); if (!s) return { notes: ["Block areas come from the first run, which takes about 15 seconds."] };
    const { p } = s, a = p.blocks, b = s.bus, d = ctx.data, f: Facts = {}, w = powers(ctx, ctx.all.heat?.hbm_standby_w ?? 0), link = ctx.run!.geometry.links.hbm_rdl?.gbps_per_mm as number | undefined, phy = link ? d.hbm_gbps / link : 0, logic = ctx.run!.geometry.dies.find((x) => x.role === "logic")!, stacks = SIDES.reduce((n, k) => n + (logic.sides[k] ?? []).filter(Array.isArray).length, 0), node = ctx.get<string | number>("process.node", "nangate45"), old = node !== "nangate45", W = b ? b.wires * b.pitchMm : 0, mib = ctx.run!.levels.reduce((t, l) => t + (l.name === "local" || l.name === "sram" ? l.capacity_bytes ?? 0 : 0), 0) / 2 ** 20;
    f.bars = { unit: "mm²", parts: [["Matrix arrays", a.mxu], ["Vector units", a.vpu], ["Local SRAM", a.local], ["Shared SRAM", a.sram], ["HBM controllers and bus", Math.max(0, a.used - a.mxu - a.vpu - a.local - a.sram)], ["Not used", Math.max(0, a.die - a.used)]] };
    f.rows = [["Die", `${N(a.die)} mm²`], ["Side", `${p.side.toFixed(2)} mm`], ["Used", `${N(a.used)} mm² (${N((100 * a.used) / a.die)}%)`], ["Vector banks", `${vectorBanks(ctx, d)}`], ["Power of the die", `${N(w.mxu + w.vpu + w.local + w.sram + w.ctrl + w.rest, 1)} W`],
      ...(stacks && phy ? [["Edge, one HBM stack", `${phy.toFixed(2)} mm`], ["Edge used", `${(stacks * phy).toFixed(0)} of ${(4 * p.side * d.edge_usable).toFixed(0)} mm`], ["Stacks that fit, 14.2 mm each", String(4 * Math.floor(p.side / 14.2))]] as Array<[string, string]> : []),
      ...(b ? [["Bus wires", N(b.wires)], ["Bus clock", `${N(b.clock / 1e6)} MHz`], ["Wires side by side", `${W.toFixed(1)} mm`], ["Room at the controllers", `${b.cut.toFixed(1)} mm`], ["Wire length charged", `${b.lengthMm.toFixed(2)} mm`]] as Array<[string, string]> : [])];
    if (o.page === "art") return { rows: [["This die, arrays", `${N((100 * a.mxu) / a.die)}%`], ["This die, SRAM", `${N((100 * (a.local + a.sram)) / a.die)}%`], ["This die, SRAM size", `${N(mib)} MiB`], ["This die, size", `${N(a.die)} mm²`], ...d.published.flatMap((x: any) => x.rows)], notes: ["The published dies are 28 nm to 4 nm parts, and they also hold chip-to-chip links, which this one-chip design has not. Their power includes memory; ours on the other page is the die alone.", "Arrays take more than half of this die because a 45 nm bf16 cell is large, and SRAM is an open-source compiler's macro, less dense than a foundry's."], sources: d.published.map((x: any) => `${x.part}: ${x.source}`) };
    if (b && W > b.cut * d.bus.share) f.warning = `The bus is too wide here. ${N(b.wires)} wires at ${(b.pitchMm * 1000).toFixed(1)} µm need ${W.toFixed(1)} mm, and the die has ${b.cut.toFixed(1)} mm along the side${b.sides > 1 ? "s" : ""} with controllers, half of it for this bus. The engine checks total wire area, not this width.${old ? " It also keeps the 45 nm wire pitch and die when the process shrinks." : ""}`;
    f.equations = ["wires = 8 × bandwidth / bus clock", `edge = 2,048 × 8 Gb/s / ${link ? N(link) : "–"} Gb/s per mm`, "room = side × sides with controllers"];
    f.notes = [...(o.colour === "power" ? [`Blue is 0 and red is ${N(Math.max(...KINDS.map((k) => s.power[k])))} mW/mm². Clocks are on their own blocks. Leakage is spread evenly over the die, and int8 and bf16 arrays share one figure.`] : o.colour === "busy" ? ["Blue is never busy and red is always busy. Matrix and vector units: operations over peak. SRAM and bus: bytes over bandwidth."] : []),
      "Squares in the SRAM are 4 KB macros, and squares in the arrays are the 8 × 8 blocks we routed. The dark strip in each vector bank is its special-function unit, at true area.", ...(old ? ["The die outline at 7, 5 and 3 nm is the base design's smaller die, not one sized to these blocks."] : [])];
    f.sources = ["Areas, powers and bandwidths: this run", "Pitch and share of the layer: vlsr/presets/fabric/routes.yaml, vlsr/fabric_routes.py", "Special-function unit: vlsr/chipspec/data/sfu.json, routed", "Usable edge, 70%: vlsr/presets/fabric/catalog.yaml"];
    return f;
  },
};

function waiting() { return { group: new Group(), labels: [], view: { target: [0, 0, 0] as [number, number, number], dist: 60, az: 0, el: 74, span: 28 } }; }
