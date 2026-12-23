import type { Control, Ctx, Opt, Scene, StackView } from "../types";
import { buildRack } from "../scenes/rack";
import { type RackAnswer, type Shape, type Strategy, WIDTH, askRack, bytesText, chipOf, levels, pct, rackStep, refusal, si } from "../scenes/scale";

const SPLITS: Array<[Strategy, string]> = [["dp", "Data"], ["tp", "Tensor"], ["ep", "Expert"], ["pp", "Pipeline"]];
const PORTS: Array<[number, string]> = [[1, "900 GB/s"], [0.5, "450 GB/s"], [0.25, "225 GB/s"], [0.125, "113 GB/s"], [0.0625, "56 GB/s"]];
const shapeOf = (ctx: Ctx): Shape | undefined => ctx.all.parallel?.models?.[ctx.workload.model]?.shape;
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const s3 = (x: number) => si(x, "s"), whole = (x: number) => Math.round(x).toLocaleString("en-US"), three = (x: number) => Number(x.toPrecision(3)).toLocaleString("en-US", { maximumSignificantDigits: 3 });

const SIZES = [8, 16, 32, 64, 72, 144, 288, 576];
/** The chip count chosen, or before a choice the most in one rack that this split allows. */
const count = (ctx: Ctx, o: Opt): number => { const shape = shapeOf(ctx); return Number(o.n) || (shape && [...SIZES].reverse().find((n) => n <= 72 && !refusal(shape, o.strategy, n))) || 8; };

function priced(ctx: Ctx, o: Opt, change: Opt = {}): { r: RackAnswer | null; refused: string | null; shape: Shape | null } {
  const q = { ...o, ...change }, shape = shapeOf(ctx) ?? null, one = chipOf(ctx, shapeOf(ctx)), K = ctx.all.collectives, n = count(ctx, q); if (!shape || !K?.terms) return { r: null, refused: null, shape };
  const refused = refusal(shape, q.strategy, n); if (refused || !one) return { r: null, refused, shape };
  try { return { r: rackStep(K, shape, one, n, q.strategy, q.algo, { topology: "nvl72", port: Number(q.port), latency: q.latency, switchFactor: Number(q.sw) }, WIDTH), refused: null, shape }; } catch (e) { return { r: null, refused: (e as Error).message, shape }; }
}
/** The rack with nothing running on it, to draw before the first run or for a refused split. */
const idle = (ctx: Ctx, o: Opt) => ({ levels: levels(ctx.all.collectives, "nvl72", count(ctx, o), Number(o.port)), compute: 1, comm: 0, bubble: 0, busy: [0, 0] });

export const view: StackView = {
  id: "rack", order: 100, title: "Rack", about: "A 72-chip rack at its published outline, holding this chip. Tray counts are published. The empty units' places and the parts inside trays are ours.",
  options: { n: 0, strategy: "tp", algo: "switch", latency: "a100", port: 1, sw: 1, pull: 0, power: false, play: true },
  build: (ctx, o) => {
    const { r } = priced(ctx, o), d = ctx.data, K = ctx.all.collectives, a: any = r ?? idle(ctx, o), [up, out] = a.levels, n = count(ctx, o), racks = Math.ceil(n / 72), sw = up.switches * up.switchW * Number(o.sw), die = Number(ctx.run?.geometry.dies.find((x) => x.role === "logic")?.area_mm2 ?? 840), chipW = r ? (r.energy["Chips, working"] + r.energy["Chips, waiting"]) / r.step / n : 0, kw = (x: number) => (x >= 1000 ? `${three(x / 1000)} kW` : `${three(x)} W`);
    return buildRack(d, a, { n, back: o.side === "b", pull: Number(o.pull), power: o.power, play: o.play && !!r }, {
      computeTray: chipW * 4, switchTray: sw / racks / 9, die_mm: Math.sqrt(die), times: r ? [s3(r.compute + r.bubble), s3(r.comm)] : ["no run yet", ""],
      outline: [["Width", `${d.outline_mm.width} mm`], ["Height", `${d.outline_mm.height.toLocaleString("en-US")} mm`], ["Depth", `${d.outline_mm.depth.toLocaleString("en-US")} mm`]],
      trays: { management: { title: "Management switches", rows: [["Height", "1 unit"], ["Power", "not counted"]] }, power: { title: "Power shelf", rows: [["Rating", "33 kW"], ["Height", "1 unit"]] }, compute: { title: "Compute tray", rows: [["Chips", "4"], ["Our chips' power", r ? kw(chipW * 4) : "run to see"], ["Size", "438 × 43.6 × 766 mm"]], go: "package" }, switch: { title: "Switch tray", rows: [["Our switch chips", `${(up.switches / racks / 9).toFixed(1)} on average`], ["Published", "2, larger"], ["Power, assumed", kw(sw / racks / 9)], ["Links busy", pct(a.busy[0])]] } },
      spine: [["Longest run", "0.80 m, trays only"], ["Copper reaches", `${K.reach_m.toFixed(2)} m at 200 Gb/s`], ["Energy", `${K.copper_pj.toFixed(2)} pJ/bit a hop`]],
      chip: [["Logic die", `${die.toFixed(0)} mm²`], ["Power", r ? kw(chipW) : "run to see"]],
      fabric: out ? [["Leaf", String(out.leaves)], ["Spine", String(out.spines)], ["Each", "64 ports at 400 Gb/s, 747 W"], ["Network cards", `${out.nics}, 24.9 W each`], ["Links busy", pct(a.busy[1])]] : [],
    }) as unknown as Scene;
  },
  controls: (ctx, o, set) => [
    pick("Chips", SIZES.map((n) => [n, n > 72 ? `${n} (${n / 72} racks)` : String(n)]), count(ctx, o), (n) => set({ n: Number(n) })), pick("Split", SPLITS, o.strategy, (strategy) => set({ strategy })), pick("All-reduce", [["switch", "In the switch"], ["ring", "Ring"], ["tree", "Two trees"]], o.algo, (algo) => set({ algo })),
    pick("Latency", [["a100", "Fitted on A100s (engine)"], ["gb200", "Published for GB200"]], o.latency, (latency) => set({ latency })), pick("Port of each chip", PORTS, o.port, (port) => set({ port: Number(port) })), pick("Switch power", [[1, "374 W, assumed"], [0.5, "Half of that"], [1.5, "Half as much again"]], o.sw, (sw) => set({ sw: Number(sw) })),
    pick("Colour by", [["part", "Part"], ["power", "Power of the tray"]], o.power ? "power" : "part", (v) => set({ power: v === "power" })),
  ],
  tools: (_, o, set, look, scene) => [{ type: "slider", label: "Pull trays out", min: 0, max: 1, step: 0.05, value: Number(o.pull), set: (pull) => set({ pull }) }, pick("Side", [["f", "Front"], ["b", "Back"]], o.side ?? "f", (side) => { set({ side }); if (scene) look(side === "b" ? scene.back : scene.view); }), { type: "check", label: "Play", value: o.play, set: (play) => set({ play }) }],
  facts: (ctx, o) => {
    const { r, refused, shape } = priced(ctx, o), d = ctx.data, K = ctx.all.collectives, n = count(ctx, o), one = chipOf(ctx, shapeOf(ctx)), art = `State of the art. ${d.published.map((p: any) => `${p.what}: ${p.value}`).join(". ")}.`;
    const sources = [...d.published.map((p: any) => `${p.what}: ${p.source}. ${p.url}`), `Outline and tray order: ${d.outline_mm.source}. ${d.outline_mm.url}`, `Tray size and shelf positions: ${d.tray_mm.source}. ${d.tray_mm.url}`, "Switch, network card and link numbers: data/rack/components.yaml, with quotes", "Copper reach: data/serdes/reach_crossover.json, IEEE channel operating margin code"];
    if (!shape) return { warning: "This model's shape is not in the page's data, so the rack is not priced.", notes: [art], sources }; if (refused) return { warning: `Refused: ${refused}`, notes: ["Choose fewer chips or another split.", art], sources }; if (!r || !one) return { notes: ["Waiting for this chip's own run.", art], sources };
    const [up, out] = r.levels, half = priced(ctx, o, { sw: 0.5 }).r!, full = priced(ctx, o, { sw: 1 }).r!, swW = up.switches * up.switchW * Number(o.sw), energy = Object.entries(r.energy).filter(([, v]) => v > 0).map(([k, v]): [string, number] => [k, (1000 * v) / (r.tokens_per_s * r.step)]);
    const plain = o.latency === "a100" && Number(o.port) === 1, ask = askRack(ctx, { chips: n, strategy: o.strategy, topology: "nvl72", algorithm: o.algo }), e: any = ask.result?.ok ? ask.result.rack?.rack : null, base = priced(ctx, o, { latency: "a100", port: 1, sw: 1 }).r;
    const rows: Array<[string, string]> = [["Speed", `${whole(r.tokens_per_s)} tok/s`], ["Step", s3(r.step)], ["Efficiency", pct(r.efficiency)], ["Rack power", `${three(r.watts / 1000)} kW`], ["Energy", `${three(r.j_per_token * 1000)} mJ/token`], ["Speed for each MW", `${three(r.tok_s_mw / 1e6)} M tok/s`], ["Switches", `${up.switches} at ${whole(up.switchW * Number(o.sw))} W, ${three(swW / 1000)} kW`], ["At half the switch power", `${three(half.j_per_token * 1000)} mJ/token`], ...(r.comm ? [["Links busy", pct(r.busy[0])], ["Each chip sends", bytesText(r.parts[0].bytes)]] as Array<[string, string]> : [["Links busy", "0%, nothing to send"] as [string, string]])];
    if (out && r.comm) rows.push(["Between racks, busy", pct(r.busy[1])], ["Between racks, sent", bytesText(r.parts[1].bytes)]);
    if (out) rows.push(["Leaf and spine", `${out.leaves} + ${out.spines}, ${three((out.switches * out.switchW) / 1000)} kW`], ["Network cards", `${out.nics}, ${three((out.nics * out.nicW) / 1000)} kW`]);
    if (e && base) { const off = base.step / e.step_s - 1, j = base.j_per_token / e.j_per_token_full_switch_power - 1; rows.push(["Engine's rack run", Math.abs(off) < 1e-6 && Math.abs(j) < 1e-6 ? "the same" : `${(100 * off).toFixed(1)}% in time`]); } else rows.push(["Engine's rack run", ask.state === "running" ? "running" : "failed, see below"]);
    const notes = [`The switch count and power are assumptions. The engine counts ${up.switches} switch chip${up.switches > 1 ? "s" : ""} of the NVLink 4 class (3.2 TB/s each) for these ${n} chips, ${levels(K, "nvl72", 72)[0].switches} for a full rack at the full port, and gives each 374 W, scaled by lanes from an InfiniBand switch. The published rack has 18 larger chips of 7.2 TB/s, and no maker's figure for their power was found. At half the power, energy per token moves from ${three(full.j_per_token * 1000)} to ${three(half.j_per_token * 1000)} mJ.`,
      `Scaled the same way, the 18 published chips would take ${three((18 * 747 * 144) / 256 / 1000)} kW (144 lanes each, at twice the lane rate) or ${three((18 * 373.5 * 7.2) / 3.2 / 1000)} kW (by bandwidth). That is our arithmetic, for the scale of the doubt.`];
    if (ask.result && !ask.result.ok) notes.push(`The engine's own rack run stopped: ${ask.result.reason}. The numbers here use the same formulas on this chip's run.`); else if (!plain) notes.push("The engine's run is at the full port, the assumed switch power and the fitted latency. This page changes those with the same formulas.");
    if (o.power) { const a = ((r.energy["Chips, working"] + r.energy["Chips, waiting"]) / r.step / n) * 4, b = swW / Math.ceil(n / 72) / 9; notes.push(`Colour runs from blue at 0 to red at ${three(Math.max(a, b))} W a tray. A compute tray here is ${three(a)} W of our chips and a switch tray ${three(b)} W, on average.`); }
    notes.push(`Copper or optics: passive copper reaches ${K.reach_m.toFixed(2)} m at 200 Gb/s a lane in our channel runs. The longest run between trays here is 0.80 m, so the rack is copper. A leaf switch is taken as ${K.scale_out.gpu_to_leaf_m} m away and a spine ${K.scale_out.leaf_to_spine_m} m, so those are optics at ${K.optical_pj.toFixed(1)} pJ/bit against ${K.copper_pj.toFixed(1)}. Both lengths are assumed.`);
    if (out) notes.push(`${out.leaves} leaf and ${out.spines} spine switches are the fewest that carry every port. NVIDIA's plan for 1,152 chips uses ${d.superpod.leaf} leaf, ${d.superpod.spine} spine and ${d.superpod.core} core switches of the same kind, where this count gives 36 and 18.`);
    notes.push("Counted: chips, links, switches and network cards. Not counted: host processors, pumps, power conversion. The published rack is at a few nanometres and 1 kW class chips, so its power is not a target for ours.", o.strategy === "tp" ? "The split is ideal. Each chip's real share is larger, see Splitting a model." : o.strategy === "ep" ? "Every chip keeps the whole one-chip step. Its real share is smaller, see Splitting a model." : "No repeated work is left out for this split.", art);
    return { rows, bars: { unit: "mJ/token", parts: energy }, equations: ["J/token = rack power × step / tokens", "tok/s per MW = 1 / (J/token)"], notes, sources };
  },
  plot: {
    title: () => "Energy per token (mJ) against port size", height: 150, note: (ctx, o) => `Blue: switch power as assumed. Orange: half of it. ${count(ctx, o)} chips, split as chosen.`,
    draw: (c, w, h, ctx, o, _, css) => {
      const one = (sw: number) => PORTS.map(([port]) => priced(ctx, o, { port, sw }).r?.j_per_token ?? NaN).reverse(), a = one(1), b = one(0.5), self = chipOf(ctx, shapeOf(ctx)), max = Math.max(...a.filter(isFinite), 0) * 1000; c.fillStyle = css("--ink-3"); if (!max || !self) { c.fillText("No priced rack yet", 8, 20); return; }
      const step = [1, 2, 5].flatMap((m) => [0.1, 1, 10, 100, 1000].map((e) => m * e)).sort((x, y) => x - y).find((v) => max / v <= 4)!, top = Math.ceil(max / step) * step, L = 44, B = 24, T = 8, X = (i: number) => L + 24 + (i / (PORTS.length - 1)) * (w - L - 60), Y = (v: number) => h - B - (v / top) * (h - B - T);
      c.strokeStyle = css("--rule"); c.lineWidth = 1; c.textAlign = "right"; for (let v = 0; v <= top + 1e-9; v += step) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(w - 8, Y(v)); c.stroke(); c.fillText(v ? three(v) : "0", L - 6, Y(v) + 4); } c.textAlign = "center"; [...PORTS].reverse().forEach(([, t], i) => c.fillText(t, X(i), h - 7));
      const alone = (1000 * self.energy) / self.tokens; c.setLineDash([4, 3]); c.strokeStyle = css("--ink-3"); c.beginPath(); c.moveTo(L, Y(alone)); c.lineTo(w - 8, Y(alone)); c.stroke(); c.setLineDash([]); c.textAlign = "right"; c.fillText("one chip alone", w - 10, Y(alone) - 5);
      ([[a, "--s1"], [b, "--s2"]] as Array<[number[], string]>).forEach(([v, colour]) => { c.strokeStyle = css(colour); c.fillStyle = css(colour); c.lineWidth = 2; c.beginPath(); v.forEach((y, i) => (i ? c.lineTo(X(i), Y(y * 1000)) : c.moveTo(X(i), Y(y * 1000)))); c.stroke(); v.forEach((y, i) => { c.beginPath(); c.arc(X(i), Y(y * 1000), 3, 0, 7); c.fill(); }); });
    },
  },
};
