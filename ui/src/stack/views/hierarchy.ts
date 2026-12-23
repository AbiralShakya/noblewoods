import type { Boundary, Control, Ctx, Facts, Scene, StackView } from "../types";
import { buildHierarchy, bytes, rate } from "../scenes/hierarchy";
import { chipControls } from "./package";

interface Level { key: string; name: string; capacity: number; bandwidth: number | null; pj: number | null; bytes: number | null; busy: number | null; energy: number | null; area: number | null; evidence: string; stacks?: number; dies?: number; rows: Array<[string, string]> }
const NAMES: Record<string, [string, string]> = {
  regs: ["Registers in the cells", "On a GPU: registers beside each lane"], local: ["Local SRAM", "Google calls this level VMEM; on an NVIDIA GPU it is shared memory and L1"], sram: ["Shared SRAM", "Google's CMEM; on a GPU, the L2 cache"], stacked: ["Stacked SRAM", "A second die, hybrid bonded, like AMD's 3D V-Cache"], hbm: ["HBM", "Stacked DRAM beside the die"],
};
const EVIDENCE: Record<string, string> = { characterized: "Simulated from circuits", published: "Published figures", derived: "Derived", assumption: "Assumed", "measured-validated": "Checked against measurements" };
const pct = (x: number | null) => (x === null ? "run to see" : `${(100 * x).toFixed(x < 0.1 ? 1 : 0)}%`), size = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(1)} MB`);
const over = (ctx: Ctx) => ctx.get<Record<string, unknown>>("overrides", {});
const mib = (v: unknown, otherwise: number) => { const m = /^\s*([\d.]+)\s*MiB\s*$/.exec(String(v)); return m ? Number(m[1]) : otherwise; };
const sizes = (ctx: Ctx) => ({ local: mib(over(ctx)["hardware.tiers.local.size"], 2), sram: mib(over(ctx)["hardware.tiers.sram.size"], 16) });

function levels(ctx: Ctx): Level[] {
  const run = ctx.run, d = ctx.data, step = run?.summary.step_time_s ?? 1, cells = d.array_shape[0] * d.array_shape[1] * (Number(ctx.get("compute.arrays.count", 8)) || 8), own = sizes(ctx), b = (k: string): Boundary | undefined => run?.boundaries.find((x) => x.name === k && x.present), cap = (k: string) => run?.levels.find((x) => x.name === k)?.capacity_bytes ?? null;
  const logic = run?.geometry.dies.find((x) => x.role === "logic"), stackedDie = run?.geometry.dies.find((x) => x.name === "sram_die"), local = cap("local") ?? own.local * 2 ** 20, shared = cap("sram") ?? own.sram * 2 ** 20, sram = logic?.sram_mm2 ?? 220.5, mxu = run?.compute.find((c) => c.unit === "mxu"), stacks = Math.max(1, Math.min(8, Number(ctx.get("memory.hbm.stacks", 2)) || 2));
  const make = (key: string, capacity: number, area: number | null, more: Partial<Level> = {}): Level => {
    const x = b(key), l: Level = { key, name: NAMES[key][0], capacity, area, bandwidth: x?.bandwidth_bytes_per_s ?? null, pj: x?.energy_per_bit_j ? x.energy_per_bit_j * 1e12 : null, bytes: x?.bytes_per_step ?? null, busy: x?.actual_time_s != null ? x.actual_time_s / step : null, energy: x?.actual_energy_j != null && run ? x.actual_energy_j / run.summary.step_energy_j : null, evidence: x ? EVIDENCE[x.evidence] ?? x.evidence : "run to see", rows: [], ...more };
    l.rows = [["Capacity", bytes(l.capacity)], ["Bandwidth", l.bandwidth ? rate(l.bandwidth) : "run to see"], ["Read energy", l.pj ? `${l.pj.toFixed(2)} pJ/bit` : key === "regs" ? "inside the multiply" : "run to see"], ["Moved per token", l.bytes && run ? size(l.bytes / run.tokens_per_step) : key === "regs" ? "not counted apart" : "run to see"], ["Busy, share of the step", key === "regs" ? "not counted apart" : pct(l.busy)], ["Share of the step's energy", key === "regs" ? "inside the multiply" : pct(l.energy)], ["Evidence", l.evidence]]; return l;
  };
  const out = [make("regs", cells, run?.geometry.mxu_mm2 ?? 451.9, { bandwidth: mxu?.peak_flops_per_s ?? null, evidence: "Arithmetic" }), make("local", local, (sram * local) / (local + shared)), make("sram", shared, (sram * shared) / (local + shared))];
  if (cap("stacked")) out.push(make("stacked", cap("stacked")!, stackedDie?.sram_mm2 ?? null));
  out.push(make("hbm", cap("hbm") ?? stacks * 48 * 2 ** 30, d.hbm_outline_mm[0] * d.hbm_outline_mm[1] * d.hbm_dies * stacks, { stacks, dies: d.hbm_dies })); return out;
}
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const resize = (ctx: Ctx, key: string, v: string, base: number) => { const next = { ...over(ctx) }; if (Number(v) === base) delete next[key]; else next[key] = `${v}MiB`; ctx.edit([["overrides", Object.keys(next).length ? next : undefined]]); };

export const view: StackView = {
  id: "hierarchy", order: 40, title: "Memory hierarchy", about: "Where this chip keeps data, and what one step moves.", chip: true,
  options: { size: "capacity", level: "hbm", seconds: 30, chart: "bandwidth" },
  build: (ctx, o) => buildHierarchy(levels(ctx), ctx.run, o) as unknown as Scene,
  controls: (ctx, o, set) => {
    const chip = chipControls(ctx).filter((c) => ["Package", "HBM stacks"].includes(c.label)), now = sizes(ctx), rules = ctx.get<Array<{ class: string; level: string }>>("memory.placement", []), acts = rules.find((r) => r.class === "activation")?.level ?? "auto";
    const list = (base: number[], v: number): Array<[number, string]> => [...new Set([...base, v])].sort((a, b) => a - b).map((n) => [n, `${n} MiB`]);
    return [pick("Level", levels(ctx).map((l) => [l.key, l.name]), o.level, (level) => set({ level })), pick("Local SRAM", list([1, 2, 4], now.local), now.local, (v) => resize(ctx, "hardware.tiers.local.size", v, 2)), pick("Shared SRAM", list([4, 8, 16, 24], now.sram), now.sram, (v) => resize(ctx, "hardware.tiers.sram.size", v, 16)), ...chip,
      pick("Activations live in", [["auto", "SRAM when they fit"], ["hbm", "HBM"]], acts, (v) => { const rest = rules.filter((r) => r.class !== "activation"); const next = v === "auto" ? rest : [...rest, { class: "activation", level: v }]; ctx.edit([["memory.placement", next.length ? next : undefined]]); }),
      pick("Chart", [["bandwidth", "Bandwidth against capacity"], ["energy", "Energy per bit"]], o.chart, (v) => set({ chart: v })), { type: "slider", label: "One step lasts", min: 10, max: 60, step: 5, value: o.seconds, unit: "s", set: (seconds) => set({ seconds }) }];
  },
  tools: (ctx, o, set, look) => [pick("Size shows", [["capacity", "Capacity"], ["area", "Silicon area"]], o.size, (v) => { set({ size: v }); look(buildHierarchy(levels(ctx), null, { ...o, size: v }).view); })],
  facts: (ctx, o, scene) => {
    const all = levels(ctx), l = all.find((x) => x.key === o.level) ?? all[all.length - 1], run = ctx.run, d = ctx.data, path = run ? ["logic_controller_to_bank", "memory_controller:hbm", "hbm_attachment"].reduce((s, k) => s + (run.boundaries.find((b) => b.name === k)?.actual_energy_j ?? 0), 0) : 0, near: any[] = d.published.filter((p: any) => p.level === l.key), rows = [...l.rows], notes = [`${NAMES[l.key][1]}.`];
    if (l.key === "regs") notes.push(`One resident INT8 weight per cell: ${bytes(l.capacity)} in all. Activation and sum registers are not counted. The bandwidth is arithmetic: two bytes, a weight and an activation, for each multiply-add at the arrays' peak rate.`);
    if (l.key === "stacked") { const bond = run?.boundaries.find((b) => b.name === "sram_die_controller_to_bank"); if (bond?.bandwidth_bytes_per_s) rows.splice(2, 0, ["Through the bonds and bus", rate(bond.bandwidth_bytes_per_s)]); }
    const c = l.key === "local" || l.key === "sram" ? d.cacti[String(l.capacity)] : null; if (c && l.area && l.pj) { rows.push(["Read energy, CACTI 7", `${c.read_pj_per_bit.toFixed(2)} pJ/bit`], ["Area, ours and CACTI 7", `${l.area.toFixed(0)} and ${c.area_mm2.toFixed(0)} mm²`]); notes.push(`CACTI charges every wire of its distribution tree on every access; this engine charges random data at half activity, about four times less per wire. docs/backends/OPENRAM.md finds that this explains most of the energy difference. The area is larger because the open 45 nm cell and its macros are larger. Treat our SRAM energy as low and our area as high.`); }
    if (l.key === "hbm" && path && run) { rows.push(["Path from HBM, share of energy", pct(path / run.summary.step_energy_j)]); notes.push("The energy per bit is the DRAM alone. The controller, the package wires and the bus across the die are the path, counted apart."); }
    for (const p of near) rows.push([`${p.maker}, ${p.part}, ${p.year}`, p.bandwidth ? `${bytes(p.bytes)}, ${rate(p.bandwidth)}` : bytes(p.bytes)]);
    const f: Facts = { rows, notes: [...notes,
      "This chip's SRAM is a scratchpad: the compiler decides what sits where and when it moves, so the time of every transfer is known before the step runs. A GPU's L1 and L2 are caches: hardware keeps what was used recently and checks tags on each access. A cache needs no plan and suits unpredictable programs, but it spends energy on tags, and a miss can stall the work.",
      o.size === "capacity" ? "Each cube's volume is its capacity, on one scale. Pipes have a cross-section proportional to bandwidth." : "Footprints are true silicon area; each HBM die is drawn at the standard's largest outline. Heights are not to scale. Pipes have a cross-section proportional to bandwidth.",
      run ? `One dot is ${size((scene?.unit as number) ?? 1e8)}. A path is lit for the share of each layer's time that it is busy. HBM bytes per layer come from the run; the SRAM bytes are spread evenly over time, because the run does not split them by layer. Reads and writes are drawn in one direction, and paths can be busy at the same time.` : "Dots appear after the first run.",
      "The bar is the energy of one step. Everything else is arithmetic, clocks, leakage and standby. Published parts are newer processes, 7 nm and below, unless this chip is set to one."], sources: ["Capacity, bandwidth, bytes, energy and evidence: this run", d.shape_source, d.cacti.source, ...new Set(near.map((p) => `${p.source}. ${p.where}`))] };
    if (run) f.bars = { unit: "mJ", parts: [...all.filter((x) => x.energy).map((x) => [x.name, x.energy! * run.summary.step_energy_j * 1000] as [string, number]), ["Path from HBM", path * 1000], ["Everything else", (run.summary.step_energy_j - path - all.reduce((s, x) => s + (x.energy ?? 0) * run.summary.step_energy_j, 0)) * 1000]] };
    return f;
  },
  plot: {
    height: 210, title: (_, o) => (o.chart === "bandwidth" ? "Bandwidth against capacity" : "Read energy per bit"),
    draw: (c, w, h, ctx, o, _s, css) => {
      const all = levels(ctx); c.clearRect(0, 0, w, h); c.textBaseline = "middle"; c.lineWidth = 1; c.textAlign = "left";
      if (o.chart === "energy") {
        const list = all.filter((l) => l.pj), top = Math.max(1, ...list.map((l) => l.pj!)), lh = Math.min(40, (h - 8) / Math.max(1, list.length)); if (!list.length) { c.fillStyle = css("--ink-3"); c.fillText("Appears after the first run.", 4, h / 2); }
        list.forEach((l, i) => { const y = 4 + (i + .5) * lh; c.fillStyle = css("--ink-2"); c.fillText(l.name, 0, y); c.fillStyle = css("--s1"); c.fillRect(92, y - 7, (w - 160) * (l.pj! / top), 14); c.fillStyle = css("--ink"); c.fillText(`${l.pj!.toFixed(2)} pJ`, 98 + (w - 160) * (l.pj! / top), y); }); return;
      }
      const X0 = 13, X1 = 42, Y0 = 11.8, Y1 = 13.6, L = 58, B = 24, x = (b: number) => L + ((Math.log2(b) - X0) / (X1 - X0)) * (w - L - 8), y = (r: number) => h - B - ((Math.log10(r) - Y0) / (Y1 - Y0)) * (h - B - 10);
      for (const r of [1e12, 3e12, 1e13, 3e13]) { c.strokeStyle = css("--rule"); c.beginPath(); c.moveTo(L, y(r)); c.lineTo(w - 8, y(r)); c.stroke(); c.fillStyle = css("--ink-3"); c.fillText(`${r / 1e12} TB/s`, 0, y(r)); }
      c.textAlign = "center"; for (const b of [2 ** 15, 2 ** 20, 2 ** 25, 2 ** 30, 2 ** 35, 2 ** 40]) { c.fillStyle = css("--ink-3"); c.fillText(bytes(b), x(b), h - 9); } c.textAlign = "left";
      for (const p of ctx.data.published) if (p.bandwidth) { c.strokeStyle = css("--ink-3"); c.beginPath(); c.arc(x(p.bytes), y(p.bandwidth), 3.5, 0, 7); c.stroke(); if (/V-Cache|Ironwood/.test(p.part)) { c.fillStyle = css("--ink-3"); const s = p.part.replace(" HBM", ""); if (s === "Ironwood") c.fillText(s, x(p.bytes) - c.measureText(s).width / 2, y(p.bandwidth) - 15); else c.fillText(s, x(p.bytes) + 8, y(p.bandwidth) + 7); } }
      const seen = all.filter((l) => l.bandwidth); c.strokeStyle = css("--s1"); c.beginPath(); seen.forEach((l, i) => (i ? c.lineTo(x(l.capacity), y(l.bandwidth!)) : c.moveTo(x(l.capacity), y(l.bandwidth!)))); c.stroke();
      for (const l of seen) { c.fillStyle = css("--s1"); c.beginPath(); c.arc(x(l.capacity), y(l.bandwidth!), l.key === o.level ? 5.5 : 4, 0, 7); c.fill(); const [dx, dy, al] = ({ regs: [9, 0, "left"], local: [0, 15, "center"], sram: [2, 23, "left"], stacked: [4, -14, "right"], hbm: [10, 0, "left"] } as Record<string, [number, number, CanvasTextAlign]>)[l.key]; c.textAlign = al; c.fillStyle = css("--ink"); c.fillText(l.key === "regs" ? "Registers" : l.name, x(l.capacity) + dx, y(l.bandwidth!) + dy); }
    },
    note: (_, o) => (o.chart === "bandwidth" ? "Both axes are logarithmic. Filled: this chip. Open: published HBM and AMD's stacked cache." : "The memory alone, without the path to it."),
  },
};
