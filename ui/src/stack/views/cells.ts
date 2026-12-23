import type { Control, Ctx, Facts, Opt, Scene, StackView } from "../types";
import { buildBank, buildSram, buildStack, camera } from "../scenes/cells";
import { limits, paintSchedule, schedule, type Timing } from "../scenes/dram";

// The moving clock and the plot it repaints: one per page, so changing a control does not restart the read.
const clock: { t: number; paint?: () => void } = { t: 0 };
const spacing = (ctx: Ctx) => ctx.get<string>("memory.hbm.column_spacing", "design_budget");
function timing(ctx: Ctx, o: Opt): Timing { const s = ctx.data.timing[o.set]; return o.set === "engine" && spacing(ctx) === "jedec_hbm3" ? { ...s.ns, tCCD_S: s.jedec_tCCD_S } : s.ns; }
const plan = (ctx: Ctx, o: Opt) => { const t = timing(ctx, o); return { t, s: schedule(t, o.bytes, o.banks), l: limits(t, o.bytes, o.banks) }; };
const PEAK = 4.096e12, pct = (x: number) => `${(100 * x).toFixed(1)}%`, tb = (x: number) => `${(x / 1e12).toFixed(2)} TB/s`;
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const published = (ctx: Ctx, k: string) => ctx.data.published[k].map((p: any) => [`${p.part} (${p.maker}, ${p.year})`, `${p.value} ${p.unit}`] as [string, string]);
const cites = (ctx: Ctx, k: string) => ctx.data.published[k].map((p: any) => `${p.source}. ${p.where}`);

function sramFacts(ctx: Ctx): Facts {
  const { macro: m, cell, cacti, wave } = ctx.data, share = (m.rows * m.columns * cell.width_um * cell.height_um) / m.area_um2, own = cell.width_um * cell.height_um, cross = (col: number, v: number, up: boolean) => wave.find((r: number[]) => (up ? r[col] >= v : r[col] <= v && r[0] > 0.2))?.[0] ?? 0, word = cross(1, 0.5, true), fall = cross(2, 0.9, false), low = cross(2, 0.7, false), out = cross(6, 0.5, false);
  return {
    rows: [["Bit cell area", `${own.toFixed(3)} µm²`], ["Cells' share of the macro", pct(share)], ["Density of the macro", `${((m.bytes * 8) / m.area_um2).toFixed(2)} Mb/mm²`], ["Read current of a cell", `${m.read_current_ua.toFixed(0)} µA`], ["Word line to 0.1 V on the bit line", `${((fall - word) * 1000).toFixed(0)} ps`], ["Word line to data out", `${((out - word) * 1000).toFixed(0)} ps`],
      ["Read energy, this macro", `${m.read_pj_per_bit.toFixed(3)} pJ/bit`], ["Read energy, CACTI 7", `${cacti["4096"].read_pj_per_bit.toFixed(3)} pJ/bit`], ["Macro area", `${(m.area_um2 / 1e6).toFixed(4)} mm²`], ["Macro area, CACTI 7", `${cacti["4096"].area_mm2.toFixed(4)} mm²`], ...published(ctx, "sram")],
    equations: ["dV/dt = I_cell / C_bitline", `C ≈ ${m.read_current_ua.toFixed(0)} µA × ${((low - fall) * 1000).toFixed(0)} ps / 0.2 V ≈ ${((m.read_current_ua * (low - fall)) / 0.2).toFixed(0)} fF`],
    notes: ["A read raises one word line. Each cell on it pulls one of its two bit lines down slowly, and a sense amplifier decides from a small difference. The cell keeps its value, so nothing is written back.", "The capacitance is read off the curve between 0.9 and 0.7 V. The curve is a SPICE solution of one column of 131 cells with wire resistance and capacitance. We chose when the sense amplifier turns on.",
      "Our open 45 nm cell is 2.7 times the area of Intel's 45 nm product cell, and the whole macro is about 3 times CACTI's estimate. Read the SRAM areas here as high.", "Layout shapes and metal heights are to scale. The gate's thickness, and the size of the decoder and sense amplifiers, are assumed. The array is drawn about 100 times smaller than the cell."],
    sources: [cell.source, m.source, "SPICE deck: ngspice 47, described in vlsr/stack/steps/_memory_data.py", cacti.source, ...cites(ctx, "sram")],
  };
}
function dramFacts(ctx: Ctx, o: Opt): Facts {
  const { t, s, l } = plan(ctx, o), n = s.bursts, d = ctx.data, e = d.energy, stacks = Number(ctx.get("memory.hbm.stacks", 2)) || 2, per = e.read_pj_per_bit + e.row_pj / (o.bytes * 8), select = ctx.run?.operations.by_name.find((r) => r.name === "experts.select"), rate = select && select.time_s ? select.hbm_bytes / select.time_s : 0, x = d.ramulator.expert.engine, rows: Array<[string, string]> = [["Sustained, this schedule", pct(s.share)], [`Of ${stacks} stack${stacks > 1 ? "s" : ""}`, `${tb((PEAK / 2) * stacks * s.share)} of ${tb((PEAK / 2) * stacks)}`], ["Slowest limit", l.bound[0]], ["Time lost to refresh", pct(l.refresh)], ["Energy, row and read", `${per.toFixed(2)} pJ/bit`]];
  if (o.view === "hbm") rows.push(["Banks per pseudochannel", "48 (engine: 32)"], ...published(ctx, "hbm"));
  else rows.push(...published(ctx, "dram"));
  const f: Facts = {
    rows, equations: ["share = burst (1 − tRFC / tREFI) / slowest", ...l.each.map(([k, v]) => `${v.toFixed(2).padStart(6)} ns per burst: ${k}`), `share = ${t.burst.toFixed(2)} × (1 − ${l.refresh.toFixed(3)}) / ${l.bound[1].toFixed(2)} = ${pct(((1 - l.refresh) * t.burst) / l.bound[1])}`],
    notes: [`A read must first open a row: ${t.tRCD} ns to copy 1 KiB into the row buffer. Then every 32 bytes from that row take ${t.burst} ns on the pins. Reading ${o.bytes} bytes per row means ${n} read${n > 1 ? "s" : ""} for each opening.`,
      `Model weights for a mixture of experts: one expert is 3 MiB in a row, so each pseudochannel reads 24 rows nearly end to end. Ramulator 2.1 with this engine's timings sustains ${pct(x.expert.share)} of the pins on that pattern, and ${pct(x.stream.share)} on an endless stream. If every 256 bytes needed a new row it would be ${pct(x.stripe.share)}.`],
    sources: [d.timing[o.set].source, d.ramulator.source, e.source, ...cites(ctx, o.view === "hbm" ? "hbm" : "dram")],
  };
  if (rate) f.warning = `This run charges expert reads ${tb(rate)}, ${pct(rate / ((PEAK / 2) * stacks))} of the pins. The simulation says that is too harsh: the engine opens a row for every 256 bytes and also counts the row-opening limit twice.`;
  if (o.set !== "engine") f.notes!.push("The run beside this page still uses the engine's budgets. This timing set changes the drawing and these facts only.");
  if (o.set === "ramulator") f.notes!.push(`Ramulator's own HBM4 layout has two bank groups in each rank, not the engine's eight. With two groups and these limits it sustains ${pct(d.ramulator.expert.ramulator.stream.share)} on an endless stream, because reads in one group must be 2.5 ns apart. This drawing keeps eight groups.`);
  f.notes!.push(o.view === "hbm" ? "The outline is the standard's largest, 14.2 by 11 mm. Thickness, via count and where banks sit are for illustration. Published stacks run their pins faster than the 8 Gb/s used here." : "Not to scale. Writes, the command bus shared by two pseudochannels and the gap between stacked ranks are left out. Published energies use other voltages and access patterns, and the HBM2 and AMD figures include the package wires.");
  return f;
}

export const view: StackView = {
  id: "cells", order: 50, title: "SRAM, DRAM and HBM", about: "One read, followed inside each kind of memory.", chip: true,
  options: { view: "dram", set: "engine", bytes: 256, banks: 32, lift: 0.4, slow: 40 },
  build: (ctx, o) => {
    clock.paint = undefined; if (o.view === "sram") return buildSram(ctx.data, { ...o, rate: o.slow * 0.004 }, clock) as unknown as Scene;
    const { t, s } = plan(ctx, o), make = o.view === "hbm" ? buildStack : buildBank; return make(ctx.data, { ...o, rate: o.slow }, s, t, clock) as unknown as Scene;
  },
  controls: (ctx, o, set) => [
    ...(o.view === "sram" ? [] : [
      { type: "slider", label: "Bytes per opened row", min: 5, max: 10, step: 1, value: Math.log2(o.bytes), format: () => `${o.bytes} B`, set: (v: number) => set({ bytes: 2 ** v }) } as Control,
      pick("Banks", [1, 2, 4, 8, 16, 32, 48].map((n) => [n, String(n)]), o.banks, (v) => set({ banks: Number(v) })),
      pick("Column spacing", [["jedec_hbm3", "1 ns (HBM3 standard)"], ["design_budget", "2 ns (cautious budget)"]], spacing(ctx), (v) => ctx.edit([["memory.hbm.column_spacing", v]])),
      pick("Timed by", [["closed_form", "Our formula"], ["ramulator", "Ramulator"], ["ramulator_gap_2", "Ramulator, faster part"]], ctx.get("memory.hbm.timing", "closed_form"), (v) => ctx.edit([["memory.hbm.timing", v]])),
      pick("Pin speed", [["4", "4 Gb/s"], ["6.4", "6.4 Gb/s"], ["8", "8 Gb/s"]], String(ctx.get("memory.hbm.pin_rate_gbps", 8)), (v) => ctx.edit([["memory.hbm.pin_rate_gbps", Number(v)]])),
      pick("Dice in a stack", [["8", "8"], ["12", "12"], ["16", "16"]], String(ctx.get("memory.hbm.stack_dice", 12)), (v) => ctx.edit([["memory.hbm.stack_dice", Number(v)]])),
      pick("Timing limits", Object.entries<any>(ctx.data.timing).map(([k, v]) => [k, v.name]), o.set, (v) => set({ set: v }))]),
    { type: "slider", label: "Speed", min: 5, max: 200, step: 5, value: o.slow, format: (v) => (o.view === "sram" ? `${(v * 4).toFixed(0)} ps/s` : `${v} ns/s`), set: (slow) => set({ slow }) },
    ...(o.view === "dram" ? [] : [{ type: "slider", label: "Take apart", min: 0, max: 1, step: 0.05, value: o.lift, set: (lift: number) => set({ lift }) } as Control]),
  ],
  tools: (_, o, set, look) => [pick("Show", [["sram", "SRAM"], ["dram", "DRAM bank"], ["hbm", "HBM stack"]], o.view, (v) => { set({ view: v }); look(camera(v, o)); })],
  facts: (ctx, o) => (o.view === "sram" ? sramFacts(ctx) : dramFacts(ctx, o)),
  plot: {
    height: 190, title: (_, o) => (o.view === "sram" ? "Voltages during one read" : o.banks > 8 ? "Bank groups and the data pins" : "Banks and the data pins"),
    draw: (c, w, h, ctx, o, _s, css) => {
      if (o.view === "sram") { clock.paint = () => paintWave(c, w, h, ctx.data.wave, css); } else { const { t, s } = plan(ctx, o); clock.paint = () => paintSchedule(c, w, h, css, s, t, o.banks, clock.t); } clock.paint();
    },
    note: (ctx, o) => (o.view === "sram" ? "SPICE, 45 nm, 1.0 V, 25 °C." : `Solved clock by clock: ${pct(plan(ctx, o).s.share)} of the pins' time carries data.`),
  },
};
function paintWave(c: CanvasRenderingContext2D, w: number, h: number, wave: number[][], css: (n: string) => string) {
  const L = 30, R = 6, x = (t: number) => L + (t / 1.2) * (w - L - R), y = (v: number) => h - 34 - (v / 1.1) * (h - 42); c.clearRect(0, 0, w, h); c.font = "11px Inter, sans-serif"; c.textBaseline = "middle"; c.lineWidth = 1;
  for (const v of [0, 0.5, 1]) { c.strokeStyle = css("--rule"); c.beginPath(); c.moveTo(L, y(v)); c.lineTo(w - R, y(v)); c.stroke(); c.fillStyle = css("--ink-3"); c.fillText(`${v} V`, 0, y(v)); }
  const lines: Array<[number, string, string]> = [[1, "Word line", "--s1"], [2, "Bit line", "--s2"], [3, "Its pair", "--s3"], [6, "Data out", "--s4"]]; let k = L;
  for (const [col, name, colour] of lines) { c.strokeStyle = css(colour); c.lineWidth = 1.8; c.beginPath(); wave.forEach((r, i) => (i ? c.lineTo(x(r[0]), y(r[col])) : c.moveTo(x(r[0]), y(r[col])))); c.stroke(); c.fillStyle = css(colour); c.fillRect(k, h - 9, 8, 8); c.fillStyle = css("--ink-2"); c.fillText(name, k + 12, h - 5); k += c.measureText(name).width + 26; }
  c.textAlign = "right"; c.fillStyle = css("--ink-3"); c.fillText("1.2 ns", w - R, h - 22); c.textAlign = "left"; c.fillText("0", L, h - 22); c.strokeStyle = css("--ink"); c.lineWidth = 1; c.beginPath(); c.moveTo(x(clock.t % 1.2), 4); c.lineTo(x(clock.t % 1.2), h - 34); c.stroke();
}
