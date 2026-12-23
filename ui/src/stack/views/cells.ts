import { createElement } from "react";
import type { Control, Ctx, StackView } from "../types";
import { CellsSheet, clocksOf, gapOf, losses, readPath } from "../sheets/cells";

const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const cites = (ctx: Ctx, k: string) => ctx.data.published[k].map((p: any) => `${p.source}. ${p.where}`);
const RUNS: Array<[number, string]> = [[128, "128 B"], [256, "256 B"], [512, "512 B"], [1024, "1 KiB, one page"], [2048, "2 KiB"], [8192, "8 KiB"], [24576, "24 KiB, a 3 MiB expert"], [0, "Endless stream"]];

export const view: StackView = {
  id: "cells", order: 50, title: "SRAM, DRAM and HBM", about: "One HBM4 pseudochannel against the clock, and the read path of the SRAM macro.", chip: true,
  options: { view: "hbm", window: "cross", run: 0, queue: 128 },
  sheet: (ctx, o) => createElement(CellsSheet, { ctx, o }),
  controls: (ctx, o, set) => [
    pick("Show", [["hbm", "HBM4 command and data bus"], ["sram", "SRAM read path"]], o.view, (view) => set({ view })),
    ...(o.view === "sram" ? [] : [
      pick("Drawn window", [["cross", "Reads change stack ID"], ["row", "A row opens"], ["refresh", "Refresh begins"]], o.window, (window) => set({ window })),
      pick("Bytes in a row", RUNS, o.run, (v) => set({ run: Number(v) })),
      pick("Reads queued", o.run === 0 ? [32, 64, 128, 256].map((n) => [n, `${n} a channel`]) : [[128, "128 a channel"]], o.run === 0 ? o.queue : 128, (v) => set({ queue: Number(v) })),
      pick("Between stack IDs", [["ramulator", "3 clocks, the standard"], ["ramulator_gap_2", "2 clocks, Samsung 2026"]], gapOf(ctx) === 2 ? "ramulator_gap_2" : "ramulator", (v) => ctx.edit([["memory.hbm.timing", v]])),
      pick("HBM stacks", [1, 2, 3].map((n) => [n, String(n)]), ctx.get("memory.hbm.stacks", 2), (n) => ctx.edit([["memory.hbm.stacks", Number(n)]])),
    ]),
  ],
  facts: (ctx, o) => {
    if (o.view === "sram") { const r = readPath(ctx), { macro: m, cell, cacti, devices } = ctx.data; return {
      rows: [["Read current, mean over 1.0 to 0.5 V", `${m.read_current_ua.toFixed(1)} µA`], ["Bit-line capacitance, off the curve", `${r.cbl.toFixed(1)} fF`], ["Bit-line swing at the end", `${(1 - r.end).toFixed(2)} V`], ["Clock to data, whole macro", `${devices.clk_to_dout_ns} ns`], ["Shortest period, typical", `${devices.min_period_ns} ns`], ["Macro area", `${(m.area_um2 / 1e6).toFixed(4)} mm²`]],
      equations: ["C_BL = I_cell Δt / ΔV", "E_read = N_col C_BL ΔV V_DD + rest"], sources: [devices.source, cell.source, m.source, "SPICE deck: ngspice 47, described in vlsr/stack/steps/_memory_data.py", cacti.source, ...cites(ctx, "sram")] }; }
    const c = clocksOf(ctx), l = losses(ctx, gapOf(ctx), Number(o.run), Number(o.queue)), ns = (n: number) => `${n / 2} ns`;
    return { rows: [["Bank groups, banks per stack ID", "2, 16"], ["Stack IDs, 12 dice", String(ctx.all.cells.hbm4.stack_ids)], ["tRCD, tRP, tRAS", `${ns(c.nRCDRD)}, ${ns(c.nRP)}, ${ns(c.nRAS)}`], ["tFAW", ns(c.nFAW)], ["tRFC, tREFI", `${ns(c.nRFC)}, ${ns(c.nREFI)}`], ["Ramulator 2.1, this case", `${(100 * l.got).toFixed(1)}%`]],
      notes: ["tCCDL, tRFC and tREFI are the standard's as Ramulator transcribes them. tRCD, tRP, tRAS, tFAW and the read latency are Ramulator's own estimates of vendor values."],
      sources: [ctx.all.cells.hbm4.source, "JESD270-4A, Table 108, as transcribed in Ramulator 2.1, python/ramulator/dram/hbm4.py", "SPIRE-HBM, IEEE Computer Architecture Letters 25(2), 2026, doi.org/10.1109/LCA.2026.3705360: two groups per stack ID, tCCDR", "docs/results/engine_fixes.md, section 2", ctx.data.energy.source, ...cites(ctx, "hbm"), ...cites(ctx, "dram"), "Google Cloud documentation, TPU7x (Ironwood), docs.cloud.google.com/tpu/docs/tpu7x: 7,380 GB/s a chip"] };
  },
};
