import type { Ctx } from "../types";
import type { Buffer, Flow } from "./arraysim";

/** The array as the chip file and the last run describe it. */
export function chip(ctx: Ctx) {
  const got = ctx.get<unknown>("compute.arrays.shape", [64, 64]), shape = (Array.isArray(got) && got.length === 2 ? got.map(Number) : [64, 64]) as [number, number], count = Number(ctx.get("compute.arrays.count", 8)) || 8;
  const flow: Flow = ctx.get<string>("compute.arrays.dataflow", "") === "output_stationary" ? "output_stationary" : "weight_stationary", fold = ctx.get<string>("compute.arrays.fold", "pipelined");
  const said = ctx.get<string>("compute.arrays.weight_load.buffer", ""), buffer: Buffer = said === "double" || said === "single" ? said : fold === "none" ? "single" : fold === "double_buffered" ? "double" : "pipelined";
  const load = Math.min(shape[0], Number(ctx.get("compute.arrays.weight_load.rows_per_cycle", 1)) || 1), run = ctx.run, mxu = run?.compute.find((c) => c.unit === "mxu");
  const hz = mxu?.peak_flops_per_s ? mxu.peak_flops_per_s / (2 * shape[0] * shape[1] * count) : null, bw = (name: string) => { const b = run?.boundaries.find((x) => x.name === name)?.bandwidth_bytes_per_s; return b && hz ? b / hz / count : Infinity; };
  return { shape, count, flow, buffer, load, hz, bus: bw("logic_controller_to_bank"), sums: bw("local") };
}
