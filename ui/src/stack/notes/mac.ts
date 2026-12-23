import type { Ctx, Note } from "../types";
import { needed } from "../scenes/macBits";
import { nodeOf, share } from "../sheets/mac";
import { s3 } from "../sheets/circuitkit";

const run = (f: (x: NonNullable<ReturnType<typeof share>>, ctx: Ctx) => string) => (ctx: Ctx) => { const x = share(ctx); return x ? f(x, ctx) : null; };

export const note: Note = {
  equations: [
    { eq: "W = floor(log2(R · 127 · 127)) + 2", value: (ctx) => { const s = ctx.get<unknown>("compute.arrays.shape", [64, 64]), r = Array.isArray(s) ? Number(s[0]) : 64; return `${needed("int8", r)} bits for ${r} rows, against 32 built`; } },
    { eq: "E_int8 = zero-delay energy + 0.42 · (gate-level − zero-delay)", value: run((x, ctx) => (nodeOf(ctx) === "45" ? `1.14 + 0.42 × 1.42 = ${s3(x.e8)} pJ` : `${s3(x.e8)} pJ, scaled`)) },
    { eq: "E per token = (N_int8 · E_int8 + N_bf16 · E_bf16) / users", value: run((x) => `(${s3(x.i8 / 1e9)} G × ${s3(x.e8)} + ${s3(x.b16 / 1e9)} G × ${s3(x.e16)}) pJ / ${x.tokens} = ${s3(((x.j8 + x.j16) * 1e3) / x.tokens)} mJ`) },
    { eq: "BF16 share of multiply-add energy", value: run((x) => `${((100 * x.j16) / (x.j8 + x.j16)).toFixed(0)}% from ${((100 * x.b16) / (x.i8 + x.b16)).toFixed(0)}% of the multiply-adds`) },
  ],
  sweeps: [
    { change: "Sum register of 21 bits in the drawn cell", set: { format: "int8", width: { int8: 21, int4: 17, fp4: 14, fp8: 43 } } },
    { change: "MXFP4 weights and activations", set: { format: "mxfp4" } },
    { change: "Glitch energy as gate-level simulation gives it, not SPICE's 42%", edit: [["accuracy.array_glitches", "counted"]] },
    { change: "BF16 weights and activations", set: { format: "bf16" } },
  ],
};
