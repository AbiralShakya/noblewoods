import type { Ctx, Note } from "../types";
import { needed } from "../scenes/macBits";
import { nodeOf, share } from "../sheets/mac";
import { s3 } from "../sheets/circuitkit";

const run = (f: (x: NonNullable<ReturnType<typeof share>>, ctx: Ctx) => string) => (ctx: Ctx) => { const x = share(ctx); return x ? f(x, ctx) : null; };

export const note: Note = {
  limit: "The accumulation separates the formats, not the product. INT8 and BF16 both multiply 8-bit significands, 311 µm² of gates as drawn. The INT8 cell adds a 32-bit integer sum, 281 µm² of adder and register, and is 1,026 µm² routed. The BF16 cell aligns, adds and rounds an FP32 sum and is 10,169 µm².",
  equations: [
    { eq: "W = floor(log2(R · 127 · 127)) + 2", value: (ctx) => { const s = ctx.get<unknown>("compute.arrays.shape", [64, 64]), r = Array.isArray(s) ? Number(s[0]) : 64; return `${needed("int8", r)} bits for ${r} rows, against 32 built`; } },
    { eq: "E_int8 = zero-delay energy + 0.42 · (gate-level − zero-delay)", value: run((x, ctx) => (nodeOf(ctx) === "45" ? `1.14 + 0.42 × 1.42 = ${s3(x.e8)} pJ` : `${s3(x.e8)} pJ, scaled`)) },
    { eq: "E per token = (N_int8 · E_int8 + N_bf16 · E_bf16) / users", value: run((x) => `(${s3(x.i8 / 1e9)} G × ${s3(x.e8)} + ${s3(x.b16 / 1e9)} G × ${s3(x.e16)}) pJ / ${x.tokens} = ${s3(((x.j8 + x.j16) * 1e3) / x.tokens)} mJ`) },
    { eq: "BF16 share of multiply-add energy", value: run((x) => `${((100 * x.j16) / (x.j8 + x.j16)).toFixed(0)}% from ${((100 * x.b16) / (x.i8 + x.b16)).toFixed(0)}% of the multiply-adds`) },
  ],
  consequence: "Build the INT8 sum at its exact width. At 21 bits in the mesh and 27 in SRAM the results are bit-identical, one 64 × 64 mesh shrinks from 11.4 to 8.8 mm², and speed rises 6.8% because the partial sums that hold the arrays back are narrower. Then attack BF16 attention, which costs as much multiply-add energy as every INT8 product together.",
  sweeps: [
    { change: "Sum register of 21 bits in the drawn cell", set: { format: "int8", width: { int8: 21, int4: 17, fp4: 14, fp8: 43 } }, result: "Whole chip with exact sums, vlsr.number_formats: 246.5 tok/s (+6.8%), 270.2 mJ per token (−5.9%)" },
    { change: "MXFP4 weights and activations", set: { format: "mxfp4" }, result: "Whole chip, analytic mapper: 170.8 tok/s against 167.1 (+2.2%), 264.1 mJ against 289.0 (−8.6%). The mesh is 4.9 mm² in place of 11.4." },
    { change: "Glitch energy as gate-level simulation gives it, not SPICE's 42%", edit: [["accuracy.array_glitches", "counted"]], result: "298.7 mJ per token (+4.0%), 230.7 tok/s unchanged" },
    { change: "BF16 weights and activations", set: { format: "bf16" }, result: "Whole chip, analytic mapper: 130.4 tok/s (−22%), 455.8 mJ per token (+58%)" },
  ],
  open: "Our BF16 cell takes 3.7 times the energy of a published FP16 multiply and FP32 add scaled to 1.1 V, and pipeline registers do not account for that. If the published figure held here, the step would use about 9.7 mJ per token less, 3%. BF16 glitches borrow the FP8 cell's ratio, 0.90 of the zero-delay energy, and were not measured.",
};
