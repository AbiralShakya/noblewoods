/** One multiply-add, gate by gate. Every bit drawn comes from here, and the last row is checked against plain arithmetic.
 *  Integers use Baugh-Wooley or radix-4 Booth partial products, a carry-save tree of full adders, a carry chain, then the running-sum adder.
 *  FP4 and FP8 multiply significands, shift by the exponents and add exactly in fixed point, as physical/openroad/number_formats/format_mesh.v does. */
export type Format = "int8" | "int4" | "fp4" | "fp8" | "bf16";
export type Kind = "reg" | "and" | "one" | "fa" | "ha" | "mux" | "xor" | "in";
export interface Cell { col: number; v: number; carry?: number; kind: Kind }
export interface Row { part: string; cells: Cell[] }
export interface Term { name: string; bits: string; col: number }
export interface Mac { rows: Row[]; terms: Term[]; product: number; sum: bigint; exact: bigint; ok: boolean; overflow: boolean; a: number; w: number; before: number; after: number; count: Record<Kind, number>; levels: number; width: number }

export const FORMATS: Record<Format, { name: string; a: number; w: number; unit: number; top: [number, number] }> = {
  int8: { name: "INT8 × INT8", a: 8, w: 8, unit: 1, top: [127, 127] },
  int4: { name: "INT4 weight × INT8", a: 8, w: 4, unit: 1, top: [127, 7] },
  fp4: { name: "FP4 × FP4 (E2M1)", a: 4, w: 4, unit: 0.25, top: [12, 12] },
  fp8: { name: "FP8 × FP8 (E4M3)", a: 8, w: 8, unit: 2 ** -18, top: [448 * 512, 448 * 512] },
  bf16: { name: "BF16 × BF16, FP32 sum", a: 16, w: 16, unit: 0, top: [0, 0] },
};
/** W = floor(log2(K A B)) + 2: two's complement bits that no sum of K products can overflow. */
export const needed = (f: Format, k: number): number => Math.floor(Math.log2(k * FORMATS[f].top[0] * FORMATS[f].top[1])) + 2;

const bit = (x: bigint | number, i: number): number => Number((BigInt(x) >> BigInt(i)) & 1n);
const wrap = (x: bigint, w: number): bigint => BigInt.asIntN(w, x);
const str = (x: bigint | number, w: number): string => Array.from({ length: w }, (_, i) => bit(x, w - 1 - i)).join("");
/** The values an 8-bit or 4-bit float can hold, in order, without zero's second sign. */
export const floats = (f: "fp4" | "fp8"): Array<{ v: number; code: number }> => LISTS[f];
function list(f: "fp4" | "fp8"): Array<{ v: number; code: number }> {
  const out: Array<{ v: number; code: number }> = [], n = f === "fp4" ? 8 : 127, m = f === "fp4" ? 1 : 3, bias = f === "fp4" ? 1 : 7;
  for (let c = 0; c < n; c++) { const e = c >> m, s = c & ((1 << m) - 1), v = (e ? (1 << m) + s : s) * 2 ** (Math.max(e, 1) - bias - m); out.push({ v, code: c }); if (c) out.push({ v: -v, code: c | (n === 8 ? 8 : 128) }); }
  return out.sort((x, y) => x.v - y.v);
}
const LISTS = { fp4: list("fp4"), fp8: list("fp8") };
export const toBf16 = (x: number): number => { const f = new Float32Array([x]), u = new Uint32Array(f.buffer)[0]; let h = u >>> 16; const low = u & 0xffff; if (low > 0x8000 || (low === 0x8000 && h & 1)) h++; return h & 0xffff; };
const fromF32 = (u: number): number => new Float32Array(new Uint32Array([u >>> 0]).buffer)[0];
const f32 = (x: number): number => new Uint32Array(new Float32Array([x]).buffer)[0];

/** Carry-save reduction to two rows, then a carry chain. Returns the sum's bits. */
function tree(cols: number[][], width: number, rows: Row[], count: Record<Kind, number>): { bits: number[]; levels: number } {
  let c = cols, levels = 0;
  while (Math.max(...c.map((x) => x.length)) > 2) {
    const next: number[][] = Array.from({ length: width }, () => []), deck: Cell[][] = [];
    c.forEach((bits, i) => { let j = 0; for (; j + 2 < bits.length; j += 3) { const t = bits[j] + bits[j + 1] + bits[j + 2]; next[i].push(t & 1); if (i + 1 < width) next[i + 1].push(t >> 1); (deck[j / 3] ??= []).push({ col: i, v: t & 1, carry: t >> 1, kind: "fa" }); count.fa++; } for (; j < bits.length; j++) next[i].push(bits[j]); });
    deck.forEach((cells) => rows.push({ part: "tree", cells })); c = next; levels++;
  }
  const out: number[] = [], chain: Cell[] = []; let carry = 0;
  for (let i = 0; i < width; i++) { const n = c[i].length + (carry || chain.length ? 1 : 0), t = c[i].reduce((x, y) => x + y, 0) + carry; out.push(t & 1); carry = t >> 1; if (n > 1) { const kind: Kind = n > 2 ? "fa" : "ha"; chain.push({ col: i, v: t & 1, carry, kind }); count[kind]++; } }
  rows.push({ part: "carry", cells: chain }); return { bits: out, levels };
}
/** Rows of bits for a times w. Codes are the raw register bits. */
export function mac(f: Format, aCode: number, wCode: number, sum: bigint | number, width: number, booth = false): Mac {
  const F = FORMATS[f], rows: Row[] = [], terms: Term[] = [], count: Record<Kind, number> = { reg: 0, and: 0, one: 0, fa: 0, ha: 0, mux: 0, xor: 0, in: 0 };
  const cells = (x: bigint | number, n: number, kind: Kind, at = 0): Cell[] => { count[kind] += n; return Array.from({ length: n }, (_, i) => ({ col: at + i, v: bit(x, i), kind })); };
  if (f === "bf16") return bf16(aCode, wCode, Number(sum), rows, terms, count, tree);
  const before = BigInt(sum);
  // registers of one cell of the array: activation, the weight in use, the next weight, the weight passing through, and control
  rows.push({ part: "a", cells: cells(aCode, F.a, "reg") }, { part: "w", cells: cells(wCode, F.w, "reg") });
  const signed = f === "int8" || f === "int4", sa = Number(wrap(BigInt(aCode), F.a)), sw = Number(wrap(BigInt(wCode), F.w));
  let A = F.a, B = F.w, x = aCode, y = wCode, neg = 0, shift = 0;
  if (!signed) {
    neg = (aCode >> (F.a - 1)) ^ (wCode >> (F.w - 1));
    if (f === "fp4") { const mag = (c: number) => { const e = (c >> 1) & 3; return e ? (2 + (c & 1)) << (e - 1) : c & 1; }; x = mag(aCode); y = mag(wCode); }
    else { const e = (c: number) => (c >> 3) & 15, sig = (c: number) => (e(c) ? 8 : 0) + (c & 7); x = sig(aCode); y = sig(wCode); shift = Math.max(e(aCode), 1) + Math.max(e(wCode), 1) - 2; }
    A = B = 4; rows.push({ part: "decode", cells: [...cells(x, 4, "xor"), ...cells(y, 4, "xor", 5)] });
  }
  const P = A + B, cols: number[][] = Array.from({ length: P }, () => []), put = (row: Cell[]) => { rows.push({ part: "partial", cells: row }); for (const c of row) cols[c.col].push(c.v); };
  terms.push({ name: signed ? "a" : "a, magnitude", bits: str(x, A), col: 0 }, { name: signed ? "w" : "w, magnitude", bits: str(y, B), col: 0 });
  if (booth && signed) {
    let fix = 0n, late: Cell[] = [];
    for (let j = 0; j < B; j += 2) {
      const d = -2 * bit(y, j + 1) + bit(y, j) + (j ? bit(y, j - 1) : 0), minus = d < 0 ? 1 : 0, m = BigInt(Math.abs(d) * sa), v = minus ? ~m : m, row: Cell[] = [];
      for (let i = 0; i <= A && j + i < P; i++) row.push({ col: j + i, v: i === A ? 1 - bit(v, i) : bit(v, i), kind: "mux" });
      count.mux += row.length; terms.push({ name: `${d < 0 ? "−" : "+"}${Math.abs(d)} × a`, bits: row.map((c) => c.v).reverse().join(""), col: j });
      put([...row, ...late]); late = [{ col: j, v: minus, kind: "one" }]; fix -= 1n << BigInt(A + j);
    }
    const ones: Cell[] = late; for (let i = 0; i < P; i++) if (bit(BigInt.asUintN(P, fix), i)) ones.push({ col: i, v: 1, kind: "one" }); put(ones);
  } else {
    for (let j = 0; j < B; j++) { const row: Cell[] = []; for (let i = 0; i < A; i++) { const t = bit(x, i) & bit(y, j); row.push({ col: i + j, v: signed && (i === A - 1) !== (j === B - 1) ? 1 - t : t, kind: "and" }); } count.and += A; put(row); terms.push({ name: `a × bit ${j}`, bits: row.map((c) => c.v).reverse().join(""), col: j }); }
    if (signed) { let fix = (1n << BigInt(A - 1)) + (1n << BigInt(B - 1)) + (1n << BigInt(P - 1)); fix = BigInt.asUintN(P, fix); const ones: Cell[] = []; for (let i = 0; i < P; i++) if (bit(fix, i)) ones.push({ col: i, v: 1, kind: "one" }); put(ones); terms.push({ name: "sign constant", bits: str(fix, P), col: 0 }); }
  }
  const { bits, levels } = tree(cols, P, rows, count); let p = bits.reduce((s, b, i) => s + (BigInt(b) << BigInt(i)), 0n); if (signed) p = wrap(p, P);
  terms.push({ name: "product", bits: str(p, P), col: 0 });
  if (f === "fp8") { let v = p; for (let k = 0; k < 5; k++) { if ((shift >> k) & 1) v <<= BigInt(1 << k); rows.push({ part: "shift", cells: cells(v, Math.min(36, 8 + 2 ** (k + 1) - 1), "mux") }); } p = v; terms.push({ name: `shifted by ${shift}`, bits: str(p, 36), col: 0 }); }
  if (!signed) { rows.push({ part: "sign", cells: cells(neg ? ~p : p, Math.min(width, f === "fp8" ? 36 : 8), "xor") }); }
  // the running-sum adder: sign-extended addend plus the sum from the cell above, wrapped to the register
  const addend = neg ? ~p : p, chain: Cell[] = []; let carry = neg, s = 0n; rows.push({ part: "before", cells: cells(before, width, "in") });
  for (let i = 0; i < width; i++) { const t = bit(addend, i) + bit(before, i) + carry; if (t & 1) s |= 1n << BigInt(i); carry = t >> 1; chain.push({ col: i, v: t & 1, carry, kind: "fa" }); } count.fa += width;
  s = wrap(s, width); rows.push({ part: "add", cells: chain }, { part: "sum", cells: cells(s, width, "reg") });
  terms.push({ name: "sum before", bits: str(before, width), col: 0 }, { name: "sum after", bits: str(s, width), col: 0 });
  const real = (c: number, n: number) => (signed ? (n === F.a && c === aCode ? sa : sw) : (floats(f as "fp4" | "fp8").find((q) => q.code === c)?.v ?? 0)), va = signed ? sa : real(aCode, F.a), vw = signed ? sw : real(wCode, F.w);
  const exact = before + BigInt(Math.round((va * vw) / F.unit));
  return { rows, terms, product: va * vw, sum: s, exact, ok: wrap(exact, width) === s, overflow: exact !== wrap(exact, width), a: va, w: vw, before: Number(before) * F.unit, after: Number(s) * F.unit, count, levels, width };
}
/** BF16 product added to an FP32 sum: significands multiplied gate by gate, then aligned, added and rounded, shown as rows of bits. */
function bf16(a: number, w: number, before: number, rows: Row[], terms: Term[], count: Record<Kind, number>, reduce: typeof tree): Mac {
  const cells = (x: bigint | number, n: number, kind: Kind, at = 0): Cell[] => { count[kind] += n; return Array.from({ length: n }, (_, i) => ({ col: at + i, v: bit(x, i), kind })); };
  rows.push({ part: "a", cells: cells(a, 16, "reg") }, { part: "w", cells: cells(w, 16, "reg") });
  const e = (c: number) => (c >> 7) & 255, sig = (c: number) => (e(c) ? 128 : 0) + (c & 127), x = sig(a), y = sig(w), va = fromF32(a << 16), vw = fromF32(w << 16), exp = e(a) + e(w) - 127;
  terms.push({ name: "a, significand", bits: str(x, 8), col: 0 }, { name: "w, significand", bits: str(y, 8), col: 0 });
  const cols: number[][] = Array.from({ length: 16 }, () => []);
  for (let j = 0; j < 8; j++) { const row: Cell[] = []; for (let i = 0; i < 8; i++) { const v = bit(x, i) & bit(y, j); row.push({ col: i + j, v, kind: "and" }); cols[i + j].push(v); } count.and += 8; rows.push({ part: "partial", cells: row }); terms.push({ name: `a × bit ${j}`, bits: row.map((c) => c.v).reverse().join(""), col: j }); }
  const { bits, levels } = reduce(cols, 16, rows, count), p = bits.reduce((s, b, i) => s + (BigInt(b) << BigInt(i)), 0n);
  rows.push({ part: "exponent", cells: cells(Math.max(0, exp), 8, "fa", 20) });                              // the exponents' own adder, beside the carry chain
  terms.push({ name: "product", bits: str(p, 16), col: 0 });
  // align on the larger exponent, in a field of 28 bits: 24 of significand, one of overflow, three below
  const sb = f32(before), eb = (sb >>> 23) & 255, mb = BigInt((sb & 0x7fffff) | (eb ? 0x800000 : 0)), pe = exp - 127 - 14, se = Math.max(eb, 1) - 150, msb = Math.max(p ? pe + 15 : -999, mb ? se + 23 : -999), low = msb - 26;
  const at = (v: bigint, ex: number) => { const d = ex - low; return d >= 0 ? v << BigInt(d) : v >> BigInt(-d); }, pa = msb < -900 ? 0n : at(p, pe), ma = msb < -900 ? 0n : at(mb, se), np = (a >> 15) ^ (w >> 15), ns = sb >>> 31, raw = (np ? -pa : pa) + (ns ? -ma : ma), mag = raw < 0n ? -raw : raw;
  rows.push({ part: "shift", cells: cells(pa, 28, "mux") }, { part: "before", cells: cells(ma, 28, "in") }, { part: "add", cells: cells(mag, 28, "fa") });
  const after = Math.fround(va * vw + before), r = f32(after); rows.push({ part: "sum", cells: cells(r, 32, "reg") });
  terms.push({ name: "product, aligned", bits: str(pa, 28), col: 0 }, { name: "sum before, aligned", bits: str(ma, 28), col: 0 }, { name: np === ns ? "added" : "subtracted", bits: str(mag, 28), col: 0 }, { name: "sum after, FP32", bits: str(r, 32), col: 0 });
  const field = Number(mag) * 2 ** low, ok = Math.abs(field - Math.abs(after)) <= 2 ** (low + 3) * 1.01 && Number(p) * 2 ** pe === Math.abs(va * vw);
  return { rows, terms, product: va * vw, sum: BigInt(r), exact: BigInt(r), ok, overflow: false, a: va, w: vw, before, after, count, levels, width: 32 };
}
