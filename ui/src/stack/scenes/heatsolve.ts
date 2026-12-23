/**
 * Steady heat flow through a stack of layers, and the static droop of a power grid cell. No drawing here.
 *
 * Heat: finite volumes on a grid of columns that is fine under the package and coarse out to the sink's edge. Each cell trades
 * heat with its six neighbours through two half-cells in series; the top of the sink loses heat to the coolant; every other
 * face is insulated. The matrix is symmetric, solved by conjugate gradients with each vertical column solved exactly.
 */
export interface Region { x: number; y: number; w: number; h: number; k: number; /** watts */ p?: number }
export interface Layer { name: string; um: number; /** W/mK outside the regions, 0 for nothing there */ k: number; regions?: Region[]; /** watts over the whole of w x h */ p?: number; /** size in mm, centred */ w: number; h: number }
export interface HeatCase { layers: Layer[]; /** package outline in mm */ foot: [number, number]; ambient: number; /** K/W over the top layer */ rConv: number }
export interface HeatResult { nx: number; ny: number; nz: number; xs: number[]; ys: number[]; dx: number[]; dy: number[]; t: Float64Array; max: number[]; mean: number[]; watts: number; steps: number; layers: Layer[]; /** heat leaving over heat entering, minus 1 */ balance: number; inside: [number, number, number, number] }

function lines(inner: number, outer: number[], n: number) {
  const e = Array.from({ length: n + 1 }, (_, i) => -inner / 2 + (i * inner) / n); let at = inner / 2; const right: number[] = [];
  for (const o of [...new Set(outer)].map((x) => x / 2).filter((x) => x > inner / 2 + 1e-6).sort((a, b) => a - b)) { const m = Math.max(2, Math.min(7, Math.round((o - at) / ((2.2 * inner) / n)))); for (let i = 1; i <= m; i++) right.push(at + ((o - at) * i) / m); at = o; }
  return [...right.map((x) => -x).reverse(), ...e, ...right];
}
export function solveHeat(c: HeatCase, n = 40): HeatResult {
  const [W, H] = c.foot, short = Math.min(W, H), nX = Math.round((n * W) / short), nY = Math.round((n * H) / short), ex = lines(W, c.layers.map((l) => l.w), nX), ey = lines(H, c.layers.map((l) => l.h), nY), nx = ex.length - 1, ny = ey.length - 1, nz = c.layers.length, A = nx * ny, N = A * nz;
  const dx = ex.slice(1).map((v, i) => v - ex[i]), dy = ey.slice(1).map((v, i) => v - ey[i]), over = (a0: number, a1: number, b0: number, b1: number) => Math.max(0, Math.min(a1, b1) - Math.max(a0, b0)), k = new Float64Array(N), q = new Float64Array(N);
  c.layers.forEach((l, z) => { for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const cell = dx[i] * dy[j], own = (over(ex[i], ex[i + 1], -l.w / 2, l.w / 2) * over(ey[j], ey[j + 1], -l.h / 2, l.h / 2)) / cell; if (own < 0.5) continue; let left = 1, s = 0, p = ((l.p ?? 0) * cell * own) / (l.w * l.h);
    for (const r of l.regions ?? []) { const f = (over(ex[i], ex[i + 1], r.x, r.x + r.w) * over(ey[j], ey[j + 1], r.y, r.y + r.h)) / cell; if (f > 0) { s += f * r.k; left -= f; if (r.p) p += (r.p * f * cell) / (r.w * r.h); } }
    k[z * A + j * nx + i] = s + Math.max(0, left) * l.k; q[z * A + j * nx + i] = p; } });
  // conductances to the east, south and up, in W/K; lengths in mm and um become metres
  const gx = new Float64Array(N), gy = new Float64Array(N), gz = new Float64Array(N), d = new Float64Array(N), top = c.layers[nz - 1], join = (r: number) => (Number.isFinite(r) && r > 0 ? 1 / r : 0);
  for (let z = 0; z < nz; z++) { const t = c.layers[z].um * 1e-6, up = z + 1 < nz ? c.layers[z + 1].um * 1e-6 : 0; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const a = z * A + j * nx + i, ka = k[a]; if (!ka) continue; const area = dx[i] * dy[j] * 1e-6;
    if (i + 1 < nx && k[a + 1]) gx[a] = t * dy[j] * 1e-3 * join((dx[i] / 2 / ka + dx[i + 1] / 2 / k[a + 1]) * 1e-3);
    if (j + 1 < ny && k[a + nx]) gy[a] = t * dx[i] * 1e-3 * join((dy[j] / 2 / ka + dy[j + 1] / 2 / k[a + nx]) * 1e-3);
    if (z + 1 < nz) { if (k[a + A]) gz[a] = area * join(t / 2 / ka + up / 2 / k[a + A]); } else gz[a] = area * join(t / 2 / ka + c.rConv * top.w * top.h * 1e-6);
  } }
  for (let a = 0; a < N; a++) if (k[a]) { d[a] += gx[a] + gy[a] + gz[a]; if (gx[a]) d[a + 1] += gx[a]; if (gy[a]) d[a + nx] += gy[a]; if (a + A < N && gz[a]) d[a + A] += gz[a]; }
  for (let a = 0; a < N; a++) if (!d[a]) d[a] = 1;
  // neighbours by offset; conductances across a missing face are 0, and the padding keeps every index inside
  const P = A, px = new Float64Array(N + 2 * P), mul = (x: Float64Array, y: Float64Array) => { px.set(x, P); for (let a = 0; a < N; a++) y[a] = d[a] * x[a] - gx[a] * px[a + P + 1] - gw[a] * px[a + P - 1] - gy[a] * px[a + P + nx] - gn[a] * px[a + P - nx] - gu[a] * px[a + 2 * P] - gd[a] * px[a]; };
  const gw = new Float64Array(N), gn = new Float64Array(N), gu = new Float64Array(N), gd = new Float64Array(N); for (let a = 0; a < N; a++) { if (a) gw[a] = gx[a - 1]; if (a >= nx) gn[a] = gy[a - nx]; if (a >= A) gd[a] = gz[a - A]; if (a + A < N) gu[a] = gz[a]; }
  // each vertical column factored once (Thomas)
  const cp = new Float64Array(N), den = new Float64Array(N); for (let a = 0; a < A; a++) for (let z = 0; z < nz; z++) { const i = z * A + a, below = z ? -gz[i - A] : 0; den[i] = d[i] - (z ? below * cp[i - A] : 0); cp[i] = z + 1 < nz ? -gz[i] / den[i] : 0; }
  const inv = den.map((v) => 1 / v), pre = (r: Float64Array, y: Float64Array) => { for (let i = 0; i < A; i++) y[i] = r[i] * inv[i]; for (let i = A; i < N; i++) y[i] = (r[i] + gd[i] * y[i - A]) * inv[i]; for (let i = N - A - 1; i >= 0; i--) y[i] -= cp[i] * y[i + A]; };
  const x = new Float64Array(N), r = Float64Array.from(q), zz = new Float64Array(N), p = new Float64Array(N), Ap = new Float64Array(N); pre(r, zz); p.set(zz); let rz = 0, r0 = 0; for (let a = 0; a < N; a++) { rz += r[a] * zz[a]; r0 += r[a] * r[a]; } let steps = 0;
  for (; steps < 600 && r0 > 0; steps++) { mul(p, Ap); let pa = 0; for (let a = 0; a < N; a++) pa += p[a] * Ap[a]; const al = rz / pa; let rr = 0; for (let a = 0; a < N; a++) { x[a] += al * p[a]; r[a] -= al * Ap[a]; rr += r[a] * r[a]; } if (rr < 1e-15 * r0) break; pre(r, zz); let nw = 0; for (let a = 0; a < N; a++) nw += r[a] * zz[a]; const be = nw / rz; rz = nw; for (let a = 0; a < N; a++) p[a] = zz[a] + be * p[a]; }
  const max: number[] = [], mean: number[] = []; let out = 0, watts = 0; for (let a = 0; a < N; a++) { watts += q[a]; if (a >= N - A && k[a]) out += gz[a] * x[a]; x[a] = k[a] ? x[a] + c.ambient : NaN; }
  for (let z = 0; z < nz; z++) { let m = -Infinity, s = 0, w = 0; for (let a = 0; a < A; a++) if (k[z * A + a]) { const v = x[z * A + a], ar = dx[a % nx] * dy[Math.floor(a / nx)]; if (v > m) m = v; s += v * ar; w += ar; } max.push(m); mean.push(w ? s / w : NaN); }
  const i0 = ex.findIndex((v) => v >= -W / 2 - 1e-9), j0 = ey.findIndex((v) => v >= -H / 2 - 1e-9);
  return { nx, ny, nz, xs: dx.map((v, i) => ex[i] + v / 2), ys: dy.map((v, i) => ey[i] + v / 2), dx, dy, t: x, max, mean, watts, steps, layers: c.layers, balance: watts ? out / watts - 1 : 0, inside: [i0, i0 + nX, j0, j0 + nY] };
}
/** The exact answer when heat only flows up: watts x the sum of thickness / (k x area), counted from the middle of layer `from`. */
export function straightUp(c: HeatCase, from: number, watts: number) { let r = c.rConv; for (let z = from; z < c.layers.length; z++) { const l = c.layers[z]; r += ((l.um * 1e-6) / l.k / (l.w * l.h * 1e-6)) * (z === from ? 0.5 : 1); } return c.ambient + watts * r; }

// ------------------------------------------------------------------ packages
export interface Mats { [name: string]: number }
export interface Cooler { spreader_mm: number; spreader_um: number; sink_mm: number; sink_um: number; r: number; ambient: number }
const lid = (m: Mats, c: Cooler): Layer[] => [{ name: "Lid", um: c.spreader_um, k: m.copper, w: c.spreader_mm, h: c.spreader_mm }, { name: "Heat sink base", um: c.sink_um, k: m.copper, w: c.sink_mm, h: c.sink_mm }];
const BEOL = 7.1128, DEV = 2;
export type Bond = "side" | "micro" | "hybrid";
/** The two 10 mm, 50 W dies that data/packaging/link_physics.json solves with HotSpot. */
export function referencePair(m: Mats, c: Cooler, bond: Bond, bondUm: { micro: number; hybrid: number; bump: number }, bondK?: number, watts = 50): { c: HeatCase; hot: number[] } {
  const D = 10;
  if (bond === "side") { const w = 20.5, bulk = (775 - BEOL - DEV) / 2, at = (k: number, p?: number): Region[] => [{ x: -w / 2, y: -D / 2, w: D, h: D, k, p }, { x: w / 2 - D, y: -D / 2, w: D, h: D, k, p }], L = (name: string, um: number, k: number, p?: number): Layer => ({ name, um, k: m.mold_compound, regions: at(k, p), w, h: D });
    return { c: { foot: [w, D], ambient: c.ambient, rConv: c.r, layers: [{ name: "Interposer", um: 100, k: m.silicon, w, h: D }, { name: "Bumps", um: bondUm.bump, k: m.underfill, w, h: D }, L("Wiring", BEOL, m.beol), L("Transistors", DEV, m.silicon, watts), L("Silicon", bulk, m.silicon), L("Silicon", bulk, m.silicon), { name: "Thermal grease", um: 25, k: m.tim_grease, w, h: D }, ...lid(m, c)] }, hot: [3] }; }
  const L = (name: string, um: number, k: number, p?: number): Layer => ({ name, um, k, p, w: D, h: D }), b1 = (100 - BEOL - DEV) / 2, b2 = (775 - BEOL - DEV) / 2;
  return { c: { foot: [D, D], ambient: c.ambient, rConv: c.r, layers: [L("Silicon", b1, m.silicon), L("Silicon", b1, m.silicon), L("Transistors, lower die", DEV, m.silicon, watts), L("Wiring", BEOL, m.beol), bond === "micro" ? L("Microbumps", bondUm.micro, bondK ?? m.underfill) : L("Hybrid bond", bondUm.hybrid, bondK ?? m.hybrid_bond), L("Wiring", BEOL, m.beol), L("Transistors, upper die", DEV, m.silicon, watts), L("Silicon", b2, m.silicon), L("Silicon", b2, m.silicon), L("Thermal grease", 25, m.tim_grease), ...lid(m, c)] }, hot: [2, 6] };
}
/** This run's package. `blocks` are the logic die's, in mm from its centre, with watts. HBM outlines are 14.2 x 11 mm. */
export interface PackageIn { side: number; blocks: Array<{ x: number; y: number; w: number; h: number; p: number }>; rest: number; hbm: Array<{ x: number; y: number; w: number; h: number; p: number }>; stackedW: number; hbmOver: boolean }
export function packageCase(m: Mats, c: Cooler, kind: Bond, d: PackageIn, bondUm: { micro: number; hybrid: number; bump: number }, bondK?: number): { c: HeatCase; logic: number; memory: number; hbmLayer: number; shift: [number, number] } {
  const S = d.side, beside = kind !== "micro", all = beside ? [{ x: -S / 2, y: -S / 2, w: S, h: S }, ...d.hbm] : [{ x: -S / 2, y: -S / 2, w: S, h: S }], x0 = Math.min(...all.map((r) => r.x)), x1 = Math.max(...all.map((r) => r.x + r.w)), y0 = Math.min(...all.map((r) => r.y)), y1 = Math.max(...all.map((r) => r.y + r.h)), W = x1 - x0, H = y1 - y0, sx = -(x0 + x1) / 2, sy = -(y0 + y1) / 2, mv = <T extends { x: number; y: number }>(r: T): T => ({ ...r, x: r.x + sx, y: r.y + sy });
  const die = (k: number): Region => ({ ...mv({ x: -S / 2, y: -S / 2, w: S, h: S }), k }), hb = (k: number, um: number): Region[] => d.hbm.map((r) => ({ ...mv(r), k, p: (r.p * um) / 720 })), on = (r: Region[]): Region[] => r.filter((q) => q.w > 0);
  // the logic die: power sits in the 2 um transistor layer, block by block, with the rest spread evenly
  const blocks = (): Region[] => { const w = d.rest / (S * S); return d.blocks.map((b) => ({ ...mv(b), k: m.silicon, p: b.p + w * b.w * b.h })); };
  const L = (name: string, um: number, r: Region[], k = m.mold_compound): Layer => ({ name, um, k, regions: r, w: W, h: H }), full = (name: string, um: number, k: number): Layer => ({ name, um, k, w: W, h: H }), layers: Layer[] = []; let logic = 0, memory = -1, hbmLayer = -1;
  // silicon with the spread-out power fills the die where no block is placed
  const act = (r: Region[] = []): Layer => ({ name: "Transistors, logic die", um: DEV, k: m.mold_compound, regions: [...blocks(), ...gaps(), ...r], w: W, h: H, ...(beside ? {} : { k: m.silicon }) });
  const gaps = (): Region[] => { const w = d.rest / (S * S), G = 90, g = S / G, out: Region[] = []; for (let j = 0; j < G; j++) { let run = -1; for (let i = 0; i <= G; i++) { const x = -S / 2 + (i + 0.5) * g, y = -S / 2 + (j + 0.5) * g, free = i < G && !d.blocks.some((b) => x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h); if (free && run < 0) run = i; if (!free && run >= 0) { const r = { x: -S / 2 + run * g, y: -S / 2 + j * g, w: (i - run) * g, h: g }; out.push({ ...mv(r), k: m.silicon, p: w * r.w * r.h }); run = -1; } } } return out; };
  if (beside) {
    layers.push(full("Interposer", 100, m.silicon), full("Bumps", bondUm.bump, m.underfill));
    if (kind === "side") { const rest = 775 - BEOL - DEV; layers.push(L("Wiring", BEOL, [die(m.beol), ...hb(m.hbm_stack, BEOL)]), act(hb(m.hbm_stack, DEV))); logic = 3; hbmLayer = 4; for (const f of [0.5, 0.5]) layers.push(L("Silicon", rest * f, [die(m.silicon), ...hb(m.hbm_stack, 0)])); const spread = (720 - BEOL - DEV) / 2; for (const z of [4, 5]) layers[z].regions = [die(m.silicon), ...d.hbm.map((r) => ({ ...mv(r), k: m.hbm_stack, p: (r.p * spread) / 720 }))]; }
    else { const b1 = 100 - BEOL - DEV, b2 = (775 - 100 - bondUm.hybrid - BEOL - DEV) / 2, part = (um: number) => d.hbm.map((r) => ({ ...mv(r), k: m.hbm_stack, p: (r.p * um) / 775 }));
      layers.push(L("Silicon, logic die", b1, [die(m.silicon), ...part(b1)]), act(part(DEV)), L("Wiring", BEOL, [die(m.beol), ...part(BEOL)]), L("Hybrid bond", bondUm.hybrid, [die(bondK ?? m.hybrid_bond), ...part(bondUm.hybrid)]), L("Wiring", BEOL, [die(m.beol), ...part(BEOL)]), L("Transistors, SRAM die", DEV, [{ ...die(m.silicon), p: d.stackedW }, ...part(DEV)]), L("Silicon, SRAM die", b2, [die(m.silicon), ...part(b2)]), L("Silicon, SRAM die", b2, [die(m.silicon), ...part(b2)])); logic = 3; memory = 7; hbmLayer = 8; }
  } else {
    // HBM is drawn on the logic die; d.hbmOver false puts the logic die next to the lid instead
    const hbmL = (um: number): Layer => L("HBM stacks", um, on(d.hbm.map((r) => ({ ...mv(r), k: m.hbm_stack, p: (r.p * um) / 720 }))), m.silicon), bond = L("Microbumps", bondUm.micro, on(d.hbm.map((r) => ({ ...mv(r), k: bondK ?? m.underfill, p: 0 }))), m.silicon);
    if (d.hbmOver) { layers.push(full("Silicon, logic die", 100 - BEOL - DEV, m.silicon), act(), full("Wiring", BEOL, m.beol), bond, hbmL(240), hbmL(240), hbmL(240)); logic = 1; hbmLayer = 4; }
    else { const b = (775 - BEOL - DEV) / 2; layers.push(hbmL(240), hbmL(240), hbmL(240), bond, full("Wiring", BEOL, m.beol), act(), full("Silicon, logic die", b, m.silicon), full("Silicon, logic die", b, m.silicon)); logic = 5; hbmLayer = 1; }
  }
  layers.push(full("Thermal grease", 25, m.tim_grease), ...lid(m, c));
  return { c: { layers, foot: [W, H], ambient: c.ambient, rConv: c.r }, logic, memory, hbmLayer, shift: [sx, sy] };
}

// ------------------------------------------------------------------ supply
export interface Grid { rx: number; ry: number; landing: number; landingWidth: number }
export interface Pad { shape: "disk" | "square"; um: number; ohm: number }
/** Hand formula of silicon.links.cell_ir_drop_closed_form: volts lost by one net at the far corner of a square cell. */
export function droop(g: Grid, pad: Pad, cellUm: number, ampsPerUm2: number) {
  const s = Math.sqrt(g.ry / g.rx), [l1, l2] = [cellUm, cellUm * s].sort((a, b) => a - b), a = ((pad.shape === "disk" ? 0.5 : 0.5901704) * pad.um * (1 + s)) / 2, I = ampsPerUm2 * cellUm * cellUm;
  return (Math.sqrt(g.rx * g.ry) * I * Math.log(l1 / (2 * Math.PI * a))) / (2 * Math.PI) + (g.rx * ampsPerUm2 * l2 * l2) / 8;
}
/** VDD drop plus VSS rise with a pad of each net every n sites, and the widest n that keeps it in budget. */
export const collapse = (g: Grid, pad: Pad, pitch: number, n: number, j: number) => 2 * (droop(g, pad, n * pitch, j) + j * (n * pitch) ** 2 * pad.ohm);
export function padSpacing(g: Grid, pad: Pad, pitch: number, j: number, budget: number) { let n = 0; while (n < 400 && collapse(g, pad, pitch, n + 1 < 2 ? 2 : n + 1, j) <= budget) n++; return Math.max(n, 0); }
/** The same cell solved on a lattice, periodic, with the pad touching only the top stripes under it. Returns volts below the pad, row by row. */
export function droopMap(g: Grid, pad: Pad, cellUm: number, j: number, n = 48) {
  const ny0 = Math.max(n, Math.round(n * Math.min(4, Math.sqrt(g.ry / g.rx)))), nx = n, ny = ny0, hx = cellUm / nx, hy = cellUm / ny, gx = hy / hx / g.rx, gy = hx / hy / g.ry, N = nx * ny, fix = new Uint8Array(N), at = (i: number, m: number) => { const v = i > m / 2 ? i - m : i; return v; };
  let any = false; for (let b = 0; b < ny; b++) for (let a = 0; a < nx; a++) { const x = at(a, nx) * hx, y = at(b, ny) * hy, hit = pad.shape === "disk" ? x * x + y * y <= (pad.um / 2) ** 2 : Math.max(Math.abs(x), Math.abs(y)) <= pad.um / 2, line = Math.abs(((y + g.landing / 2) % g.landing + g.landing) % g.landing - g.landing / 2) <= Math.max(g.landingWidth, hy) / 2 + 1e-9; if (hit && line) { fix[b * nx + a] = 1; any = true; } } if (!any) fix[0] = 1;
  const q = j * hx * hy, x = new Float64Array(N), r = new Float64Array(N), p = new Float64Array(N), Ap = new Float64Array(N), D = 2 * (gx + gy), mul = (u: Float64Array, v: Float64Array) => { for (let b = 0; b < ny; b++) { const up = ((b + 1) % ny) * nx, dn = ((b + ny - 1) % ny) * nx, o = b * nx; for (let a = 0; a < nx; a++) { const i = o + a; v[i] = fix[i] ? 0 : D * u[i] - gx * (u[o + ((a + 1) % nx)] + u[o + ((a + nx - 1) % nx)]) - gy * (u[up + a] + u[dn + a]); } } };
  let rr = 0; for (let i = 0; i < N; i++) if (!fix[i]) { r[i] = p[i] = q; rr += q * q; } const r0 = rr; for (let s = 0; s < 4000 && rr > 1e-16 * r0; s++) { mul(p, Ap); let pa = 0; for (let i = 0; i < N; i++) pa += p[i] * Ap[i]; const al = rr / pa; let nw = 0; for (let i = 0; i < N; i++) { x[i] += al * p[i]; r[i] -= al * Ap[i]; nw += r[i] * r[i]; } const be = nw / rr; rr = nw; for (let i = 0; i < N; i++) p[i] = r[i] + be * p[i]; }
  let max = 0; for (const v of x) if (v > max) max = v; return { nx, ny, v: x, max };
}
