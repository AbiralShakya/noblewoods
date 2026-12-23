// @ts-nocheck
import { THREE, C, mat, copper, box, many } from "../stage";
import { at, groupsOf } from "./dram";
import { aside } from "./hierarchy";
const LIT = 0xf2a63b, OPEN = 0x4f82dc, IDLE = 0xaab4c3, color = (h) => new THREE.Color(h);
/** Coloured boxes in one draw call. set(i, hex) repaints one; flush() sends the changes. */
function tiles(w, h, d, pts, hex, info) {
  const im = new THREE.InstancedMesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshStandardMaterial({ metalness: .15, roughness: .55 }), pts.length), M = new THREE.Matrix4(), k = color(hex);
  pts.forEach((p, i) => { im.setMatrixAt(i, M.makeTranslation(...p)); im.setColorAt(i, k); }); im.receiveShadow = true; im.castShadow = pts.length < 3000; if (info) im.userData.info = info;
  const cache = new Map(); im.userData.set = (i, x) => { let q = cache.get(x); if (!q) cache.set(x, q = color(x)); im.setColorAt(i, q); im.userData.dirty = true; }; im.userData.flush = () => { if (im.userData.dirty) { im.instanceColor.needsUpdate = true; im.userData.dirty = false; } }; return im;
}
const spread = (lift) => .1 + lift * 1.5;
/** Where each of the three drawings is seen from. Switching between them flies there. */
export function camera(view, o) {
  if (view === "sram") return aside({ target: [-10, 4, 4], dist: 690, az: 8, el: 50, span: 200, floor: -10 }, .04, .16);
  if (view === "dram") return aside({ target: [0, 1, 4], dist: 122, az: 8, el: 48, span: 40 }, .02, .26);
  const h = .5 + 12 * (.22 + spread(o.lift)); return aside({ target: [0, h * .45, 0], dist: 38 + h * 2.2, az: 30, el: 27, span: 14 + h * .5 }, .16, .18);
}
const mixHex = (a, b, t) => color(a).lerp(color(b), Math.max(0, Math.min(1, t))).getHex();
function movers(n, r) { const im = new THREE.InstancedMesh(new THREE.BoxGeometry(r * 2, r * 2, r * 2), mat(C.light, { glow: 1.2 }), n), M = new THREE.Matrix4(), Z = new THREE.Matrix4().makeScale(0, 0, 0); im.frustumCulled = false; im.raycast = () => {}; const clear = () => { for (let i = 0; i < n; i++) im.setMatrixAt(i, Z); im.instanceMatrix.needsUpdate = true; }; clear(); return { im, put(i, p) { im.setMatrixAt(i, p ? M.makeTranslation(...p) : Z); im.instanceMatrix.needsUpdate = true; }, clear }; }
function along(pts, f) { const len = pts.slice(1).map((p, i) => Math.hypot(...p.map((v, k) => v - pts[i][k]))), sum = len.reduce((a, b) => a + b, 0); let d = f * sum; for (let i = 0; i < len.length; i++) { if (d <= len[i] || i === len.length - 1) { const u = len[i] ? Math.min(1, d / len[i]) : 1; return pts[i].map((v, k) => v + (pts[i + 1][k] - v) * u); } d -= len[i]; } }

/** The bit cell from its layout, and the 128 by 256 array it repeats in. Units: the cell is 100 per micrometre, the array 0.5 per micrometre. */
export function buildSram(d, o, clock) {
  const g = new THREE.Group(), S = 100, cell = d.cell, L = [], cw = cell.width_um * S, ch = cell.height_um * S, X0 = -118, Z0 = 36, colors = { active: 0x7fae8f, poly: 0xc75f58, contact: 0x8f98a5, metal1: 0x5b8fd8, via1: 0x8f98a5, metal2: 0xc67a42 };
  g.add(box(cw * 1.35, 4, ch * 1.15, mat(C.silicon, { metal: .3 }), X0, -9, Z0, { title: "Silicon", rows: [["Cell", `${cell.width_um} × ${cell.height_um} µm`]] }));
  const names = { active: ["Transistor channels and contacts", "active"], poly: ["Gates", "poly"], contact: ["Contacts", "contact"], metal1: ["Metal 1", "supply and cross-coupling"], via1: ["Via 1", "metal 1 to metal 2"], metal2: ["Metal 2", "bit lines"] }, wordMat = new THREE.MeshStandardMaterial({ color: colors.metal1, metalness: .5, roughness: .35 }), bitMat = [0, 1].map(() => new THREE.MeshStandardMaterial({ color: colors.metal2, metalness: .6, roughness: .35 }));
  for (const [layer, x0, y0, x1, y1] of cell.shapes) {
    const [z, t] = cell.layers[layer], w = (x1 - x0) * S, h = (y1 - y0) * S, isWord = layer === "metal1" && Math.abs((y0 + y1) / 2 - .16) < .04 && x1 - x0 > .8, isBit = layer === "metal2" && y1 - y0 > 1.2 && x0 > .1 && x1 < .6, strap = layer === "metal2" && !isBit && y1 - y0 > 1.2, side = (x0 + x1) / 2 < cell.width_um / 2 ? 0 : 1;
    g.add(box(w, Math.max(.6, t * S), h, isWord ? wordMat : isBit ? bitMat[side] : mat(strap ? 0x9aa3b0 : colors[layer], { metal: layer.startsWith("metal") ? .5 : .1, rough: .4, alpha: layer === "metal2" || layer === "metal1" ? .93 : 1 }), X0 + ((x0 + x1) / 2 - cell.width_um / 2) * S, z * S * (1 + o.lift * 2), Z0 - ((y0 + y1) / 2 - cell.height_um / 2) * S, { title: names[layer][0], rows: [["Layer", strap ? "line shared at the cell's edge" : isWord ? "word line" : names[layer][1]], ["Thickness", `${(t * 1000).toFixed(0)} nm${layer === "poly" ? " (assumed)" : ""}`]] }));
  }
  const up = (z) => z * S * (1 + o.lift * 2);
  L.push({ title: "6T bit cell", sub: `${cell.width_um} × ${cell.height_um} µm, from its layout`, at: [X0 + cw * .5, up(.5), Z0 - ch * .4], dx: 24, dy: -40 }, { title: "Word line", sub: "metal 1, one per row", at: [X0 - cw * .5, up(.42), Z0 + ch / 2 - 16], dx: -30, dy: 70 }, { title: "Bit line pair", sub: "metal 2, shared by 128 rows", at: [X0 - cw * .24, up(.75), Z0 + ch * .5], dx: -40, dy: -60 });
  // the array, to one scale of its own
  const m = d.macro, k = .92, px = cell.width_um * k, pz = cell.height_um * k, W = m.columns * px, D = m.rows * pz, side = Math.sqrt(m.area_um2) * k, AX = 78, pts = []; for (let r = 0; r < m.rows; r++) for (let c = 0; c < m.columns; c++) pts.push([AX + (c - (m.columns - 1) / 2) * px, 1.4, (r - (m.rows - 1) / 2) * pz - 8]);
  g.add(box(side, 2, side, mat(C.silicon, { metal: .3 }), AX - 4, -2, 0, { title: "4 KiB macro", rows: [["Area", `${m.area_um2.toFixed(0)} µm²`], ["Cells", `${m.rows} rows × ${m.columns} columns`], ["Cells' share of area", `${(100 * m.rows * m.columns * cell.width_um * cell.height_um / m.area_um2).toFixed(0)}%`]] }));
  const cells = tiles(px * .82, 1.2, pz * .82, pts, C.sram, { title: "Array of bit cells", rows: [["Rows × columns", "128 × 256"], ["Word", "64 bits, one column in four"]] }); cells.castShadow = false; g.add(cells);
  const dec = box(6, 3, D, mat(C.vector), AX - W / 2 - 6, 0, -8, { title: "Row decoder and word line drivers", rows: [["Position and size", "ours, not from the layout"]] }), amps = []; for (let i = 0; i < 64; i++) amps.push([AX + (i * 4 + 1.5 - (m.columns - 1) / 2) * px, 1.8, D / 2 - 8 + 6]);
  const sa = tiles(px * 3.2, 3, 7, amps, C.ctrl, { title: "Sense amplifiers", rows: [["Count", "64, one per bit of the word"], ["Columns each", "4, chosen by a multiplexer"], ["Position and size", "ours, not from the layout"]] }); g.add(dec, sa);
  L.push({ title: "4 KiB array", sub: "128 rows × 256 columns", at: [AX + W * .3, 2.5, -D / 2], dx: 0, dy: -60 }, { title: "Sense amplifiers", sub: "64, one per bit read", at: [AX - W * .4, 4, D / 2], dx: -40, dy: 60 }, { title: "Decoder", sub: "drives one word line", at: [AX - W / 2 - 6, 3, D * .1], dx: -30, dy: 40 });
  const row = 40, base = row * m.columns; let lastWord = -1;
  const tick = (dt) => {
    clock.t = (clock.t + dt * o.rate) % 1.2; const i = Math.min(d.wave.length - 1, Math.floor(clock.t / .01)), [, wl, bl, br, , , , en] = d.wave[i];
    wordMat.color.setHex(mixHex(colors.metal1, LIT, wl)); bitMat[0].color.setHex(mixHex(0x5f4a3c, colors.metal2, bl)); bitMat[1].color.setHex(mixHex(0x5f4a3c, colors.metal2, br));
    const key = Math.round(wl * 12) * 100 + Math.round(bl * 12) + (en > .5 ? 5000 : 0); if (key !== lastWord) { lastWord = key; for (let c = 0; c < m.columns; c++) cells.userData.set(base + c, mixHex(C.sram, c % 4 === 1 ? LIT : 0xe2c48c, wl)); for (let j = 0; j < 64; j++) sa.userData.set(j, en > .5 ? LIT : C.ctrl); cells.userData.flush(); sa.userData.flush(); }
    clock.paint?.();
  };
  return { group: g, labels: L, tick, view: camera("sram", o) };
}

/** How far a bank is through its row cycle, kept as the clock passes each command. */
function replay(s, t, banks, clock, on) {
  let i = 0, was = -1; const bank = Array.from({ length: banks }, () => ({ open: -1, close: -1e9, read: [] })); let ref = -1e9;
  return (now) => {
    if (now < was || was < 0) { i = at(s.commands, now - 700); bank.forEach((b) => { b.open = -1; b.close = -1e9; b.read = []; }); ref = -1e9; } was = now;
    for (; i < s.commands.length && s.commands[i][0] <= now; i++) { const [ns, name, b, c] = s.commands[i]; if (name === "ACT") { bank[b].open = ns; bank[b].read = []; } else if (name === "PRE") { bank[b].open = -1; bank[b].close = ns; } else if (name === "RD") bank[b].read.push([ns, c]); else ref = ns; }
    on(bank, ref);
  };
}
function advance(clock, s, t, dt, rate) { const a = s.refreshes[0] + t.tRFC - 20, z = s.refreshes[1] + t.tRFC - 20; clock.t += dt * rate; if (clock.t < a || clock.t > z) clock.t = a; return clock.t; }

/** One pseudochannel's banks: cells behind, the open row in front, and the data pins. Not to scale. */
export function buildBank(d, o, s, t, clock) {
  const g = new THREE.Group(), L = [], banks = o.banks, cols = groupsOf(Math.max(32, banks)), rows = Math.ceil(Math.max(32, banks) / cols), bw = 44.8 / cols, bd = 7, gx = 56 / cols, gz = 9.2, X = (b) => ((b % cols) - (cols - 1) / 2) * gx, Z = (b) => (Math.floor(b / cols) - (rows - 1) / 2) * gz, all = Math.max(32, banks), R = 14, front = (rows / 2) * gz + 3;
  const rowPts = [], bufPts = []; for (let b = 0; b < all; b++) { for (let r = 0; r < R; r++) rowPts.push([X(b), .75, Z(b) - bd / 2 + .4 + r * .36]); for (let c = 0; c < 32; c++) bufPts.push([X(b) + (c - 15.5) * (bw / 32), 1, Z(b) + bd / 2 - 1.1]); }
  g.add(many(new THREE.BoxGeometry(bw + .5, .4, bd), mat(C.silicon, { metal: .3 }), Array.from({ length: all }, (_, b) => [X(b), .2, Z(b) - .3]), { title: "Bank", rows: [["Rows", "24,576 of 1 KiB; 14 drawn"], ["Bank groups", `${cols}, one per column drawn`]] }));
  const rowMesh = tiles(bw, .5, .26, rowPts, IDLE, { title: "Rows of cells", rows: [["Row", "1 KiB: 8,192 cells on one word line"], ["To open one", `${t.tRCD} ns (tRCD)`]] }), buf = tiles(bw / 32 * .84, .9, 1.1, bufPts, 0x7b8798, { title: "Row buffer", rows: [["What it is", "one sense amplifier per bit of the open row"], ["Size", "1 KiB, read 32 bytes at a time"]] }); g.add(rowMesh, buf);
  const pins = box(cols * gx + 2, .8, 1.8, mat(C.copper, { metal: .7, rough: .35 }), 0, 0, front, { title: "Data pins", rows: [["Width", "32 bits for one pseudochannel"], ["Rate", "8 Gb/s each, 32 GB/s together"], ["One read", "32 bytes in 1 ns"]] }); g.add(pins);
  // one cell, enlarged
  const cx = -cols * gx / 2 + 9, cz = front + 11, cell = { title: "DRAM cell", rows: [["Parts", "one transistor and one capacitor"], ["Read", "empties the capacitor, so the row must be written back"], ["Drawn", "schematic, not to scale"]] }; g.add(box(9, 1, 14, mat(C.silicon, { metal: .3 }), cx, 0, cz, cell), box(9, .8, 1.2, mat(0xc75f58), cx, 1.2, cz + 1.5, cell), box(1.2, .8, 14, copper(), cx - 2.6, 4.6, cz, cell), box(1, 3.6, 1, mat(C.steel, { metal: .5 }), cx - 2.6, 1, cz + 4.6, cell), box(1, 1.6, 1, mat(C.steel, { metal: .5 }), cx + 2, 1, cz - 2, cell)); const cap = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 1.7, 9, 24), new THREE.MeshStandardMaterial({ color: OPEN, metalness: .3, roughness: .4 })); cap.position.set(cx + 2, 7.1, cz - 2); cap.castShadow = true; cap.userData.info = cell; g.add(cap);
  L.push({ title: "One DRAM cell", sub: "capacitor above its transistor", at: [cx + 3.6, 8, cz - 2], dx: 50, dy: -10 }, { title: "Word line", sub: "opens the row", at: [cx + 4.5, 1.8, cz + 1.5], dx: 50, dy: 20 }, { title: "Bit line", sub: "to a sense amplifier", at: [cx - 2.6, 5.4, cz + 6], dx: -40, dy: 30 }, { title: `${banks} bank${banks > 1 ? "s" : ""} in use`, sub: "rows behind, open row in front", at: [X(cols - 2), 1.5, Z(0) - bd / 2], dx: 0, dy: -70 }, { title: "Row buffer", sub: "1 KiB, 32 bytes per read", at: [X(cols - 1) + bw / 2, 1.6, Z(cols) + bd / 2 - 1], dx: 24, dy: 10 }, { title: "Data pins", sub: "32 bits, 32 GB/s", at: [cols * gx / 2 + 1, .8, front], dx: 14, dy: -56 });
  const mv = movers(48, .42), shade = Array(all).fill(-1); g.add(mv.im);
  const step = replay(s, t, banks, clock, (bank, ref) => {
    const now = clock.t, busy = now < ref + t.tRFC; let used = 0;
    bank.forEach((b, i) => {
      const f = b.open >= 0 ? Math.min(1, (now - b.open) / t.tRCD) : Math.max(0, 1 - (now - b.close) / t.tRP), key = (busy ? 1e6 : 0) + Math.round(f * 10) * 100 + (b.open >= 0 ? b.read.length : 99), live = (Math.floor((b.open >= 0 ? b.open : b.close) / 7) * 5 + i * 3) % R;
      if (key !== shade[i]) { shade[i] = key; for (let r = 0; r < R; r++) rowMesh.userData.set(i * R + r, busy ? 0xb7a4dd : r === live && f > 0 ? mixHex(IDLE, LIT, f) : IDLE); for (let c = 0; c < 32; c++) buf.userData.set(i * 32 + c, mixHex(0x7b8798, OPEN, f)); if (b.open >= 0) for (const [, c] of b.read) buf.userData.set(i * 32 + c, LIT); }
      for (const [ns, c] of b.read) { const u = (now - ns) / t.tCL; if (u >= 0 && u < 1 && used < 48) mv.put(used++, along([[X(i) + (c - 15.5) * bw / 32, 1.6, Z(i) + bd / 2 - 1.1], [X(i) + gx / 2 - .2, 1.6, Z(i) + bd / 2 + .3], [X(i) + gx / 2 - .2, 1.6, front], [X(i), 1.2, front]], u)); }
    }); for (let k = used; k < 48; k++) mv.put(k, null); rowMesh.userData.flush(); buf.userData.flush(); cap.material.color.setHex(bank[0].open >= 0 ? mixHex(OPEN, LIT, (now - bank[0].open) / t.tRCD) : OPEN);
  });
  return { group: g, labels: L, tick: (dt) => { step(advance(clock, s, t, dt, o.rate)); clock.paint?.(); }, view: camera("dram", o) };
}

/** Twelve DRAM dies on a base die. Outline in millimetres; thickness stretched. */
export function buildStack(d, o, s, t, clock) {
  const g = new THREE.Group(), L = [], [W, D] = d.stack.outline_mm, n = d.stack.dies, th = .22, gap = spread(o.lift), y = (i) => .5 + gap + i * (th + gap), strip = 1.5, cw = (W - .8) / 8, bw = cw / 2 / 4, bd = (D - strip - 1) / 4 / 2, banks = Math.min(48, o.banks), pts = [], live = [];
  g.add(box(W, .5, D, mat(C.base, { metal: .35 }), 0, 0, 0, { title: "Base die", rows: [["Job", "moves data between the vias and the package"], ["Channels", "32, each with two pseudochannels of 32 bits"], ["Pins", "2,048 data bits at 8 Gb/s, 2.05 TB/s"]] }));
  // a die holds 8 channels in 2 rows of 4; a channel 2 pseudochannels side by side; each 16 banks as 4 by 4. This floorplan is ours.
  const chW = (W - .8) / 4, chD = (D - strip - .8) / 2, place = (ch, pc, k) => [(ch % 4 - 1.5) * chW + (pc - .5) * chW * .48 + (k % 4 - 1.5) * chW * .11, (ch < 4 ? -1 : 1) * (strip / 2 + chD * (.14 + Math.floor(k / 4) * .235))];
  for (let i = 0; i < n; i++) { g.add(box(W * .98, th, D * .98, mat(i % 8 < 4 ? C.hbm : C.hbm2, { metal: .3, rough: .45 }), 0, y(i), 0, { title: `DRAM die ${i + 1}`, rows: [["Rank", `${Math.floor(i / 4) + 1} of 3`], ["Channels", `${8 * (i % 4)} to ${8 * (i % 4) + 7}`], ["Banks on the die", "256: 8 channels × 2 × 16"], ["Capacity", "32 Gb"]] })); for (let ch = 0; ch < 8; ch++) for (let pc = 0; pc < 2; pc++) for (let k = 0; k < 16; k++) { const [x, z] = place(ch, pc, k); if (ch === 5 && pc === 0 && i % 4 === 0) live[Math.floor(i / 4) * 16 + k] = pts.length; pts.push([x, y(i) + th + .02, z]); } }
  const bank = tiles(chW * .1, .05, chD * .2, pts, 0x8494ab, { title: "Banks", rows: [["In the stack", (pts.length).toLocaleString() + " banks"], ["Lit", "one of 64 pseudochannels"], ["Placement on the die", "ours, for illustration"]] }); g.add(bank);
  const vias = []; for (let a = 0; a < 40; a++) for (let b = 0; b < 4; b++) vias.push([(a - 19.5) * W * .0235, .5 + (y(n - 1) + th - .5) / 2, (b - 1.5) * .28]); g.add(many(new THREE.CylinderGeometry(.05, .05, y(n - 1) + th - .5, 8), copper(), vias, { title: "Through-silicon vias", rows: [["Job", "carry every channel down to the base die"], ["Drawn", "160 for illustration; the real count is not in our sources"]] }));
  const top = y(n - 1) + th; L.push({ title: "12 DRAM dies", sub: "32 Gb each, 48 GiB in all", at: [W * .4, top, -D * .3], dx: 30, dy: -60 }, { title: "Through-silicon vias", sub: "down the middle of every die", at: [-W * .3, top, 0], dx: -80, dy: -60 }, { title: "Base die", sub: "32 channels, 2,048 data pins", at: [-W / 2, .3, D / 2], dx: -50, dy: 40 });
  const [lx, lz] = place(5, 0, 6); L.push({ title: "One pseudochannel", sub: `${banks} banks used, on ranks of 16`, at: [lx, y(8) + th, lz + chD * .35], dx: 262, dy: 6 });
  const mv = movers(48, .13), shade = Array(48).fill(-1); g.add(mv.im);
  const step = replay(s, t, banks, clock, (bs, ref) => {
    const now = clock.t, busy = now < ref + t.tRFC; let used = 0;
    for (let i = 0; i < 48; i++) { const b = bs[i], f = !b ? 0 : b.open >= 0 ? Math.min(1, (now - b.open) / t.tRCD) : Math.max(0, 1 - (now - b.close) / t.tRP), last = b?.open >= 0 && b.read.length ? now - b.read[b.read.length - 1][0] : 1e9, key = (busy ? 100 : 0) + Math.round(f * 8) + (last < 4 ? 50 : 0) + (b ? 1000 : 0), p = pts[live[i]]; if (key !== shade[i]) { shade[i] = key; bank.userData.set(live[i], !b ? 0x8494ab : busy ? 0xb7a4dd : last < 4 ? LIT : mixHex(0xc9d6ea, OPEN, f)); }
      if (b) for (const [ns] of b.read) { const u = (now - ns) / t.tCL; if (u >= 0 && u < 1 && used < 48) mv.put(used++, along([[p[0], p[1] + .12, p[2]], [p[0], p[1] + .12, .7], [p[0], .7, .7], [p[0], .7, D / 2 - .3]], u)); } }
    for (let k = used; k < 48; k++) mv.put(k, null); bank.userData.flush();
  });
  return { group: g, labels: L, tick: (dt) => { step(advance(clock, s, t, dt, o.rate)); clock.paint?.(); }, view: camera("hbm", o) };
}
