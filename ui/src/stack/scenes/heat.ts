import * as THREE from "three";
import { C, box, copper, mat } from "../stage";
import { heat } from "./package";
import type { HeatResult, droopMap } from "./heatsolve";
import type { Label3D, Scene } from "../types";

const colour = (x: number) => heat(x);
/** Temperature of one layer over the package outline, as a texture. */
function map(r: HeatResult, z: number, lo: number, hi: number) {
  const [i0, i1, j0, j1] = r.inside, w = i1 - i0, h = j1 - j0, d = new Uint8Array(w * h * 4), A = r.nx * r.ny;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const t = r.t[z * A + (j0 + j) * r.nx + i0 + i], c = colour((t - lo) / (hi - lo)), o = ((h - 1 - j) * w + i) * 4; d[o] = c >> 16; d[o + 1] = (c >> 8) & 255; d[o + 2] = c & 255; d[o + 3] = 255; }
  const x = new THREE.DataTexture(d, w, h); x.colorSpace = THREE.SRGBColorSpace; x.magFilter = x.minFilter = THREE.LinearFilter; x.needsUpdate = true; return x;
}
/** The solved stack, one slab per layer, coloured by temperature. Outlines are to scale and thicknesses are not. The lid and the sink are solved but not drawn. */
export function buildHeat(r: HeatResult, foot: [number, number], o: { apart: number; lo: number; hi: number; logic: number }): Scene {
  const g = new THREE.Group(), [W, H] = foot, n = r.nz, labels: Label3D[] = []; const slides = r.layers.filter((l) => /Transistors|HBM stacks/.test(l.name)).map((l) => l.name).filter((v, i, a) => a.indexOf(v) === i).length; let y = 0, prev = "", x = 0;
  const F = (v: number) => `${v.toFixed(1)} °C`, names: string[] = [];
  for (let z = 0; z < n; z++) {
    const l = r.layers[z], copperLayer = z >= n - 2, thick = Math.max(0.22, Math.min(1.1, Math.log10(1 + l.um) * 0.42)), same = l.name === prev; if (copperLayer) continue; y += prev && !same ? 0.12 + o.apart * 2 : same ? 0.02 : 0; if (/Transistors|HBM stacks/.test(prev) && !same) { x -= (W * (slides > 1 ? 1.05 : 0.75) * o.apart) / slides; y += 3 * o.apart; }
    const w = W, d = H, info = { title: l.name, rows: [["Thickness", l.um >= 1000 ? `${(l.um / 1000).toFixed(1)} mm` : `${+l.um.toFixed(1)} µm`], ["Hottest", F(r.max[z])], ["Mean", F(r.mean[z])]] as Array<[string, string]> };
    const side = new THREE.MeshStandardMaterial({ color: colour((r.mean[z] - o.lo) / (o.hi - o.lo)), roughness: 0.7 }), top = new THREE.MeshBasicMaterial({ map: map(r, z, o.lo, o.hi), toneMapped: false }), b = new THREE.Mesh(new THREE.BoxGeometry(w, thick, d), [side, side, top, side, side, side]);
    b.position.set(x, y + thick / 2, 0); b.castShadow = true; b.receiveShadow = true; b.userData.info = info; g.add(b);
    if (!same && !names.includes(l.name) && /Transistors|HBM stacks|Hybrid bond|Microbumps|Interposer/.test(l.name)) labels.push({ title: l.name, sub: F(/logic die/.test(l.name) ? o.logic : r.max[z]), at: [x + w / 2, y + thick / 2, d * (0.42 - 0.2 * names.push(l.name))], dx: 60, dy: 40 - 34 * names.length });
    y += thick; prev = l.name;
  }
  const span = Math.max(W, H) * 1.05; return { group: g, labels, view: { target: [x * 0.5 + W * 0.14, y * 0.42, H * 0.1], dist: (span - x * 0.3 + y * 0.22) * 2.6, az: 0, el: 48, span: span - x * 0.5 } };
}

/** Volts lost across nine cells of one supply net. Height is the droop, exaggerated; plan is to scale. */
export function buildDroop(m: ReturnType<typeof droopMap>, cellUm: number, padUm: number, square: boolean, landing: number, landingWidth: number, millivolts: number): Scene {
  const g = new THREE.Group(), k = 30 / (3 * cellUm), S = 3 * cellUm * k, q = Math.max(1, Math.floor(m.ny / 60)), px = Math.max(1, Math.floor(m.nx / 48)), nx = Math.floor((3 * m.nx) / px), ny = Math.floor((3 * m.ny) / q), geo = new THREE.PlaneGeometry(S, S, nx, ny), pos = geo.attributes.position as THREE.BufferAttribute, col = new Float32Array(pos.count * 3), c = new THREE.Color(), high = 7;
  geo.rotateX(-Math.PI / 2); const wrap = (a: number, n: number) => ((Math.round(a) % n) + n) % n;
  for (let i = 0; i < pos.count; i++) { const x = pos.getX(i) / k / cellUm, z = pos.getZ(i) / k / cellUm, v = m.v[wrap(z * m.ny, m.ny) * m.nx + wrap(x * m.nx, m.nx)] / m.max; pos.setY(i, high * (1 - v)); c.setHex(colour(v)); col.set([c.r, c.g, c.b], i * 3); }
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3)); geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, side: THREE.DoubleSide })); mesh.receiveShadow = true; mesh.userData.info = { title: "Voltage on one supply net", rows: [["Lowest point", `${millivolts.toFixed(1)} mV below the pad`]] }; g.add(mesh);
  const pad = square ? new THREE.BoxGeometry(padUm * k, 1.6, padUm * k) : new THREE.CylinderGeometry((padUm / 2) * k, (padUm / 2) * k, 1.6, 28), stripes = new THREE.Group();
  for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) { const p = new THREE.Mesh(pad, copper()); p.position.set(i * cellUm * k, high + 0.8, j * cellUm * k); p.castShadow = true; p.userData.info = { title: square ? "Hybrid bond, supply" : "Microbump, supply", rows: [["Size", `${padUm.toFixed(1)} µm`], ["Next one of this net", `${cellUm.toFixed(0)} µm`]], go: "bonds" }; g.add(p); }
  for (let s = -Math.floor((1.5 * cellUm) / landing); s * landing <= 1.5 * cellUm; s++) stripes.add(box(S, 0.12, landingWidth * k, mat(C.copper, { metal: 0.6, alpha: 0.75 }), 0, -1.2, s * landing * k, { title: "Top supply stripes, M7", rows: [["Width", `${landingWidth} µm`], ["Pitch", `${landing} µm`]] }, false));
  g.add(stripes);
  return { group: g, labels: [{ title: square ? "Supply bond" : "Supply bump", sub: `one every ${cellUm.toFixed(0)} µm`, at: [0, high + 1.6, 0], dx: -80, dy: -60 }, { title: "Lowest voltage", sub: `${millivolts.toFixed(1)} mV below the pad`, at: [S / 6, 0.4, S / 6], dx: 110, dy: 60 }, { title: "Top metal stripes", sub: `${landing} µm apart, drawn below`, at: [-S / 2, -1.1, S / 3], dx: -60, dy: 50 }], view: { target: [0, 2, 0], dist: S * 1.85, az: 24, el: 38, span: S * 0.85, floor: -1.4 } };
}
