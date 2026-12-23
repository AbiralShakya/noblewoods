import * as THREE from "three";
import { C, box, mat } from "../stage";
import { ArraySim, BUSY, LOADED, type ArrayCfg, type Job } from "./arraysim";
import type { Scene } from "../types";

/** Cells drawn at most this many per side; a larger array is drawn with one tile per group of cells. */
const SIDE = 128, QUEUE = 20;
const HUES = [0x3f78dd, 0x22a394], LOAD = 0xe3b04b, IDLE = 0xa3aebf;

export interface ArrayScene extends Scene { sim: ArraySim; restart(): void; jump(cycle: number): void; trace: Float32Array; seen: { from: number } }

/** The array, the operands about to enter it, and the sums that have just left, all from one register-level simulation. */
export function buildArray(cfg: ArrayCfg, job: Job, o: { speed: number }, live: { paint?: () => void }, kept?: ArrayScene): ArrayScene {
  const g = new THREE.Group(), R = cfg.rows, K = cfg.cols, q = Math.max(1, Math.ceil(Math.max(R, K) / SIDE)), r = R / q, k = K / q, os = cfg.flow === "output_stationary";
  const lit = () => new THREE.MeshStandardMaterial({ metalness: 0.12, roughness: 0.55 }), cell = new THREE.BoxGeometry(0.84, 1, 0.84);
  const cells = new THREE.InstancedMesh(cell, lit(), r * k), left = new THREE.InstancedMesh(new THREE.BoxGeometry(0.7, 0.5, 0.7), lit(), r * QUEUE), edge = new THREE.InstancedMesh(new THREE.BoxGeometry(0.7, 0.5, 0.7), lit(), k * QUEUE);
  const M = new THREE.Matrix4(), P = new THREE.Vector3(), S = new THREE.Vector3(), Q = new THREE.Quaternion(), hue = HUES.map((h) => new THREE.Color(h)), load = new THREE.Color(LOAD), idle = new THREE.Color(IDLE);
  for (const m of [cells, left, edge]) { m.frustumCulled = false; m.receiveShadow = true; g.add(m); }
  cells.castShadow = true;
  const clock = q > 1 ? `one tile is ${q} × ${q} cells` : "each cell multiplies and adds once per cycle";
  cells.userData.info = { title: "Multiply-and-add cells", rows: [["Rows × columns", `${R} × ${K}`], ["Drawn", clock]] };
  left.userData.info = { title: "Values about to enter", rows: [["Drawn", `the next ${QUEUE} cycles`], ["Row i waits", `${os || cfg.hop === 1 ? "i" : `${cfg.hop} × i`} cycles`]] };
  edge.userData.info = os ? { title: "Weights about to enter", rows: [["Drawn", `the next ${QUEUE} cycles`]] } : { title: "Sums that have left", rows: [["Drawn", `the last ${QUEUE} cycles`], ["Each", "4 bytes"]] };
  const plate = box(k + 1, 0.6, r + 1, mat(C.silicon, { metal: 0.3 }), 0, -0.8, 0, undefined), far = QUEUE + 3;
  g.add(plate, box(3, 2.4, r, mat(C.sram), -k / 2 - far, -0.8, 0, { title: "Input SRAM", rows: [["Sends", "one byte per row per cycle (int8)"]] }));
  if (os) g.add(box(k, 2.4, 3, mat(C.ctrl), 0, -0.8, -r / 2 - far, { title: "Weight SRAM", rows: [["Sends", "one byte per column per cycle (int8)"]] }), box(k, 1.6, 3, mat(C.sram), 0, -0.8, r / 2 + 3, { title: "Finished sums", rows: [["Leave", "one row per cycle, after the block"]] }));
  else g.add(box(k, 2.4, 3, mat(C.ctrl), 0, -0.8, -r / 2 - 3.5, { title: "Weight loader", rows: [["Writes", `${cfg.load} rows per cycle`]] }), box(k, 2.4, 3, mat(C.sram), 0, -0.8, r / 2 + far, { title: "Sums in local SRAM", rows: [["Each sum", "read, added to, written back"], ["Per block", "8 bytes per sum"]] }));

  let sim = kept?.sim ?? new ArraySim(cfg, job); const W = 480, trace = kept?.trace ?? new Float32Array(W), seen = kept?.seen ?? { from: 0 };
  const put = (m: THREE.InstancedMesh, i: number, x: number, h: number, z: number, c: THREE.Color, show = true) => { P.set(x, h / 2 - 0.2, z); S.set(show ? 1 : 0.0001, show ? h : 0.0001, show ? 1 : 0.0001); m.setMatrixAt(i, M.compose(P, Q, S)); m.setColorAt(i, c); };
  const paint = () => {
    const { state, tag, wrote } = sim, half = q >> 1;
    for (let i = 0; i < r; i++) for (let j = 0; j < k; j++) { const at = (i * q + half) * K + j * q + half, s = state[at], b = s === BUSY, w = wrote[at] || s === LOADED; put(cells, i * k + j, -k / 2 + j + 0.5, b ? 1.7 : w ? 1 : 0.6, -r / 2 + i + 0.5, w ? load : b ? hue[tag[at] & 1] : idle); }
    for (let i = 0; i < r; i++) for (let d = 0; d < QUEUE; d++) { const [b] = sim.entering(sim.cycle + d * q, (i * q + half) * (os ? 1 : cfg.hop), os ? job.k : job.m); put(left, i * QUEUE + d, -k / 2 - 1 - d, 0.5, -r / 2 + i + 0.5, b >= 0 ? hue[b & 1] : idle, b >= 0); }
    for (let j = 0; j < k; j++) for (let d = 0; d < QUEUE; d++) { const [b] = os ? sim.entering(sim.cycle + d * q, j * q + half, job.k) : sim.entering(sim.cycle - 1 - d * q, (R - 1) * cfg.hop + j * q + half, job.m); put(edge, j * QUEUE + d, -k / 2 + j + 0.5, 0.5, os ? -r / 2 - 1 - d : r / 2 + 1 + d, b >= 0 ? hue[b & 1] : idle, b >= 0); }
    for (const m of [cells, left, edge]) { m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true; }
  };
  const step = () => { if (sim.done) sim = scene.sim = new ArraySim(cfg, job); sim.tick(); const w = sim.wall - 1; if (w >= W) { trace.copyWithin(0, 1); trace[W - 1] = sim.stalled ? -1 : sim.busyNow; seen.from = w - W + 1; } else { if (!w) { trace.fill(0); seen.from = 0; } trace[w] = sim.stalled ? -1 : sim.busyNow; } };
  const jump = (cycle: number) => { sim = scene.sim = new ArraySim(cfg, job); while (sim.cycle < cycle && !sim.done) step(); paint(); live.paint?.(); };
  let acc = 0, wait = 0;
  const D = Math.max(r, k) + QUEUE * 1.1, X = -k / 2, Z = r / 2, size = 64 / Math.max(r, k), at = (x: number, y: number, z: number): [number, number, number] => [x * size, y * size, z * size]; g.scale.setScalar(size);
  const scene: ArrayScene = {
    group: g, sim, trace, seen, jump, restart: () => jump(0),
    tick: (dt) => { acc += dt * o.speed; wait += dt; if (acc < 1) return; let n = Math.min(Math.floor(acc), 12); acc = Math.min(acc - n, 1); while (n--) step(); paint(); if (wait > 0.1) { wait = 0; live.paint?.(); } },
    labels: os
      ? [{ title: "Input values", sub: "row i starts i cycles late", at: at(X - 8, 1, r * 0.3), dx: -60, dy: 60 }, { title: "Weights", sub: "move down, one cell per cycle", at: at(k * 0.25, 1, -r / 2 - 8), dx: 70, dy: -40 }, { title: "Sums", sub: "stay in the cell until the block ends", at: at(k * 0.3, 1.5, r * 0.25), dx: 110, dy: 40 }]
      : [{ title: "Input values", sub: cfg.hop === 1 ? "row i starts i cycles late" : `row i starts ${cfg.hop} × i cycles late`, at: at(X - 8, 1, r * 0.3), dx: -60, dy: 60 }, { title: "Weights", sub: `stay in the cells, ${cfg.load} rows written per cycle`, at: at(k * 0.2, 1.6, -r / 2 - 2), dx: 70, dy: -46 }, { title: "Sums", sub: "leave at the bottom, added up in SRAM", at: at(-k * 0.3, 1, Z + 10), dx: -90, dy: 60 }],
    view: { target: at(k * 0.1, 0, r * (os ? 0.12 : 0.42)), dist: D * 2.15 * size, az: 20, el: 54, span: D * 0.8 * size, floor: -0.9 * size },
  };
  if (kept) paint(); else jump(Math.min(sim.end - 1, Math.round(sim.start0 + sim.T * 1.4 + (R + K) / 3)));
  return scene;
}
