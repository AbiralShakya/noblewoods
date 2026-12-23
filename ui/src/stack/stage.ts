// @ts-nocheck
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
export { THREE };
export const C = { silicon: 0x93a1b5, array: 0x4f82dc, vector: 0x8b79d9, sram: 0x63b195, ctrl: 0xdfa245, hbm: 0x3d4a5f, hbm2: 0x64748c, base: 0x2b3546, organic: 0x2f5f4c, interposer: 0x6f829d, polymer: 0xc9a86a, copper: 0xc67a42, solder: 0xb9bec8, oxide: 0xbfd3e6, board: 0x24513f, steel: 0x8f98a5, dark: 0x3a4350, light: 0xffd36b, glass: 0xcfe0f2 };
const mats = new Map();
export function mat(color, o = {}) {
  const k = color + JSON.stringify(o); if (mats.has(k)) return mats.get(k);
  const { metal = .15, rough = .55, alpha = 1, glow = 0, flat = false } = o;
  const m = new THREE.MeshStandardMaterial({ color, metalness: metal, roughness: rough, transparent: alpha < 1, opacity: alpha, depthWrite: alpha >= .6, emissive: glow ? color : 0, emissiveIntensity: glow, flatShading: flat });
  mats.set(k, m); return m;
}
export const copper = () => mat(C.copper, { metal: .9, rough: .32 }), solder = () => mat(C.solder, { metal: .85, rough: .35 });
const edge = new THREE.LineBasicMaterial({ color: 0x1b2230, transparent: true, opacity: .4 });
/** A box from its centre in x and z and its bottom in y. */
export function box(w, h, d, m, x = 0, y = 0, z = 0, info, edges = true) {
  const g = new THREE.BoxGeometry(w, h, d), b = new THREE.Mesh(g, m); b.position.set(x, y + h / 2, z); b.castShadow = m.opacity >= .6; b.receiveShadow = true;
  if (edges) { const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), edge); e.raycast = () => {}; b.add(e); }
  if (info) b.userData.info = info; return b;
}
export function many(geo, m, pts, info) {
  const im = new THREE.InstancedMesh(geo, m, pts.length), M = new THREE.Matrix4(); pts.forEach((p, i) => im.setMatrixAt(i, M.makeTranslation(...p))); im.castShadow = pts.length < 3000; im.receiveShadow = true; if (info) im.userData.info = info; return im;
}
export function tube(pts, r, m, n = 60) { const t = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map(p => new THREE.Vector3(...p))), n, r, 10), m); t.castShadow = true; return t; }
export class Stage {
  constructor(el) {
    this.el = el; this.cv = el.querySelector("#gl"); this.lab = el.querySelector("#labels"); this.leads = el.querySelector("#leads");
    const r = this.r = new THREE.WebGLRenderer({ canvas: this.cv, antialias: true, alpha: true, preserveDrawingBuffer: true }); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = 1.0;
    this.scene = new THREE.Scene(); this.scene.environment = new THREE.PMREMGenerator(r).fromScene(new RoomEnvironment(), .04).texture; this.scene.environmentIntensity = .42;
    this.cam = new THREE.PerspectiveCamera(32, 1, .1, 5000); this.ctl = new OrbitControls(this.cam, this.cv); this.ctl.enableDamping = true; this.ctl.maxPolarAngle = Math.PI * .495;
    this.sun = new THREE.DirectionalLight(0xffffff, 1.9); this.sun.castShadow = true; this.sun.shadow.mapSize.set(2048, 2048); this.sun.shadow.bias = -.0004; this.sun.shadow.normalBias = .02; this.scene.add(this.sun, this.sun.target);
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: .2 })); this.floor.rotation.x = -Math.PI / 2; this.floor.receiveShadow = true; this.scene.add(this.floor);
    this.labels = []; this.tick = null; this.root = null; this.fly = null; this.ctl.addEventListener("start", () => { this.fly = null; });
     this.size();
    let down; this.cv.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
    this.cv.addEventListener("pointerup", e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) this.hit(e); });
    const t0 = performance.now(); let last = t0; const loop = now => { if (this.gone) return; const dt = Math.min(.05, (now - last) / 1000); last = now; this.frame(dt, (now - t0) / 1000); requestAnimationFrame(loop); }; requestAnimationFrame(loop);
  }
  setTheme(dark) { this.scene.environmentIntensity = dark ? .5 : .42; this.floor.material.opacity = dark ? .35 : .2; }
  dispose() { this.gone = true; this.root?.traverse(o => o.geometry?.dispose()); this.r.dispose(); this.r.forceContextLoss(); }
  size() { const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1; this.w = w; this.h = h; this.r.setSize(w, h, false); this.cam.aspect = w / h; this.setInset(...(this.inset ?? [0, 0])); }
  /** Shift the picture left and up by a share of the stage, to make room for a plot. */
  setInset(x, y) { this.inset = [x, y]; if (x || y) this.cam.setViewOffset(this.w, this.h, this.w * x * .5, this.h * y, this.w, this.h); else this.cam.clearViewOffset(); this.cam.updateProjectionMatrix(); }
  /** Show a group. view: {target, dist, az, el (degrees), span}. The camera is kept when keep is true. */
  show(group, view, labels, tick, keep) {
    if (this.root) { this.scene.remove(this.root); this.root.traverse(o => o.geometry?.dispose()); }
    this.root = group; this.scene.add(group); this.tick = tick; this.setLabels(labels || []);
    const s = view.span; this.sun.position.set(s * .7, s * 1.5, s * .8).add(new THREE.Vector3(...view.target)); this.sun.target.position.set(...view.target); const q = this.sun.shadow.camera; q.left = q.bottom = -s; q.right = q.top = s; q.near = s * .05; q.far = s * 4; q.updateProjectionMatrix();
    this.floor.scale.set(s * 6, s * 6, 1); this.floor.position.y = view.floor ?? 0; this.cam.near = s / 400; this.cam.far = s * 30; this.cam.updateProjectionMatrix(); this.ctl.minDistance = s * .05; this.ctl.maxDistance = s * 6;
    if (!keep) this.look(view, true);
  }
  look(v, now) {
    const a = v.az * Math.PI / 180, e = v.el * Math.PI / 180, fit = v.dist * Math.max(1, 1.25 / this.cam.aspect), t = new THREE.Vector3(...v.target), p = new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)).multiplyScalar(fit).add(t);
    if (now) { this.ctl.target.copy(t); this.cam.position.copy(p); this.fly = null; } else this.fly = { t, p };
  }
  setLabels(list) { this.lab.innerHTML = ""; this.leads.innerHTML = ""; this.labels = list.map(l => { const d = document.createElement("div"); d.className = "lb"; const b = document.createElement("b"), s = document.createElement("span"); b.textContent = l.title; s.textContent = l.sub || ""; d.append(b, s); this.lab.append(d); const ln = document.createElementNS("http://www.w3.org/2000/svg", "line"); this.leads.append(ln); return { ...l, d, ln }; }); }
  hit(e) {
    const b = this.cv.getBoundingClientRect(), m = new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), rc = new THREE.Raycaster(); rc.setFromCamera(m, this.cam);
    let info = null; for (const h of rc.intersectObject(this.root, true)) { let o = h.object; while (o && !o.userData.info) o = o.parent; if (o) { info = o.userData.info; break; } } this.onpick?.(info);
  }
  frame(dt, t) {
    if (this.fly) { const k = 1 - Math.exp(-dt * 5); this.ctl.target.lerp(this.fly.t, k); this.cam.position.lerp(this.fly.p, k); if (this.cam.position.distanceTo(this.fly.p) < .002 * this.fly.p.length()) this.fly = null; }
    this.ctl.update(); this.tick?.(dt, t); this.r.render(this.scene, this.cam);
    const placed = [], v = new THREE.Vector3();
    for (const l of this.labels) {
      v.set(...(typeof l.at === "function" ? l.at() : l.at)).project(this.cam); const x = (v.x + 1) / 2 * this.w, y = (1 - v.y) / 2 * this.h, on = v.z < 1 && x > 0 && x < this.w && y > 0 && y < this.h;
      l.d.style.display = l.ln.style.display = on ? "" : "none"; if (!on) continue; const w = l.wd ??= l.d.offsetWidth, h = l.hd ??= l.d.offsetHeight; let X = Math.max(8, Math.min(this.w - w - 8, x + (l.dx ?? 40) - (l.dx < 0 ? w : 0))), Y = Math.max(76, Math.min(this.h - h - 60, y + (l.dy ?? -50)));
      for (let i = 0; i < 12; i++) { const c = placed.find(p => X < p[0] + p[2] + 4 && X + w + 4 > p[0] && Y < p[1] + p[3] + 4 && Y + h + 4 > p[1]); if (!c) break; Y = (l.dy ?? -50) < 0 ? c[1] - h - 6 : c[1] + c[3] + 6; if (Y < 64 || Y > this.h - h - 60) { Y = y; X += w + 12; } }
      placed.push([X, Y, w, h]); l.d.style.transform = `translate(${X}px,${Y}px)`; const ex = x < X ? X : x > X + w ? X + w : x, ey = y < Y ? Y : y > Y + h ? Y + h : y; l.ln.setAttribute("x1", x); l.ln.setAttribute("y1", y); l.ln.setAttribute("x2", ex); l.ln.setAttribute("y2", ey);
    }
  }
}
