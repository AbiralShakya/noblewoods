// @ts-nocheck
import { unpack } from "./vlsi";

const NODES = ["din", "up", "dn_gate", "near", "mid", "far", "vref", "clk", "clkb", "tail", "dp", "dn", "op", "on", "q"];
export const pick = (d, node, L, vs, m) => { const [hops, hop] = d.hops[node][String(L)]; return { hops, hop, link: d.links.find((x) => x.node === node && Math.abs(x.hop - hop) < 1e-3 && x.vs === vs && x.m === m), offset: d.offsets.find((x) => x.node === node && x.vs === vs && x.m === m), full: d.full.find((x) => x.node === node && x.length === L) }; };
const cache = new WeakMap();
export function waves(d, r) { if (!cache.has(r)) cache.set(r, unpack(r.wave, r.nodes ? r.nodes.length : NODES.length)); const w = cache.get(r); return Object.fromEntries((r.nodes ?? NODES).map((n, i) => [n, w[i]])); }
