// @ts-nocheck
export const leakOf = (d, node, flavour, T) => { const r = d.leak.filter((x) => x.node === node && x.flavour === flavour), f = (k) => { const ts = r.map((x) => x.temp); let i = 0; while (i < ts.length - 2 && T > ts[i + 1]) i++; const u = (T - ts[i]) / (ts[i + 1] - ts[i]); return Math.exp(Math.log(r[i][k]) * (1 - u) + Math.log(r[i + 1][k]) * u); }; return { channel: f("channel"), gate_off: f("gate_off"), body: f("body"), gate_on: f("gate_on") }; };
export const supplyRows = (d, node, T) => d.supply.filter((x) => x.node === node && x.temp === (T > 55 ? 85 : 25));
/** Energy of one gate in one clock cycle at each supply: it switches with chance `busy`, and leaks for the whole cycle, `depth` gate delays long. */
export function energyAt(r, depth, busy) { const cyc = depth * r.fo4_ps * 1e-12; return { dyn: busy * r.energy_j / 2, leak: r.leak_w * cyc, cyc }; }
