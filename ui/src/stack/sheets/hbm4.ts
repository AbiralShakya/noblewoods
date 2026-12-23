/** One HBM4 pseudochannel, clock by clock: stack IDs of two bank groups of eight banks, as in JESD270-4A. Reads only.
 *  Row hits first, then the oldest request; rows stay open until another row of the bank is wanted. The stored Ramulator 2.1 runs
 *  (vlsr/backends/ramulator_data/hbm4.json) are the reference; hbm4.test.ts holds this loop to within 5% of them. */
export interface Clocks { nBL: number; nCL: number; nCCDS: number; nCCDL: number; nCCDR: number; nRCDRD: number; nRP: number; nRAS: number; nRTP: number; nRRDS: number; nRRDL: number; nFAW: number; nRFC: number; nREFI: number }
export interface Cmd { clk: number; name: "ACT" | "RD" | "PRE" | "REF"; sid: number; bg: number; bank: number; row: number; col: number }
export interface Run4 { cmds: Cmd[]; share: number; /** columns only, refresh left out */ busy: number; from: number; to: number }
export const GROUPS = 2, BANKS = 8, PAGE = 32, CK_NS = 0.5;
const FAR = -1e9, kept = new Map<string, Run4>();

/** Where the engine's page mapping puts a burst: fill a 1 KiB page, then the other bank group, then the next stack ID. */
export function place(burst: number, sids: number) { const index = Math.floor(burst / PAGE), rest = Math.floor(index / GROUPS); return { bg: index % GROUPS, sid: rest % sids, bank: Math.floor(rest / sids) % BANKS, row: Math.floor(rest / sids / BANKS), col: burst % PAGE }; }
function mulberry(a: number) { return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

/** `run`: bytes read in a row in this pseudochannel before the address jumps; 0 is an endless stream. `queue`: reads the controller holds for it. */
export function simulate(c: Clocks, sids: number, run: number, queue = 64, periods = 1): Run4 {
  const key = JSON.stringify([c, sids, run, queue, periods]), had = kept.get(key); if (had) return had;
  const rnd = mulberry(7), n = run ? Math.max(1, Math.round(run / 32)) : 0, space = Math.floor((1 << 22) / (n || 1)); let start = 0, given = 0;
  type Req = ReturnType<typeof place> & { b: number };
  const next = (): Req => { if (n && given % n === 0) start = Math.floor(rnd() * space) * n; const p = place(n ? start + (given % n) : given, sids); given++; return { ...p, b: p.sid * 16 + p.bg * 8 + p.bank }; };
  const q: Req[] = [], total = sids * 16, seen = new Uint8Array(total), hits = new Uint8Array(total), open = Array(total).fill(-1), act = Array(total).fill(FAR), pre = Array(total).fill(FAR), rd = Array(total).fill(FAR), rdG = Array(sids * 2).fill(FAR), rdS = Array(sids).fill(FAR), actG = Array(sids * 2).fill(FAR), acts: number[] = [], cmds: Cmd[] = [], reads: number[] = [], refs: number[] = [];
  let refAt = c.nREFI, until = 0;
  const bank = (b: number) => ({ sid: b >> 4, bg: (b >> 3) & 1, bank: b & 7 });
  for (let clk = 0; refs.length <= periods; clk++) {
    if (clk < until) continue; while (q.length < queue) q.push(next());
    const pending = clk >= refAt;
    if (!pending) for (let i = 0; i < q.length; i++) { const r = q[i]; if (open[r.b] !== r.row || clk < act[r.b] + c.nRCDRD || clk < rdG[r.b >> 3] + c.nCCDL || clk < rdS[r.sid] + c.nCCDS) continue; let ok = true; for (let s = 0; s < sids; s++) if (s !== r.sid && clk < rdS[s] + c.nCCDR) ok = false; if (!ok) continue;
      cmds.push({ clk, name: "RD", ...r }); reads.push(clk); rd[r.b] = rdG[r.b >> 3] = rdS[r.sid] = clk; q.splice(i, 1); break; }
    let row = false; seen.fill(0); hits.fill(0); for (const x of q) if (open[x.b] === x.row) hits[x.b] = 1;
    if (!pending) for (const r of q) { if (seen[r.b]) continue; seen[r.b] = 1; if (open[r.b] === r.row) continue;
      if (open[r.b] < 0) { if (clk < pre[r.b] + c.nRP || clk < (acts[acts.length - 1] ?? FAR) + c.nRRDS || clk < actG[r.b >> 3] + c.nRRDL || clk < (acts[acts.length - 4] ?? FAR) + c.nFAW) continue; cmds.push({ clk, name: "ACT", ...r }); open[r.b] = r.row; act[r.b] = actG[r.b >> 3] = clk; acts.push(clk); row = true; break; }
      if (hits[r.b] || clk < act[r.b] + c.nRAS || clk < rd[r.b] + c.nRTP) continue;
      cmds.push({ clk, name: "PRE", ...bank(r.b), row: open[r.b], col: 0 }); open[r.b] = -1; pre[r.b] = clk; row = true; break; }
    if (pending && !row) { const b = open.findIndex((r: number, i: number) => r >= 0 && clk >= act[i] + c.nRAS && clk >= rd[i] + c.nRTP); if (b >= 0) { for (let i = 0; i < total; i++) if (open[i] >= 0 && clk >= act[i] + c.nRAS && clk >= rd[i] + c.nRTP) { cmds.push({ clk, name: "PRE", ...bank(i), row: open[i], col: 0 }); open[i] = -1; pre[i] = clk; } }
      else if (open.every((r: number) => r < 0) && pre.every((p: number) => clk >= p + c.nRP)) { cmds.push({ clk, name: "REF", sid: -1, bg: -1, bank: -1, row: -1, col: -1 }); refs.push(clk); until = clk + c.nRFC; refAt += c.nREFI; } }
  }
  const from = refs[0], to = refs[refs.length - 1], moved = reads.filter((r) => r >= from && r < to).length * c.nBL, out = { cmds, share: moved / (to - from), busy: moved / (to - from - periods * c.nRFC), from, to };
  kept.set(key, out); if (kept.size > 40) kept.delete(kept.keys().next().value!); return out;
}

/** Fewest clocks a read can take on average from the column spacings alone: stay in one stack ID, or go round all of them. As column_cadence_ns in vlsr/hbm_accuracy.py. */
export function cadence(c: Clocks, sids: number) { const stay = Math.max(c.nCCDS, c.nCCDL / GROUPS); return sids > 1 ? Math.min(stay, Math.max(((GROUPS - 1) * c.nCCDS + c.nCCDR) / GROUPS, c.nCCDL / (GROUPS * sids))) : stay; }
