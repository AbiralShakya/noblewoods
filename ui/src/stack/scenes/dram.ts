/** Timing limits in nanoseconds; tCK is one command clock and burst the time 32 bytes take on 32 pins. */
export type Timing = Record<"tCK" | "burst" | "tCCD_S" | "tCCD_L" | "tRCD" | "tRP" | "tRAS" | "tRTP" | "tRRD_S" | "tRRD_L" | "tFAW" | "tCL" | "tRFC" | "tREFI", number>;
/** [nanoseconds, command, bank, column of 32 bytes] */
export type Command = [ns: number, name: "ACT" | "RD" | "PRE" | "REF", bank: number, column: number];
export interface Schedule { commands: Command[]; refreshes: number[]; share: number; bursts: number; groups: number }
const GROUPS = 8, QUEUE = 128, FAR = -1e9;
export const groupsOf = (banks: number) => (banks <= 32 ? GROUPS : banks / 4);
const kept = new Map<string, Schedule>();

/** One pseudochannel, clock by clock. The same loop as vlsr/stack/steps/_dram_schedule.py, where its limits and omissions are listed. */
export function schedule(t: Timing, rowBytes: number, banks: number, periods = 2): Schedule {
  const key = JSON.stringify([t, rowBytes, banks, periods]), old = kept.get(key); if (old) return old;
  const c = Object.fromEntries(Object.entries(t).map(([k, v]) => [k, Math.ceil(v / t.tCK - 1e-9)])) as Timing;
  const n = Math.max(1, Math.ceil(rowBytes / 32)), groups = groupsOf(banks), colS = Math.max(c.tCCD_S, c.burst), log: Command[] = [], refs: number[] = [], reads: number[] = [];
  let acts: number[] = [], order: number[] = [], lastRead = FAR, visit = 0, waiting = 0, refreshAt = c.tREFI, blocked = 0;
  const readIn = Array(groups).fill(FAR), actIn = Array(groups).fill(FAR), ready = Array(banks).fill(0), opened = Array(banks).fill(-1), left = Array(banks).fill(0), readOf = Array(banks).fill(0);
  for (let clk = 0; refs.length <= periods; clk++) {
    if (clk < blocked) continue; const pending = clk >= refreshAt, ns = clk * t.tCK;
    if (clk >= lastRead + colS) for (const b of order) if (left[b] && clk >= opened[b] + c.tRCD && clk >= readIn[b % groups] + c.tCCD_L) {
      log.push([ns, "RD", b, n - left[b]]); reads.push(clk); left[b]--; waiting--; lastRead = readIn[b % groups] = readOf[b] = clk; break;
    }
    const b = visit % banks;
    if (!pending && waiting + n <= QUEUE && opened[b] < 0 && clk >= ready[b] && (!acts.length || clk >= acts[acts.length - 1] + c.tRRD_S) && clk >= actIn[b % groups] + c.tRRD_L && (acts.length < 4 || clk >= acts[acts.length - 4] + c.tFAW)) {
      log.push([ns, "ACT", b, 0]); acts = [...acts.slice(-3), clk]; actIn[b % groups] = opened[b] = clk; left[b] = n; waiting += n; order.push(b); visit++;
    } else {
      const p = order.find((k) => !left[k] && clk >= opened[k] + c.tRAS && clk >= readOf[k] + c.tRTP);
      if (p !== undefined) { log.push([ns, "PRE", p, 0]); ready[p] = Math.max(clk + c.tRP, opened[p] + c.tRAS + c.tRP); opened[p] = -1; order = order.filter((k) => k !== p); }
    }
    if (pending && !order.length && ready.every((r) => clk >= r)) { log.push([ns, "REF", -1, 0]); refs.push(clk); blocked = clk + c.tRFC; refreshAt += c.tREFI; }
  }
  const a = refs[0], z = refs[refs.length - 1], out = { commands: log, refreshes: refs.map((r) => r * t.tCK), share: (reads.filter((r) => r >= a && r < z).length * c.burst) / (z - a), bursts: n, groups };
  kept.set(key, out); if (kept.size > 40) kept.delete(kept.keys().next().value!); return out;
}

/** Nanoseconds per 32-byte burst that each limit allows on its own, and the share of time refresh takes. */
export function limits(t: Timing, rowBytes: number, banks: number) {
  const n = Math.max(1, Math.ceil(rowBytes / 32)), cycle = Math.max(t.tRAS, t.tRCD + (n - 1) * t.tCCD_L + t.tRTP) + t.tRP;
  const each: Array<[string, number]> = [["data pins", t.burst], ["column spacing", Math.max(t.tCCD_S, t.tCCD_L / Math.min(banks, GROUPS))], ["opening rows (tFAW)", Math.max(t.tFAW / 4, t.tRRD_S) / n], ["reusing banks (tRC)", cycle / (banks * n)]];
  return { each, refresh: t.tRFC / t.tREFI, bound: each.reduce((a, b) => (b[1] > a[1] + 1e-9 ? b : a)) };
}

/** The first command at or after a time. */
export function at(commands: Command[], ns: number) { let a = 0, b = commands.length; while (a < b) { const m = (a + b) >> 1; if (commands[m][0] < ns) a = m + 1; else b = m; } return a; }

/** Lanes of open rows, one per bank group (one per bank when there are eight or fewer), and the data pins over a moving window. `now` sits a third of the way across. */
export function paintSchedule(c: CanvasRenderingContext2D, w: number, h: number, css: (n: string) => string, s: Schedule, t: Timing, banks: number, now: number, span = 150) {
  const L = 52, R = 6, top = 4, groups = groupsOf(banks), lanes = Math.min(8, banks), lh = (h - top - 22) / (lanes + 1), x = (ns: number) => L + ((ns - now) / span + 1 / 3) * (w - L - R), from = now - span / 3, to = now + (span * 2) / 3, clip = (v: number) => Math.max(L, Math.min(w - R, v));
  c.clearRect(0, 0, w, h); c.font = "11px Inter, sans-serif"; c.textBaseline = "middle"; c.textAlign = "left";
  const open = new Map<number, number>();
  for (let i = 0; i < lanes; i++) { c.fillStyle = css("--ink-2"); c.fillText(`${banks > 8 ? "Group" : "Bank"} ${i + 1}`, 0, top + (i + .5) * lh); c.fillStyle = css("--hover"); c.fillRect(L, top + i * lh + lh * .2, w - L - R, lh * .6); }
  c.fillStyle = css("--ink-2"); c.fillText("Data", 0, top + (lanes + .5) * lh); c.fillStyle = css("--hover"); c.fillRect(L, top + lanes * lh + lh * .2, w - L - R, lh * .6);
  const bar = (b: number, a: number, z: number) => { b %= groups; if (b >= lanes || z < from || a > to) return; c.globalAlpha = .28; c.fillStyle = css("--s1"); c.fillRect(clip(x(a)), top + b * lh + lh * .2, clip(x(z)) - clip(x(a)), lh * .6); c.globalAlpha = 1; };
  const tick = (b: number, a: number, wd: number, col: string) => { const p = x(a); if (p < L || p + wd > w - R) return; c.fillStyle = css(col); c.fillRect(p, top + b * lh + lh * .2, wd, lh * .6); };
  const px = (w - L - R) / span, reads: Array<[number, number]> = [], marks: Array<[number, number, string]> = [];
  for (let i = at(s.commands, from - 500); i < s.commands.length; i++) {
    const [ns, name, b] = s.commands[i]; if (ns > to + 1) break;
    if (name === "ACT") { open.set(b, ns); marks.push([b, ns, "--s1"]); } else if (name === "PRE") { bar(b, open.get(b) ?? from, ns); open.delete(b); marks.push([b, ns, "--s4"]); } else if (name === "RD") reads.push([b, ns]);
    else { const a = clip(x(ns)), z = clip(x(ns + t.tRFC)); c.globalAlpha = .2; c.fillStyle = css("--s4"); c.fillRect(a, top, z - a, lh * (lanes + 1)); c.globalAlpha = 1; if (z - a > 60) { c.fillStyle = css("--ink-2"); c.fillText("Refresh", a + 6, top + lh * .5); } }
  }
  open.forEach((a, b) => bar(b, a, to));
  for (const [b, ns] of reads) { if (b % groups < lanes) tick(b % groups, ns, Math.max(1.5, px * .8), "--s2"); tick(lanes, ns + t.tCL, Math.max(1.5, t.burst * px - .5), "--s2"); } for (const [b, ns, k] of marks) if (b % groups < lanes) tick(b % groups, ns, 3, k);
  c.strokeStyle = css("--ink"); c.lineWidth = 1; c.beginPath(); c.moveTo(x(now), top); c.lineTo(x(now), h - 20); c.stroke();
  let k = L; c.textBaseline = "alphabetic"; for (const [name, col] of [["Open row", "--s1"], ["Read", "--s2"], ["Close row", "--s4"]]) { c.fillStyle = css(col); c.fillRect(k, h - 11, 8, 8); c.fillStyle = css("--ink-2"); c.fillText(name, k + 12, h - 3); k += c.measureText(name).width + 28; }
  c.textAlign = "right"; c.fillText(`${span} ns across`, w - R, h - 3); c.textAlign = "left";
}
