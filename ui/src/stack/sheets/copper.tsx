import { useMemo, type ReactElement } from "react";
import type { Ctx, Opt } from "../types";
import { stage, traces } from "../scenes/copper";
import { gauss, rng } from "../scenes/links";
import { Amp, Arrow, Axes, Block, CARD, Coil, Dim, Fig, Gnd, Key, Line, Node, Probe, Res, Shunt, Sized, Sum, Table, Wire, Zone, lin, log, path, ticks } from "./draft";

export const EQ: Array<[string, string]> = [["channel", "No equaliser"], ["ctle", "Transmit FIR and CTLE"], ["ffe", "CTLE and FFE"], ["all", "CTLE, FFE and DFE"]];
/** The chosen channel with the chosen package. */
export const chosen = (d: any, o: Opt) => { const ch = d.channels[o.channel], k = ch.cases[o.pkg] ?? ch.cases[0]; return { ...ch, ...k }; };
/** Watts of a port that stays on: every bit out of the chip crosses one transmitter and one receiver of the pair of chips. */
export const portWatts = (gbyte: number, pj: number) => (8 * gbyte * 1e9 * pj) / 1e12;
export const linkPj = (d: any, loss: number) => d.fit.a + d.fit.b * loss;
const NOISE: Array<[key: string, name: string, from: string]> = [["receiver", "Receiver input noise", "thermal, through filter, CTLE and FFE"], ["isi", "Residual ISI", "cursors the taps leave"], ["transmitter", "Transmitter noise", "33.5 dB SNDR"], ["quantiser", "ADC quantisation", "6 bits, through the FFE"], ["jitter", "Jitter", "0.01 UI rms and ±0.02 UI, times slope"], ["crosstalk", "Crosstalk", "all far-end and near-end pairs"]];
const f1 = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)), sign = (v: number, n = 1) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(n)}`;

/** Voltage of every symbol-spaced cursor at the slicer except the main one, in mV, after the stage chosen. */
export function cursors(d: any, c: any, eq: string): number[] {
  const s = stage(d, c, eq), S = d.samples_per_symbol, out: number[] = [];
  for (let k = d.first_symbol; k <= d.last_symbol; k++) { if (!k) continue; const z = s.dfe.find(([q]: number[]) => q === k); out.push(s.h[(k - d.first_symbol) * S] - (z ? z[1] * s.main : 0)); }
  return out;
}
/** Residual ISI from echoes later than the stored waveform, mV rms: what the stored total has beyond the drawn cursors. */
export const lateIsi = (d: any, c: any) => Math.sqrt(Math.max(0, c.sigma_mv.isi ** 2 - (5 / 9) * cursors(d, c, "all").reduce((a, x) => a + x * x, 0)));
/** Probability that the error voltage exceeds v: random PAM4 symbols on every cursor, then Gaussian noise. */
export function tail(d: any, c: any, eq: string): { at: (v: number) => number; crossing: number; rate: number; sigma: number } {
  const cur = cursors(d, c, eq), s = c.sigma_mv, late = eq === "ffe" || eq === "all", sg = late ? Math.hypot(s.receiver, s.transmitter, s.crosstalk, s.jitter, s.quantiser, eq === "all" ? lateIsi(d, c) : 0) : Math.hypot(s.receiver, s.transmitter, s.crosstalk, s.jitter), N = 700, top = Math.max(1.6 * c.levels_mv, 4 * Math.hypot(sg, Math.sqrt((5 / 9) * cur.reduce((a, x) => a + x * x, 0)))), dv = top / N, M = 2 * N + 1;
  let p = new Float64Array(M); p[N] = 1;
  for (const v of cur) { if (Math.abs(v) < dv / 2) continue; const q = new Float64Array(M); for (const l of [-1, -1 / 3, 1 / 3, 1]) { const x = (l * v) / dv, k = Math.floor(x), f = x - k; for (let i = 0; i < M; i++) { if (p[i] < 1e-16) continue; const a = Math.max(0, Math.min(M - 1, i + k)), b = Math.max(0, Math.min(M - 1, i + k + 1)); q[a] += 0.25 * (1 - f) * p[i]; q[b] += 0.25 * f * p[i]; } } p = q; }
  const w = Math.ceil((5 * sg) / dv), g = Array.from({ length: 2 * w + 1 }, (_, i) => Math.exp((-0.5 * ((i - w) * dv) ** 2) / sg ** 2)), G = g.reduce((a, b) => a + b, 0), r = new Float64Array(M);
  for (let i = 0; i < M; i++) if (p[i] > 1e-14) for (let j = -w; j <= w; j++) { const k = i + j; if (k >= 0 && k < M) r[k] += (p[i] * g[j + w]) / G; }
  const cum = new Float64Array(M + 1); for (let i = M - 1; i >= 0; i--) cum[i] = cum[i + 1] + r[i];
  const at = (v: number) => cum[Math.max(0, Math.min(M, Math.round(v / dv) + N))], rate = d.noise[c.kind].error_rate; let k = M - 1; while (k > N && cum[k] < rate) k--;
  return { at, crossing: (k - N) * dv, rate, sigma: sg };
}

function Schematic({ d, c, o, w }: { d: any; c: any; o: Opt; w: number }): ReactElement {
  const n = d.network[c.kind], dj = c.kind === "dj", k = n.l_die_ph.length, on = { ctle: o.eq !== "channel", ffe: o.eq === "ffe" || o.eq === "all", dfe: o.eq === "all" }, caps = [...n.c_die_ff, n.c_bump_ff], x0 = 8;
  // one unit of the ladder: the coils share what the fixed parts leave
  const src = 104, res = 50, line = Math.max(62, Math.min(96, w * 0.11)), endw = 40, coil = Math.min(92, Math.max(46, (w - x0 - src - res - 2 * line - endw - 26) / k));
  const y1 = 62, y2 = 158, y3 = 256, y4 = 378, ladder = (x: number, y: number, dir: 1 | -1) => {
    const out: ReactElement[] = []; let at = x; const put = (el: ReactElement, step: number) => { out.push(el); at += dir * step; };
    out.push(<Shunt key="c0" x={at} y={y} name={`C${"₁₂₃₄"[0]}`} value={`${caps[0].toFixed(0)} fF`} />);
    for (let i = 0; i < k; i++) { put(<Coil key={`l${i}`} x={dir > 0 ? at : at - coil} y={y} w={coil} name={`L${"₁₂₃"[i]}`} value={`${n.l_die_ph[i].toFixed(0)} pH`} />, coil); out.push(<Shunt key={`c${i + 1}`} x={at} y={y} name={i === k - 1 && caps.length === k + 1 ? "bump" : `C${"₁₂₃₄"[i + 1]}`} value={`${caps[i + 1].toFixed(0)} fF`} />); }
    const mm = dir > 0 ? c.tx_mm : c.rx_mm; for (let i = 0; i < 2; i++) put(<Line key={`t${i}`} x={dir > 0 ? at : at - line} y={y} w={line} name={`${n.zc_ohm[i]} Ω`} value={`${mm[i]} mm`} />, line);
    out.push(<Shunt key="cp" x={at} y={y} name="ball" value={`${n.c_ball_ff.toFixed(0)} fF`} />); return { out, end: at };
  };
  const tx = ladder(x0 + src + res, y1, 1), right = Math.max(w - 10, tx.end + 30), rxStart = x0 + 12, cable = c.medium === "cable";
  // the receive side is the same ladder, drawn from the balls to the die
  const parts: ReactElement[] = []; let q = rxStart + 24; parts.push(<Shunt key="b" x={q} y={y3} name="ball" value={`${n.c_ball_ff.toFixed(0)} fF`} />); for (let i = 1; i >= 0; i--) { parts.push(<Line key={i} x={q} y={y3} w={line} name={`${n.zc_ohm[i]} Ω`} value={`${c.rx_mm[i]} mm`} />); q += line; }
  const pkgEnd = q; parts.push(<Shunt key="bump" x={q} y={y3} name="bump" value={`${n.c_bump_ff.toFixed(0)} fF`} />); for (let i = k - 1; i >= 0; i--) { parts.push(<Coil key={`l${i}`} x={q} y={y3} w={coil} name={`L${"₁₂₃"[i]}`} value={`${n.l_die_ph[i].toFixed(0)} pH`} />); q += coil; parts.push(<Shunt key={`c${i}`} x={q} y={y3} name={`C${"₁₂₃₄"[i]}`} value={`${n.c_die_ff[i].toFixed(0)} fF`} />); }
  const pad = q, term = pad + 66;
  // the equaliser chain, spread over the width
  const chain = [["filter", 74], ["ctle", 84], ...(dj ? [["adc", 62], ["ffe", 66]] : []), ["sum", 16], ["slicer", 70]] as Array<[string, number]>, gap = Math.max(12, (w - 40 - chain.reduce((a, [, v]) => a + v, 0)) / (chain.length + 1)), X: Record<string, number> = {}; let z = x0 + 20 + gap * 0.6; for (const [name, v] of chain) { X[name] = z; z += v + gap; }
  const outX = X.slicer + 70, dfeY = y4 + 54, mv = (v: number) => `${f1(v)} mV`;
  return <g>
    <Zone b={{ x: x0, y: 8, w: src + res + k * coil + 6, h: 108 }} name="Transmitter die, one leg of the pair" /><text x={tx.end - line} y={20} textAnchor="middle" fill="var(--ink-3)">package</text>
    <Block x={x0 + 10} y={y1} w={54} h={36} name={dj && c.tx_taps.length < 2 ? "PAM4" : "FIR"} value={c.tx_taps.length > 1 ? `${c.tx_taps.length} taps` : "no FIR"} />
    <Wire d={`M${x0 + 64} ${y1}H${x0 + 74}`} /><Amp x={x0 + 74} y={y1} w={26} /><Wire d={`M${x0 + 100} ${y1}H${x0 + src}`} />
    <Res x={x0 + src} y={y1} w={res} name="R_T" value={`${n.r_ohm} Ω`} />{tx.out}
    <Wire d={`M${tx.end} ${y1}H${right}V${y2}H${w * 0.86}`} />
    <Probe x={x0 + src - 2} y={y1} up={34} text={`±${n.swing_mv.toFixed(0)} mV`} end />
    <g><rect x={w * 0.14} y={y2 - 19} width={w * 0.72} height={38} fill="var(--shell)" stroke="var(--ink)" strokeWidth={1.2} /><text x={w * 0.5} y={y2 - 3} textAnchor="middle" fill="var(--ink)">{`${cable ? "Boards, connectors and twinaxial cable" : "Backplane board and connectors"}: S-parameters of the IEEE file`}</text><text x={w * 0.5} y={y2 + 12} textAnchor="middle" fill="var(--ink-3)">{`${c.loss_db.toFixed(1)} dB at ${c.nyquist_ghz.toFixed(2)} GHz${c.contributor_loss_db ? `, contributor states ${c.contributor_loss_db.toFixed(1)} dB` : ""}`}</text>
      <Arrow x={w * 0.24} y={y2 + 38} to={y2 + 20} down color="var(--s2)" /><text x={w * 0.24 + 7} y={y2 + 36} fill="var(--ink-2)">crosstalk, {f1(c.sigma_mv.crosstalk)} mV rms at the slicer</text></g>
    <Wire d={`M${w * 0.14} ${y2}H${x0}V${y3}H${rxStart + 24}`} />{parts}
    <Zone b={{ x: pkgEnd - 8, y: y3 - 48, w: Math.min(w - pkgEnd + 6, term - pkgEnd + 36), h: 104 }} name="Receiver die" />
    <Wire d={`M${pad} ${y3}H${term}`} /><Node x={term} y={y3} /><g transform={`rotate(90 ${term} ${y3})`}><path d={`M${term} ${y3}h12l2 -5l4 10l4 -10l4 10l4 -10l4 10l2 -5h8`} stroke="var(--ink)" strokeWidth={1.2} fill="none" /></g><Gnd x={term} y={y3 + 44} /><text x={term + 8} y={y3 + 30}>R_T</text>
    <Wire d={`M${term} ${y3}H${term + 32}V${y3 + 66}H${x0}V${y4}H${X.filter}`} /><Probe x={x0 + 14} y={y3 + 66} up={20} text={`a lone symbol peaks at ${mv(c.peak_mv)}`} />
    <Block x={X.filter} y={y4} w={74} name="Noise filter" value={`${n.filter_ghz.toFixed(1)} GHz`} /><Arrow x={X.filter + 74} y={y4} to={X.ctle} />
    <Block x={X.ctle} y={y4} w={84} name="CTLE" value={`${sign(c.ctle_db[0], 0)}, ${sign(c.ctle_db[1], 0)} dB`} on={on.ctle} />
    {dj && <><Arrow x={X.ctle + 84} y={y4} to={X.adc} /><Block x={X.adc} y={y4} w={62} name="ADC" value={`${n.adc_bits} bits`} /><Arrow x={X.adc + 62} y={y4} to={X.ffe} /><Block x={X.ffe} y={y4} w={66} name="FFE" value={`${c.ffe.w.length} taps`} on={on.ffe} /></>}
    <Arrow x={dj ? X.ffe + 66 : X.ctle + 84} y={y4} to={X.sum} /><Sum x={X.sum + 8} y={y4} /><Arrow x={X.sum + 16} y={y4} to={X.slicer} /><Block x={X.slicer} y={y4} w={70} name="Slicer" value="3 levels" />
    <Wire d={`M${outX} ${y4}H${Math.min(w - 6, outX + 18)}`} /><Node x={outX + 9} y={y4} /><g opacity={on.dfe ? 1 : 0.38}><Wire d={`M${outX + 9} ${y4}V${dfeY}H${X.slicer + 74}`} /><Block x={X.slicer - 18} y={dfeY} w={92} h={34} name="DFE" value={`${c.dfe.length} tap${c.dfe.length > 1 ? "s" : ""}, h₁ = ${c.dfe[0][1].toFixed(2)}`} on={on.dfe} /><Wire d={`M${X.slicer - 18} ${dfeY}H${X.sum + 8}`} /><Arrow x={X.sum + 8} y={dfeY} to={y4 + 8} down /></g>
    <Probe x={X.sum + 29} y={y4} up={-34} text={`main cursor ${mv(c.main_mv)}`} />
    <text x={x0 + 14} y={dfeY + 4} fill="var(--ink-3)">{`CTLE zero ${n.zero_ghz} GHz, poles ${n.pole_ghz} and ${n.low_ghz.toFixed(2)} GHz`}</text>
    
  </g>;
}

function Pulse({ d, c, o, w, h }: { d: any; c: any; o: Opt; w: number; h: number }) {
  const S = d.samples_per_symbol, st = stage(d, c, o.eq), raw = c.waves_mv.channel as number[], r0 = Math.max(...raw), from = -6, to = 14, b = { x: 38, y: 40, w: w - 48, h: h - 74 }, X = lin(from, to, b.x, b.x + b.w), Y = lin(-0.7, 1.15, b.y + b.h, b.y), ui = 1000 / c.baud_gbd;
  const wave = (v: number[], m: number) => { const out: Array<[number, number]> = []; for (let i = (from - d.first_symbol) * S; i <= (to - d.first_symbol) * S; i++) out.push([X(i / S + d.first_symbol), Y(v[i] / m)]); return path(out); }, z = st.dfe.find(([k]: number[]) => k === 1), eq = o.eq !== "channel";
  return <><Key x={b.x} y={12} items={[["var(--ink-3)", `raw ÷ ${f1(r0)} mV`], ...(eq ? [["var(--s1)", `equalised ÷ ${f1(st.main)} mV`] as [string, string]] : [])]} gap={10} />
    <Axes b={b} X={X} Y={Y} xt={[-5, 0, 5, 10].map((v) => [v, sign(v, 0)])} yt={[-0.5, 0, 0.5, 1].map((v) => [v, sign(v, 1)])} xl={`symbols of ${ui.toFixed(2)} ps`} />
    {[...Array(to - from + 1)].map((_, i) => <path key={i} d={`M${X(from + i)} ${b.y}V${b.y + b.h}`} stroke="var(--rule)" strokeDasharray="1 3" />)}
    <path d={wave(raw, r0)} fill="none" stroke="var(--ink-3)" strokeWidth={1.3} />{eq && <path d={wave(st.h, st.main)} fill="none" stroke="var(--s1)" strokeWidth={1.7} />}
    {[...Array(to - from + 1)].map((_, i) => { const k = from + i, v = (eq ? st.h : raw)[(k - d.first_symbol) * S] / (eq ? st.main : r0); return <circle key={k} cx={X(k)} cy={Y(v)} r={2.4} fill={eq ? "var(--s1)" : "var(--ink-3)"} />; })}
    {z && <g><path d={`M${X(1)} ${Y(z[1])}V${Y(0)}`} stroke="var(--s2)" strokeWidth={2.4} /><text x={X(1) + 8} y={Y(z[1] * 0.72)} fill="var(--ink)" stroke="var(--bg)" strokeWidth={3} paintOrder="stroke">{`h₁ ${z[1].toFixed(2)}, to the DFE`}</text></g>}
  </>;
}

function Eye({ d, c, o, w, h, rows }: { d: any; c: any; o: Opt; w: number; h: number; rows: number[][] }) {
  const st = stage(d, c, o.eq), m = st.main as number, top = 1.75 * m, b = { x: 38, y: 40, w: w - 100, h: h - 74 }, X = lin(0, 32, b.x, b.x + b.w), Y = lin(-top, top, b.y + b.h, b.y), id = `eye-${o.channel}-${o.pkg}`.replace(/[^\w-]/g, ""), good = o.eq === "all", as = c.levels_mv, s = ticks(top, 2).slice(1).map(([v]) => v);
  // samples at the slicer, 48 bins
  const bins = new Array(56).fill(0) as number[]; rows.forEach((r) => { const i = Math.floor(((r[16] * m + top) / (2 * top)) * 56); if (i >= 0 && i < 56) bins[i]++; }); const big = Math.max(...bins);
  return <><Key x={b.x} y={12} items={[["var(--s1)", "240 symbols"], ["var(--s2)", "slicer levels", "dash"]]} />
    <Axes b={b} X={X} Y={Y} xt={[[0, "−1"], [16, "0"], [32, "1"]]} yt={[...s.map((v): [number, string] => [-v, sign(-v, v < 1 ? 1 : 0)]).reverse(), [0, "0"], ...s.map((v): [number, string] => [v, sign(v, v < 1 ? 1 : 0)])]} xl="symbols" yl="mV" />
    <clipPath id={id}><rect {...{ x: b.x, y: b.y, width: b.w, height: b.h }} /></clipPath><g clipPath={`url(#${id})`} fill="none" stroke="var(--s1)" strokeWidth={0.8} opacity={0.22}>{rows.map((r, i) => <path key={i} d={path(r.map((v, j) => [X(j), Y(v * m)] as const))} />)}</g>
    {[-2 / 3, 0, 2 / 3].map((v) => <path key={v} d={`M${b.x} ${Y(v * m)}H${b.x + b.w + 58}`} stroke="var(--s2)" strokeDasharray="4 3" />)}<path d={`M${X(16)} ${b.y}V${b.y + b.h}`} stroke="var(--ink-3)" strokeDasharray="2 2" />
    {bins.map((v, i) => <rect key={i} x={b.x + b.w + 4} y={b.y + b.h - ((i + 1) * b.h) / 56} width={(v / big) * 50} height={b.h / 56 - 0.4} fill="var(--s1)" />)}<text x={b.x + b.w + 14} y={b.y - 6} fill="var(--ink-3)">at 0</text>
    {good && <g><Dim x1={X(16)} y1={Y(m / 3)} x2={X(16)} y2={Y(m / 3 - as)} text="" color="var(--ink)" /><text x={X(16) + 7} y={Y(m / 6) + 4} fill="var(--ink)" stroke="var(--bg)" strokeWidth={3} paintOrder="stroke">{`Aₛ ${as.toFixed(1)}`}</text></g>}
  </>;
}

function Budget({ c, w, h }: { c: any; w: number; h: number }) {
  const s = c.sigma_mv, list = NOISE.map(([k, t, n]) => ({ k, t, n: k === "transmitter" && c.kind === "ck" ? "33 dB SNDR" : n, v: s[k] as number })).filter((r) => r.v > 0).sort((a, b) => b.v - a.v), all = Math.hypot(...list.map((r) => r.v)), as = c.levels_mv, x0 = 122, x1 = w - 72, top = Math.max(all, list[0].v), X = lin(0, top, x0, x1), rh = (h - 60) / (list.length + 1);
  return <><text x={x0} y={11} fill="var(--ink-3)">mV rms</text><text x={w} y={11} textAnchor="end" fill="var(--ink-3)">of variance</text>
    {list.map((r, i) => <g key={r.k} transform={`translate(0 ${20 + i * rh})`}><text y={11} fill="var(--ink)">{r.t}</text><rect x={x0} y={2} width={Math.max(1, X(r.v) - x0)} height={rh * 0.52} fill="var(--s1)" opacity={0.8} /><text x={X(r.v) + 6} y={12}>{r.v.toFixed(2)}</text><text x={w} y={12} textAnchor="end">{((100 * r.v ** 2) / all ** 2).toFixed(0)}%</text></g>)}
    <g transform={`translate(0 ${20 + list.length * rh})`}><path d={`M0 -5H${w}`} stroke="var(--rule-strong)" /><text y={11} fill="var(--ink)" fontWeight={600}>Root sum square</text><rect x={x0} y={2} width={X(all) - x0} height={rh * 0.52} fill="var(--ink-3)" /><text x={X(all) + 6} y={12} fill="var(--ink)">{all.toFixed(2)}</text></g>
    <text y={h - 22}>{`Level half spacing Aₛ = 0.95 × ${f1(c.main_mv)} / 3 = ${as.toFixed(2)} mV`}</text><text y={h - 7}>{`Aₛ / σ = ${(20 * Math.log10(as / all)).toFixed(1)} dB; the official code gives ${c.official.fom_db.toFixed(1)} dB`}</text></>;
}

function Tail({ d, c, o, w, h }: { d: any; c: any; o: Opt; w: number; h: number }) {
  const t = useMemo(() => tail(d, c, "all"), [d, o.channel, o.pkg]), as = c.levels_mv, vmax = 1.45 * Math.max(as, t.crossing), b = { x: 44, y: 22, w: w - 58, h: h - 60 }, X = lin(0, vmax, b.x, b.x + b.w), Y = log(1e-7, 1, b.y + b.h, b.y), pts: Array<[number, number]> = []; for (let i = 0; i <= 200; i++) { const v = (vmax * i) / 200, p = t.at(v); if (p < 1e-7) break; pts.push([X(v), Y(p)]); }
  const pass = as / 10 ** (c.pass_db / 20), ok = t.crossing <= pass;
  return <><Axes b={b} X={X} Y={Y} xt={ticks(vmax, 5)} yt={[[1, "1"], [1e-2, "10⁻²"], [1e-4, "10⁻⁴"], [1e-6, "10⁻⁶"]]} xl="error voltage, mV" />
    <rect x={b.x} y={b.y} width={Math.max(0, X(pass) - b.x)} height={Math.max(0, Y(t.rate) - b.y)} fill="var(--s3)" opacity={0.1} /><path d={path(pts)} fill="none" stroke="var(--s1)" strokeWidth={1.8} />
    <path d={`M${b.x} ${Y(t.rate)}H${b.x + b.w}`} stroke="var(--ink-3)" strokeDasharray="4 3" /><text x={b.x + b.w} y={Y(t.rate) - 5} textAnchor="end">{`rate ${t.rate === 1e-4 ? "10⁻⁴" : "2 × 10⁻⁴"}`}</text>
    <path d={`M${X(as)} ${b.y}V${b.y + b.h}`} stroke="var(--s2)" strokeWidth={1.4} /><text x={X(as) + 5} y={b.y + 12} fill="var(--ink)">{`Aₛ ${as.toFixed(2)}`}</text>
    <path d={`M${X(pass)} ${b.y}V${b.y + b.h}`} stroke="var(--s3)" strokeWidth={1.4} strokeDasharray="4 3" /><text x={X(pass) - 5} y={b.y + 12} textAnchor="end" fill="var(--ink)">{`Aₛ − ${c.pass_db.toFixed(0)} dB`}</text>
    <circle cx={X(t.crossing)} cy={Y(t.rate)} r={4} fill={ok ? "var(--s3)" : "var(--danger)"} /><Dim x1={X(t.crossing)} y1={Y(1.4e-6)} x2={X(as)} y2={Y(1.4e-6)} text={`${sign(c.margin_db)} dB`} color="var(--ink)" /><path d={`M${X(t.crossing)} ${Y(t.rate)}V${Y(1.4e-6)}`} stroke="var(--ink-3)" strokeDasharray="2 2" /></>;
}

function Energy({ d, c, w, h }: { d: any; c: any; w: number; h: number }) {
  const b = { x: 38, y: 24, w: w - 50, h: h - 62 }, X = lin(0, 55, b.x, b.x + b.w), Y = lin(0, 8.5, b.y + b.h, b.y), e = linkPj(d, c.loss_db), P = d.circuits.tx.pj_per_bit + d.circuits.rx.pj_per_bit;
  return <><Axes b={b} X={X} Y={Y} xt={[0, 10, 20, 30, 40, 50].map((v) => [v, String(v)])} yt={[0, 2, 4, 6, 8].map((v) => [v, String(v)])} xl="loss at Nyquist, dB" yl="pJ per bit" />
    <path d={`M${X(6)} ${Y(linkPj(d, 6))}L${X(50)} ${Y(linkPj(d, 50))}`} stroke="var(--s1)" strokeWidth={1.6} />{d.fit.points.map(([x, y]: number[], i: number) => <circle key={i} cx={X(x)} cy={Y(y)} r={3} fill="none" stroke="var(--ink-2)" />)}
    <path d={`M${X(31.4) - 4} ${Y(P) - 4}l8 8m0 -8l-8 8`} stroke="var(--s2)" strokeWidth={1.8} /><circle cx={X(c.loss_db)} cy={Y(e)} r={4.5} fill="var(--s1)" /><text x={X(c.loss_db) - 8} y={Y(e) - 14} textAnchor="end" fill="var(--ink)" stroke="var(--bg)" strokeWidth={4} paintOrder="stroke">{`this link ${e.toFixed(2)}`}</text><path d={`M${X(c.loss_db) - 7} ${Y(e) - 12}L${X(c.loss_db) - 2} ${Y(e) - 4}`} stroke="var(--ink-3)" /></>;
}

export function CopperSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const d = ctx.data, c = chosen(d, o), e = linkPj(d, c.loss_db), rows = useMemo(() => { const t = traces(d, c, o.eq, o.noise) as number[][]; if (o.eq !== "all") return t; const g = rng(41), late = lateIsi(d, c) / c.main_mv; return t.map((row) => { const v = late * gauss(g); return row.map((y) => y + v); }); }, [d, o.channel, o.pkg, o.eq, o.noise]), run = ctx.run, tok = run?.summary.tokens_per_s, mine = run ? 1000 * run.summary.j_per_token : null, lane = 2 * c.baud_gbd, data = c.kind === "dj" ? 200 : 100;
  const s = c.sigma_mv, all = Math.hypot(...NOISE.map(([k]) => s[k])), big = NOISE.map(([k, t]) => [t, s[k] as number] as const).sort((a, b) => b[1] - a[1])[0], W = portWatts(Number(o.port), e);
  const port = (name: string, gb: number): ReactElement[] | string[] => { const p = portWatts(gb, e); return [name, `${gb.toLocaleString()} GB/s`, String(Math.ceil((8 * gb) / data)), `${p.toFixed(1)} W`, tok ? `${((1000 * p) / tok).toFixed(0)} mJ` : "run to see", mine && tok ? `+${((100 * ((1000 * p) / tok)) / mine).toFixed(0)}%` : ""]; };
  return <div className="flex flex-col gap-3 p-3">
    <p className="text-[14px] font-medium text-ink">{`Margin ${sign(c.margin_db)} dB, ${c.pass_db.toFixed(0)} dB needed. ${big[0]} is ${((100 * big[1] ** 2) / all ** 2).toFixed(0)}% of the error variance.${tok ? ` An always-on ${Number(o.port).toLocaleString()} GB/s port at this loss draws ${W.toFixed(1)} W.` : ""}`}</p>
    <Fig title="The link as simulated: one pair, transmitter to slicer" right={`${lane} Gb/s PAM4, ${c.baud_gbd} GBd`} caption={`Element values are the IEEE 802.3${c.kind === "dj" ? "dj" : "ck"} reference network of the channel operating margin code. Blue probes give the signal at each node. ${c.kind === "dj" ? `Built circuits at 224 Gb/s: a 7-bit DAC driver behind a 4:1 multiplexer on a 28 GHz clock (0.92 pJ/bit, 3 nm), and a CTLE into a 64-way interleaved 6-bit ADC with a digital FFE (1.41 pJ/bit, 5 nm).` : "At this rate the reference receiver has no ADC and no FFE."}`}><Sized label="Schematic of the link" height={456} draw={(w) => <Schematic d={d} c={c} o={o} w={w} />} /></Fig>
    <div className="grid grid-cols-2 gap-3 @max-[620px]:grid-cols-1">
      <Fig title="One symbol through the link" caption="Dots are the samples a slicer would see. Every dot except 0 adds a neighbour's symbol to this one."><Sized label="Pulse response" height={240} draw={(w, h) => <Pulse d={d} c={c} o={o} w={w} h={h} />} /></Fig>
      <Fig title={`Eye after ${(EQ.find(([k]) => k === o.eq)?.[1] ?? "").replace(/^No equaliser$/, "no equaliser").replace(/^Transmit/, "transmit")}`} caption={o.eq === "all" ? "Bars at the right count the samples at time 0. Four separate groups are four readable levels. The DFE switches between symbols, which makes the steps." : "The levels overlap at time 0, so a slicer placed here would fail."}><Sized label="Eye diagram" height={240} draw={(w, h) => <Eye d={d} c={c} o={o} w={w} h={h} rows={rows} />} /></Fig>
    </div>
    <div className="grid grid-cols-2 gap-3 @max-[620px]:grid-cols-1">
      <Fig title="Noise budget, fully equalised"><Sized label="Noise budget" height={250} draw={(w, h) => <Budget c={c} w={w} h={h} />} /></Fig>
      <Fig title="Probability of a larger error" caption={`The curve must pass left of the green line at the target rate. It crosses at the dot, ${tail(d, c, "all").crossing.toFixed(2)} mV; the engine's own convolution gives ${c.interference_mv.toFixed(2)} mV. Echoes later than 30 symbols enter as Gaussian noise. ${c.kind === "dj" ? `Sequence detection is not counted; with it the official code gives ${sign(c.official.com_db)} dB.` : `The official code gives a margin of ${sign(c.official.com_db)} dB.`}`}><Sized label="Tail probability of the error voltage" height={210} draw={(w, h) => <Tail d={d} c={c} o={o} w={w} h={h} />} /></Fig>
    </div>
    <div className={`${CARD} grid grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)] gap-4 @max-[860px]:grid-cols-1`}>
      <div className="min-w-0"><h3 className="mb-1 text-[12px] font-medium text-ink">Energy against loss</h3><Sized label="Energy per bit against channel loss" height={210} draw={(w, h) => <Energy d={d} c={c} w={w} h={h} />} /><p className="mt-1 text-[11px] leading-[1.45] text-ink-3">{`Circles: 13 published transceivers, 16 to 224 Gb/s, 5 to 28 nm. Line: fit, ${(100 * d.fit.median_error).toFixed(0)}% median error on 6 held out. Cross: the two 224 Gb/s circuits above, analog only.`}</p></div>
      <div className="min-w-0"><h3 className="mb-1 text-[12px] font-medium text-ink">What a port of these pairs costs an accelerator</h3>
        <Table head={["Port", "Each way", `${data} Gb/s pairs`, "Always on", "Per token", "Over the chip"]} on={0} rows={[port("Chosen", Number(o.port)), port("TPU v4 ICI, 6 links", 300), port("Ironwood ICI", 600), port("GB200 NVLink 5", 900)]} />
        <p className="mt-1.5 text-[11px] leading-[1.45] text-ink-3">{`Bandwidths are published. Power is ${e.toFixed(2)} pJ/bit times the full rate, because a serial link sends symbols whether or not there is data. The per-token column divides it by this chip's ${tok ? `${tok.toFixed(1)} tok/s and compares it with its ${mine!.toFixed(0)} mJ` : "speed"}. This chip has no such port in its area or energy.`}</p></div>
    </div>
  </div>;
}
