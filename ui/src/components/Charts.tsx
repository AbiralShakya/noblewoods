import { useMemo, useState } from "react";
import type { BindingSegment, EnergyRow, EvaluateResponse, MemoryRow, SweepPoint, SweepResponse } from "../types";
import { fmtNum } from "../config";
import { catColor, useElementWidth } from "../util";

export type ChartView = "step" | "energy" | "sweep" | "roofline";

interface PanelProps {
  view: ChartView;
  setView: (v: ChartView) => void;
  result: EvaluateResponse | null;
  baseline: EvaluateResponse | null;
  sweep: SweepResponse | null;
  sweepLoading: boolean;
  sweepError: string | null;
  sweepParam: string | null;
  onClearSweep: () => void;
  onSelectSegment: (id: string) => void;
}

const VIEWS: Array<{ id: ChartView; label: string }> = [
  { id: "step", label: "Step" },
  { id: "energy", label: "Energy" },
  { id: "sweep", label: "Sweep" },
  { id: "roofline", label: "Roofline" },
];

export function ChartPanel(p: PanelProps) {
  const [metric, setMetric] = useState<Metric>("tokens_per_s");
  return (
    <div className="panel">
      <div className="panel-head">
        <div className="seg-ctrl">
          {VIEWS.map((v) => (
            <button key={v.id} className={p.view === v.id ? "on" : ""} onClick={() => p.setView(v.id)}>{v.label}</button>
          ))}
        </div>
        <span className="spacer" />
        {p.view === "sweep" && (
          <>
            <div className="seg-ctrl">
              {METRICS.map((m) => (
                <button key={m.id} className={metric === m.id ? "on" : ""} onClick={() => setMetric(m.id)}>{m.short}</button>
              ))}
            </div>
            {p.sweepParam && <button className="btn sm ghost" onClick={p.onClearSweep}>Clear sweep</button>}
          </>
        )}
        {p.baseline && p.view !== "roofline" && (
          <span className="row faint" style={{ fontSize: 11.5, gap: 10 }}>
            <span className="row" style={{ gap: 4 }}><span className="swatch" style={{ background: "var(--accent)" }} />B current</span>
            <span className="row" style={{ gap: 4 }}><span className="swatch" style={{ background: "var(--text-3)" }} />A pinned</span>
          </span>
        )}
      </div>
      <div className="panel-body" style={{ minHeight: p.view === "sweep" || p.view === "roofline" ? 300 : 120 }}>
        {p.view === "step" && (
          <Bars
            rows={(p.result?.binding_chain ?? []).map((c) => ({ key: c.id, label: c.label, value: c.time_ms ?? c.share_pct, share: c.share_pct, color: catColor(c.category) }))}
            baseRows={(p.baseline?.binding_chain ?? []).map((c: BindingSegment) => ({ key: c.id, label: c.label, value: c.time_ms ?? c.share_pct }))}
            unit={(p.result?.binding_chain ?? []).some((c) => c.time_ms != null) ? "ms" : "%"}
            onClick={p.onSelectSegment}
            empty="No step-time breakdown for this design."
          />
        )}
        {p.view === "energy" && (
          <Bars
            rows={(p.result?.energy_breakdown ?? []).map((e: EnergyRow) => ({ key: e.label, label: e.label, value: e.mj_per_token, share: e.share_pct, color: energyColor(e.label) }))}
            baseRows={(p.baseline?.energy_breakdown ?? []).map((e) => ({ key: e.label, label: e.label, value: e.mj_per_token }))}
            unit="mJ/tok"
            empty="No energy breakdown for this design."
          />
        )}
        {p.view === "sweep" && (
          p.sweepError ? <div className="empty" style={{ color: "var(--bad)" }}>{p.sweepError}</div>
            : !p.sweepParam ? <div className="empty">Pick an assumption's sweep icon <span className="mono">⌒</span> in the left rail, or ask for a sweep in the prompt ("…across batch 1 to 64").</div>
              : !p.sweep ? <div className="empty">{p.sweepLoading ? "Running sweep…" : "No sweep yet."}</div>
                : <SweepChart s={p.sweep} metric={metric} loading={p.sweepLoading} />
        )}
        {p.view === "roofline" && <Roofline result={p.result} baseline={p.baseline} />}
      </div>
    </div>
  );
}

function energyColor(label: string): string {
  const l = label.toLowerCase();
  if (/hbm|dram|memory|sram|cache/.test(l)) return "var(--cat-memory)";
  if (/logic|compute|mac|array/.test(l)) return "var(--cat-compute)";
  if (/link|noc|interconnect|io|serdes|phy/.test(l)) return "var(--cat-interconnect)";
  if (/leak|static|idle/.test(l)) return "var(--cat-dispatch)";
  return "var(--cat-other)";
}

// ---------------- horizontal bars ----------------

interface BarRow { key: string; label: string; value: number; share?: number; color?: string }

function Bars({ rows, baseRows, unit, onClick, empty }: { rows: BarRow[]; baseRows: BarRow[]; unit: string; onClick?: (k: string) => void; empty: string }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  if (!rows.length) return <div ref={ref} className="empty">{empty}</div>;
  const baseMap = new Map(baseRows.map((r) => [r.label, r.value]));
  const sorted = [...rows].sort((a, b) => b.value - a.value);
  const max = Math.max(...sorted.map((r) => r.value), ...baseRows.map((r) => r.value), 1e-12);
  const labelW = Math.min(200, Math.max(120, width * 0.26));
  const valW = 120;
  const barW = Math.max(60, width - labelW - valW - 8);
  const hasBase = baseRows.length > 0;
  const rowH = hasBase ? 30 : 24;
  const h = sorted.length * rowH + 8;
  const total = sorted.reduce((s, r) => s + r.value, 0);
  return (
    <div ref={ref} className="chart-wrap">
      <svg width={width} height={h} role="img" aria-label="Breakdown bar chart">
        {sorted.map((r, i) => {
          const y = i * rowH + 4;
          const w = (r.value / max) * barW;
          const bv = baseMap.get(r.label);
          return (
            <g key={r.key} style={{ cursor: onClick ? "pointer" : "default" }} onClick={() => onClick?.(r.key)}>
              <title>{`${r.label}: ${fmtNum(r.value)} ${unit}${bv != null ? ` (A: ${fmtNum(bv)})` : ""}`}</title>
              <rect x={0} y={y - 2} width={width} height={rowH} fill="transparent" />
              <text className="lbl" x={labelW - 10} y={y + (hasBase ? 9 : 12)} textAnchor="end">{trunc(r.label, 30)}</text>
              <rect x={labelW} y={y + 2} width={Math.max(1.5, w)} height={hasBase ? 11 : 14} rx={2} fill={r.color ?? "var(--accent)"} />
              {hasBase && bv != null && (
                <rect x={labelW} y={y + 15} width={Math.max(1.5, (bv / max) * barW)} height={6} rx={1.5} fill="var(--text-3)" opacity={0.7} />
              )}
              <text className="val" x={labelW + Math.max(1.5, w) + 6} y={y + (hasBase ? 11 : 13)}>
                {fmtNum(r.value)} <tspan fill="var(--text-3)">{unit}{r.share != null ? ` · ${fmtNum(r.share)}%` : total > 0 && unit !== "%" ? ` · ${fmtNum((r.value / total) * 100)}%` : ""}</tspan>
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function trunc(s: string, n: number) {
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

// ---------------- sweep line chart ----------------

type Metric = "tokens_per_s" | "energy_mj_per_token" | "power_w";
const METRICS: Array<{ id: Metric; short: string; label: string; unit: string }> = [
  { id: "tokens_per_s", short: "tok/s", label: "Throughput", unit: "tok/s" },
  { id: "energy_mj_per_token", short: "mJ/tok", label: "Energy", unit: "mJ/tok" },
  { id: "power_w", short: "W", label: "Power", unit: "W" },
];

function niceTicks(min: number, max: number, n = 5): number[] {
  if (!(max > min)) return [min];
  const span = max - min;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (span / n) / step0;
  const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

/** Knee by maximum distance from the chord on normalized axes (Kneedle-style). */
function findKnee(xs: number[], ys: number[]): number | null {
  if (xs.length < 4) return null;
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (x1 === x0 || ymax === ymin) return null;
  const nx = xs.map((x) => (x - x0) / (x1 - x0));
  const ny = ys.map((y) => (y - ymin) / (ymax - ymin));
  const ay = ny[0], by = ny[ny.length - 1];
  let best = -1, bestI = -1;
  for (let i = 1; i < nx.length - 1; i++) {
    const chord = ay + (by - ay) * nx[i];
    const d = Math.abs(ny[i] - chord);
    if (d > best) { best = d; bestI = i; }
  }
  return best > 0.12 ? bestI : null;
}

function SweepChart({ s, metric, loading }: { s: SweepResponse; metric: Metric; loading: boolean }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const m = METRICS.find((x) => x.id === metric)!;
  const numeric = s.points.every((p) => typeof p.value === "number");
  const pos = numeric && s.points.every((p) => (p.value as number) > 0);
  const xsRaw = s.points.map((p, i) => (numeric ? (p.value as number) : i));
  const useLog = pos && xsRaw.length > 2 && Math.max(...xsRaw) / Math.min(...xsRaw) >= 8;
  const tx = (v: number) => (useLog ? Math.log2(v) : v);
  const val = (p: SweepPoint) => (p[metric] ?? null) as number | null;

  const H = 300, padL = 56, padR = 20, padT = 22, padB = 40;
  const W = width;
  const all = [...s.points, ...(s.compare_points ?? [])].map(val).filter((v): v is number => v != null && Number.isFinite(v));
  const ymax0 = all.length ? Math.max(...all) : 1;
  const ymin = 0;
  const yt = niceTicks(ymin, ymax0 * 1.08);
  const ymax = yt[yt.length - 1] || 1;
  const xs = xsRaw.map(tx);
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const X = (v: number) => padL + (xmax === xmin ? 0.5 : (v - xmin) / (xmax - xmin)) * (W - padL - padR);
  const Y = (v: number) => padT + (1 - (v - ymin) / (ymax - ymin)) * (H - padT - padB);

  const line = (pts: SweepPoint[]) => {
    let d = "";
    pts.forEach((p, i) => {
      const v = val(p);
      if (v == null || p.feasible === false) { d += " "; return; }
      const x = X(tx(numeric ? (p.value as number) : i));
      d += `${d.endsWith(" ") || d === "" ? "M" : "L"}${x.toFixed(1)},${Y(v).toFixed(1)}`;
    });
    return d.replace(/ +/g, " ").trim().replace(/ (?=L)/g, "");
  };

  const knee = useMemo(() => {
    const ok = s.points.map((p, i) => ({ i, x: xs[i], y: val(p) })).filter((q) => q.y != null && s.points[q.i].feasible !== false);
    const k = findKnee(ok.map((q) => q.x), ok.map((q) => q.y as number));
    return k === null ? null : ok[k].i;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s, metric]);

  const crossX = s.crossover ? (() => {
    const idx = s.points.findIndex((p) => String(p.value) === String(s.crossover!.at_value));
    if (idx >= 0) return X(xs[idx]);
    if (numeric && typeof s.crossover!.at_value === "number") return X(tx(s.crossover!.at_value));
    return null;
  })() : null;

  const xTickIdx = s.points.map((_, i) => i).filter((i) => s.points.length <= 12 || i % Math.ceil(s.points.length / 12) === 0);

  return (
    <div ref={ref} className="chart-wrap" style={{ opacity: loading ? 0.55 : 1, transition: "opacity .15s" }}>
      <svg
        width={W}
        height={H}
        role="img"
        aria-label={`${m.label} vs ${s.param_label ?? s.param}`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const mx = e.clientX - r.left;
          let best = 0, bd = Infinity;
          xs.forEach((x, i) => { const d = Math.abs(X(x) - mx); if (d < bd) { bd = d; best = i; } });
          setHover(best);
        }}
      >
        {yt.map((t) => (
          <g key={t}>
            <line x1={padL} x2={W - padR} y1={Y(t)} y2={Y(t)} stroke="var(--grid)" />
            <text x={padL - 8} y={Y(t) + 3.5} textAnchor="end">{fmtNum(t)}</text>
          </g>
        ))}
        {xTickIdx.map((i) => (
          <text key={i} x={X(xs[i])} y={H - padB + 16} textAnchor="middle">{String(s.points[i].value)}</text>
        ))}
        <text className="lbl" x={(padL + W - padR) / 2} y={H - 6} textAnchor="middle">{s.param_label ?? s.param}{useLog ? " (log scale)" : ""}</text>
        <text className="lbl" x={12} y={padT - 8}>{m.label} ({m.unit})</text>

        {crossX != null && (
          <g>
            <line x1={crossX} x2={crossX} y1={padT} y2={H - padB} stroke="var(--warn)" strokeDasharray="4 3" />
            <rect x={crossX > W - 260 ? crossX - 6 - Math.min(250, 7 * (s.crossover!.from.length + s.crossover!.to.length + 14)) : crossX + 4} y={H - padB - 24} width={Math.min(250, 7 * (s.crossover!.from.length + s.crossover!.to.length + 14))} height={16} rx={3} fill="var(--surface-1)" opacity={0.9} />
            <text x={crossX > W - 260 ? crossX - 10 : crossX + 8} y={H - padB - 12} textAnchor={crossX > W - 260 ? "end" : "start"} style={{ fill: "var(--warn)" }}>
              crossover: {s.crossover!.from} → {s.crossover!.to}
            </text>
          </g>
        )}

        {s.compare_points && (
          <>
            <path d={line(s.compare_points)} fill="none" stroke="var(--text-3)" strokeWidth={1.5} strokeDasharray="5 4" />
            {s.compare_points.map((p, i) => {
              const v = val(p);
              const xi = numeric ? xs.findIndex((_, j) => String(s.points[j]?.value) === String(p.value)) : i;
              if (v == null || xi < 0) return null;
              return <circle key={`c${i}`} cx={X(xs[xi])} cy={Y(v)} r={2.5} fill="var(--text-3)" />;
            })}
          </>
        )}

        <path d={line(s.points)} fill="none" stroke="var(--accent)" strokeWidth={2} />
        {s.points.map((p, i) => {
          const v = val(p);
          if (v == null) return null;
          const x = X(xs[i]), y = Y(v);
          if (p.feasible === false) {
            return <path key={i} d={`M${x - 4},${y - 4}L${x + 4},${y + 4}M${x + 4},${y - 4}L${x - 4},${y + 4}`} stroke="var(--bad)" strokeWidth={1.5} />;
          }
          return <circle key={i} cx={x} cy={y} r={hover === i ? 5 : 3.5} fill={catColor(p.binding_category)} stroke="var(--surface-1)" strokeWidth={1.5} />;
        })}

        {knee != null && val(s.points[knee]) != null && (
          <g>
            <circle cx={X(xs[knee])} cy={Y(val(s.points[knee])!)} r={8} fill="none" stroke="var(--text-2)" strokeDasharray="2 2" />
            <text x={X(xs[knee])} y={Y(val(s.points[knee])!) - 13} textAnchor="middle" style={{ fill: "var(--text-2)" }}>knee</text>
          </g>
        )}

        {hover != null && <line x1={X(xs[hover])} x2={X(xs[hover])} y1={padT} y2={H - padB} stroke="var(--border-strong)" />}
      </svg>
      {hover != null && s.points[hover] && (
        <div className="tooltip" style={{ left: Math.min(X(xs[hover]) + 12, W - 220), top: 24 }}>
          <div className="mono" style={{ marginBottom: 3 }}>{s.param_label ?? s.param} = {String(s.points[hover].value)}</div>
          {METRICS.map((mm) => (
            <div key={mm.id} className="row" style={{ justifyContent: "space-between", gap: 14 }}>
              <span className="faint">{mm.short}</span>
              <span className="mono">
                {fmtNum(s.points[hover][mm.id] ?? null)}
                {s.compare_points?.[hover] && <span className="faint"> · A {fmtNum(s.compare_points[hover][mm.id] ?? null)}</span>}
              </span>
            </div>
          ))}
          {s.points[hover].binding_label && (
            <div className="row" style={{ gap: 6, marginTop: 3 }}>
              <span className="swatch" style={{ background: catColor(s.points[hover].binding_category) }} />
              bound by {s.points[hover].binding_label}
            </div>
          )}
          {s.points[hover].feasible === false && <div style={{ color: "var(--bad)", marginTop: 3 }}>infeasible</div>}
        </div>
      )}
      <SweepLegend points={s.points} />
    </div>
  );
}

function SweepLegend({ points }: { points: SweepPoint[] }) {
  const seen = new Map<string, string | null | undefined>();
  for (const p of points) if (p.binding_label && !seen.has(p.binding_label)) seen.set(p.binding_label, p.binding_category);
  if (!seen.size) return null;
  return (
    <div className="chain-legend" style={{ marginTop: 2 }}>
      <span className="faint">Point color = binding leg:</span>
      {[...seen.entries()].map(([l, c]) => (
        <span key={l} className="row" style={{ gap: 5, color: "var(--text-2)" }}><span className="swatch" style={{ background: catColor(c) }} />{l}</span>
      ))}
    </div>
  );
}

// ---------------- roofline ----------------

interface RoofModel {
  peak: number; // FLOP/s
  bw: number; // bytes/s
  points: Array<{ label: string; intensity: number; flops: number; ghost?: boolean }>;
  bwLabel: string;
}

function findNum(obj: unknown, re: RegExp, depth = 0): number | null {
  if (!obj || typeof obj !== "object" || depth > 4) return null;
  for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
    if (re.test(k) && typeof v === "number" && Number.isFinite(v) && v > 0) return v;
  }
  for (const v of Object.values(obj as Record<string, unknown>)) {
    const r = findNum(v, re, depth + 1);
    if (r != null) return r;
  }
  return null;
}

function roofModel(r: EvaluateResponse | null): RoofModel | null {
  if (!r) return null;
  const raw = (r.raw_summary ?? {}) as Record<string, unknown>;
  const given = r.roofline ?? (raw.roofline as EvaluateResponse["roofline"]) ?? null;
  const mem: MemoryRow[] = r.memory_table ?? [];
  const outer = [...mem].filter((m) => m.bandwidth_gb_s).sort((a, b) => (b.capacity_gb ?? 0) - (a.capacity_gb ?? 0))[0];
  const peak = given?.peak_flops ?? findNum(raw, /^peak_(flops|flop_per_s|flops_per_s)$/i) ?? (() => {
    const macs = findNum(raw, /^peak_macs?_per_s$/i);
    return macs ? macs * 2 : null;
  })();
  const bw = given?.bandwidth_bytes_per_s ?? (outer?.bandwidth_gb_s ? outer.bandwidth_gb_s * 1e9 : null) ?? findNum(raw, /^(memory_)?bandwidth_bytes_per_s$/i);
  if (!peak || !bw) return null;
  const pts = [...(given?.points ?? [])];
  const ai = findNum(raw, /^(arithmetic_)?intensity(_flop_per_byte)?$/i);
  const achieved = findNum(raw, /^achieved_flops(_per_s)?$/i);
  if (!pts.length && ai && achieved) pts.push({ label: "this design", intensity: ai, flops: achieved });
  return { peak, bw, points: pts, bwLabel: outer ? `${outer.tier} ${fmtNum(outer.bandwidth_gb_s ?? null)} GB/s` : "memory" };
}

function Roofline({ result, baseline }: { result: EvaluateResponse | null; baseline: EvaluateResponse | null }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const m = roofModel(result);
  const b = baseline ? roofModel(baseline) : null;
  if (!m) {
    return (
      <div ref={ref} className="empty">
        Roofline needs the design's peak compute rate and memory bandwidth; this evaluation didn't report them.
        <br />The memory hierarchy is in the drawer's Memory tab.
      </div>
    );
  }
  const H = 300, padL = 64, padR = 20, padT = 20, padB = 40;
  const W = width;
  const ridge = m.peak / m.bw;
  const xmin = Math.min(ridge / 64, ...m.points.map((p) => p.intensity / 2));
  const xmax = Math.max(ridge * 64, ...m.points.map((p) => p.intensity * 2));
  const ymax = Math.max(m.peak, b?.peak ?? 0) * 2;
  const ymin = Math.min(m.bw * xmin, ...m.points.map((p) => p.flops / 2)) || ymax / 1e4;
  const lx = (v: number) => padL + ((Math.log10(v) - Math.log10(xmin)) / (Math.log10(xmax) - Math.log10(xmin))) * (W - padL - padR);
  const ly = (v: number) => padT + (1 - (Math.log10(v) - Math.log10(ymin)) / (Math.log10(ymax) - Math.log10(ymin))) * (H - padT - padB);
  const roof = (mm: RoofModel) => {
    const r = mm.peak / mm.bw;
    const x0 = Math.max(xmin, ymin / mm.bw);
    return `M${lx(x0)},${ly(mm.bw * x0)}L${lx(r)},${ly(mm.peak)}L${lx(xmax)},${ly(mm.peak)}`;
  };
  const decades = (lo: number, hi: number) => {
    const out: number[] = [];
    for (let e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) out.push(Math.pow(10, e));
    return out;
  };
  const si = (v: number) => {
    const u = [["P", 1e15], ["T", 1e12], ["G", 1e9], ["M", 1e6], ["k", 1e3]] as const;
    for (const [s, f] of u) if (v >= f) return `${fmtNum(v / f)}${s}`;
    return fmtNum(v);
  };
  return (
    <div ref={ref} className="chart-wrap">
      <svg width={W} height={H} role="img" aria-label="Roofline">
        {decades(ymin, ymax).map((t) => (
          <g key={`y${t}`}>
            <line x1={padL} x2={W - padR} y1={ly(t)} y2={ly(t)} stroke="var(--grid)" />
            <text x={padL - 8} y={ly(t) + 3.5} textAnchor="end">{si(t)}</text>
          </g>
        ))}
        {decades(xmin, xmax).map((t) => (
          <g key={`x${t}`}>
            <line x1={lx(t)} x2={lx(t)} y1={padT} y2={H - padB} stroke="var(--grid)" />
            <text x={lx(t)} y={H - padB + 16} textAnchor="middle">{fmtNum(t)}</text>
          </g>
        ))}
        <text className="lbl" x={(padL + W - padR) / 2} y={H - 6} textAnchor="middle">Arithmetic intensity (FLOP/byte)</text>
        <text className="lbl" x={12} y={padT - 6}>FLOP/s</text>
        {b && <path d={roof(b)} fill="none" stroke="var(--text-3)" strokeWidth={1.5} strokeDasharray="5 4" />}
        <path d={roof(m)} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <line x1={lx(ridge)} x2={lx(ridge)} y1={ly(m.peak)} y2={H - padB} stroke="var(--accent)" strokeDasharray="2 3" opacity={0.6} />
        <text x={lx(ridge) + 6} y={H - padB - 6} style={{ fill: "var(--text-2)" }}>ridge {fmtNum(ridge)} FLOP/B</text>
        <text x={W - padR} y={ly(m.peak) - 6} textAnchor="end" style={{ fill: "var(--text-2)" }}>peak {si(m.peak)}FLOP/s</text>
        <text x={lx(Math.max(xmin * 1.5, ymin / m.bw * 1.5))} y={ly(m.bw * Math.max(xmin * 1.5, ymin / m.bw * 1.5)) - 8} style={{ fill: "var(--text-2)" }}>{m.bwLabel}</text>
        {m.points.map((p, i) => (
          <g key={i}>
            <circle cx={lx(p.intensity)} cy={ly(p.flops)} r={4.5} fill="var(--warn)" stroke="var(--surface-1)" strokeWidth={1.5} />
            <text x={lx(p.intensity) + 8} y={ly(p.flops) + 4} style={{ fill: "var(--text)" }}>{p.label}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}
