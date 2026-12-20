import { useMemo, useState } from "react";
import type { BindingSegment, EnergyRow, EvaluateResponse, MemoryRow, SweepPoint, SweepResponse } from "../types";
import { fmtNum } from "../config";
import { catColor, useElementWidth } from "../util";

export type ChartView = "step" | "energy" | "sweep" | "roofline";
type Metric = "tokens_per_s" | "energy_mj_per_token" | "power_w";

const VIEWS: Array<{ id: ChartView; label: string }> = [
  { id: "sweep", label: "Sweep" },
  { id: "step", label: "Step" },
  { id: "energy", label: "Energy" },
  { id: "roofline", label: "Roofline" },
];

const METRICS: Array<{ id: Metric; short: string; label: string; unit: string }> = [
  { id: "tokens_per_s", short: "tok/s", label: "Throughput", unit: "tok/s" },
  { id: "energy_mj_per_token", short: "mJ/tok", label: "Energy", unit: "mJ/tok" },
  { id: "power_w", short: "W", label: "Power", unit: "W" },
];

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

export function ChartPanel(p: PanelProps) {
  const [metric, setMetric] = useState<Metric>("tokens_per_s");
  return (
    <section className="card">
      <div className="card-head">
        <div className="seg-ctrl">
          {VIEWS.map((v) => (
            <button key={v.id} type="button" className={p.view === v.id ? "on" : ""} onClick={() => p.setView(v.id)}>
              {v.label}
            </button>
          ))}
        </div>
        <span className="spacer" />
        {p.view === "sweep" && (
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <div className="seg-ctrl">
              {METRICS.map((m) => (
                <button key={m.id} type="button" className={metric === m.id ? "on" : ""} onClick={() => setMetric(m.id)}>
                  {m.short}
                </button>
              ))}
            </div>
            {p.sweepParam && <button type="button" className="btn sm ghost" onClick={p.onClearSweep}>Clear</button>}
          </div>
        )}
      </div>

      <div className="card-body" style={{ minHeight: 300 }}>
        {p.view === "sweep" && (
          p.sweepLoading ? <div className="empty">Running sweep across parameter range…</div>
            : p.sweepError ? <div className="banner bad">{p.sweepError}</div>
              : p.sweep?.points?.length ? <SweepChart sweep={p.sweep} metric={metric} />
                : <div className="empty">Click the sweep icon on any assumption knob to plot its curve.</div>
        )}

        {p.view === "step" && (
          <BarList
            rows={(p.result?.binding_chain ?? []).slice(0, 8).map((c: BindingSegment) => ({
              key: c.id,
              label: c.label,
              value: c.time_ms ?? c.share_pct,
              share: c.share_pct,
              unit: c.time_ms != null ? "ms" : "%",
              color: catColor(c.category),
            }))}
            onSelect={p.onSelectSegment}
          />
        )}

        {p.view === "energy" && (
          <BarList
            rows={(p.result?.energy_breakdown ?? []).slice(0, 8).map((e: EnergyRow, i: number) => ({
              key: `${e.label}-${i}`,
              label: e.label,
              value: e.mj_per_token,
              share: e.share_pct ?? 0,
              unit: "mJ/tok",
              color: i === 0 ? "#C2532A" : i === 1 ? "#D97736" : i === 2 ? "#8C5A3C" : "#B5835A",
            }))}
          />
        )}

        {p.view === "roofline" && <RooflineChart result={p.result} />}
      </div>
    </section>
  );
}

function BarList({
  rows, onSelect,
}: {
  rows: Array<{ key: string; label: string; value: number; share: number; unit: string; color: string }>;
  onSelect?: (k: string) => void;
}) {
  if (!rows.length) return <div className="empty">Breakdown appears after evaluation.</div>;
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <div className="col" style={{ gap: 12 }}>
      {rows.map((r) => (
        <div
          key={r.key}
          onClick={() => onSelect?.(r.key)}
          style={{ cursor: onSelect ? "pointer" : "default", display: "flex", flexDirection: "column", gap: 5 }}
        >
          <div className="row" style={{ justifyContent: "space-between", fontSize: 13 }}>
            <span style={{ fontWeight: 500 }}>{r.label}</span>
            <span className="mono faint">
              {fmtNum(r.value, 2)} {r.unit} {r.share > 0 ? `(${fmtNum(r.share, 1)}%)` : ""}
            </span>
          </div>
          <div style={{ height: 10, borderRadius: 999, background: "var(--bg-subtle)", overflow: "hidden" }}>
            <div style={{ width: `${Math.max((r.value / max) * 100, 1.5)}%`, height: "100%", borderRadius: 999, background: r.color }} />
          </div>
        </div>
      ))}
    </div>
  );
}

function SweepChart({ sweep, metric }: { sweep: SweepResponse; metric: Metric }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const meta = METRICS.find((m) => m.id === metric)!;
  const h = 276;
  const pad = { l: 58, r: 24, t: 28, b: 42 };
  const pw = Math.max(width - pad.l - pad.r, 180);
  const ph = h - pad.t - pad.b;

  const pts = sweep.points;
  const cmp = sweep.compare_points ?? [];
  const val = (p: SweepPoint) => Number(p[metric] ?? 0);
  const allVals = [...pts.map(val), ...cmp.map(val)].filter((v) => Number.isFinite(v) && v >= 0);
  const yMax = Math.max(...allVals, 1) * 1.12;
  const xAt = (i: number) => pad.l + (pts.length <= 1 ? pw / 2 : (i / (pts.length - 1)) * pw);
  const yAt = (v: number) => pad.t + ph - (v / yMax) * ph;

  const path = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xAt(i)} ${yAt(val(p))}`).join(" ");
  const area = `${path} L ${xAt(pts.length - 1)} ${pad.t + ph} L ${xAt(0)} ${pad.t + ph} Z`;
  const cmpPath = cmp.length === pts.length ? cmp.map((p, i) => `${i === 0 ? "M" : "L"} ${xAt(i)} ${yAt(val(p))}`).join(" ") : "";

  const kneeIdx = sweep.crossover ? pts.findIndex((p) => String(p.value) === String(sweep.crossover!.at_value)) : -1;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMax * f);

  return (
    <div ref={ref} style={{ width: "100%" }}>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 6, flexWrap: "wrap" }}>
        <span style={{ fontSize: 13, fontWeight: 600 }}>
          {meta.label} ({meta.unit}) vs. {sweep.param_label || sweep.param}
        </span>
        {sweep.crossover && (
          <span className="pill explicit">
            Knee at {String(sweep.crossover.at_value)}: {sweep.crossover.from} → {sweep.crossover.to}
          </span>
        )}
      </div>

      <svg className="chart-svg" width={width} height={h} viewBox={`0 0 ${width} ${h}`}>
        <defs>
          <linearGradient id="rustFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#C2532A" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#C2532A" stopOpacity="0.01" />
          </linearGradient>
        </defs>

        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={pad.l} x2={pad.l + pw} y1={yAt(t)} y2={yAt(t)} stroke="#EAE2D6" strokeDasharray={i === 0 ? undefined : "3 4"} />
            <text x={pad.l - 10} y={yAt(t) + 4} textAnchor="end" fontSize="11" fill="#8D8175" className="mono-tick">
              {fmtNum(t, t >= 100 ? 0 : 1)}
            </text>
          </g>
        ))}

        {kneeIdx >= 0 && (
          <g>
            <line x1={xAt(kneeIdx)} x2={xAt(kneeIdx)} y1={pad.t} y2={pad.t + ph} stroke="#C2532A" strokeDasharray="4 4" strokeOpacity="0.6" />
            <text x={xAt(kneeIdx)} y={pad.t - 8} textAnchor="middle" fontSize="11" fontWeight="600" fill="#C2532A">
              knee ({String(pts[kneeIdx].value)})
            </text>
          </g>
        )}

        <path d={area} fill="url(#rustFill)" />
        {cmpPath && <path d={cmpPath} fill="none" stroke="#8D8175" strokeWidth="2" strokeDasharray="5 4" />}
        <path d={path} fill="none" stroke="#C2532A" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />

        {pts.map((p, i) => {
          const cx = xAt(i);
          const cy = yAt(val(p));
          const isHov = hover === i;
          return (
            <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} style={{ cursor: "pointer" }}>
              <circle cx={cx} cy={cy} r={isHov ? 6 : 4} fill={isHov ? "#C2532A" : "#FFFFFF"} stroke="#C2532A" strokeWidth="2.2" />
              <text x={cx} y={pad.t + ph + 20} textAnchor="middle" fontSize="11" fill="#5C5248" className="mono-tick">
                {String(p.value)}
              </text>
              {isHov && (
                <g transform={`translate(${Math.min(Math.max(cx - 70, pad.l), width - 160)}, ${Math.max(cy - 44, 6)})`}>
                  <rect width="144" height="34" rx="8" fill="#1F1A17" />
                  <text x="10" y="15" fontSize="11" fontWeight="600" fill="#FAF7F2" className="mono-tick">
                    {fmtNum(val(p), 1)} {meta.unit}
                  </text>
                  <text x="10" y="27" fontSize="10" fill="#D6C8B6">
                    {p.binding_label?.slice(0, 22) || ""}
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function RooflineChart({ result }: { result: EvaluateResponse | null }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const data = useMemo(() => {
    const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
    const mem: MemoryRow[] = result?.memory_table ?? [];
    const bw = mem.reduce((m, r) => Math.max(m, Number(r.bandwidth_gb_s ?? 0)), 0);
    const peak = Number((raw.peak_tflops ?? raw.peak_flops_tflops ?? 0));
    if (!bw || !peak) return null;
    return { bw, peak, ridge: (peak * 1e3) / bw };
  }, [result]);

  if (!data) {
    return (
      <div className="empty">
        Roofline envelope requires both peak compute (TFLOP/s) and memory bandwidth (GB/s) in the active report.
      </div>
    );
  }

  const h = 250;
  const pad = { l: 58, r: 24, t: 24, b: 36 };
  const pw = Math.max(width - pad.l - pad.r, 180);
  const ph = h - pad.t - pad.b;
  const xMin = -1, xMax = 3.5;
  const yMin = -1, yMax = Math.ceil(Math.log10(data.peak * 1.5));
  const lx = (v: number) => pad.l + ((Math.log10(v) - xMin) / (xMax - xMin)) * pw;
  const ly = (v: number) => pad.t + ph - ((Math.log10(v) - yMin) / (yMax - yMin)) * ph;

  const p0 = `${lx(0.1)},${ly(Math.max(0.1 * data.bw / 1e3, 0.1))}`;
  const pRidge = `${lx(data.ridge)},${ly(data.peak)}`;
  const pEnd = `${lx(Math.pow(10, xMax))},${ly(data.peak)}`;

  return (
    <div ref={ref} style={{ width: "100%" }}>
      <svg className="chart-svg" width={width} height={h} viewBox={`0 0 ${width} ${h}`}>
        <polyline points={`${p0} ${pRidge} ${pEnd}`} fill="none" stroke="#C2532A" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx={lx(data.ridge)} cy={ly(data.peak)} r="5" fill="#FFFFFF" stroke="#C2532A" strokeWidth="2.2" />
        <text x={lx(data.ridge) + 8} y={ly(data.peak) + 14} fontSize="11" fontWeight="600" fill="#C2532A" className="mono-tick">
          ridge {fmtNum(data.ridge, 1)} FLOP/B · {fmtNum(data.peak, 1)} TFLOP/s
        </text>
      </svg>
    </div>
  );
}
