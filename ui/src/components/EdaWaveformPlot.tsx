import { useMemo, useState } from "react";
import type { FrontierPoint, FrontierSeries, SweepResponse } from "../types";
import { fmtNum } from "../config";
import type { MetricDef } from "../canvasPrompt";

// Classic Cadence ViVA / MATLAB / Perfetto trace colors
const TRACE_COLORS = ["#0B57D0", "#D93025", "#137333", "#9334E6", "#E37400", "#00897B", "#475569"];
const TRACE_COLORS_DARK = ["#60A5FA", "#F87171", "#34D399", "#C084FC", "#FBBF24", "#2DD4BF", "#94A3B8"];

export interface TraceStyle {
  color: string;
  dash: string;
}

export function traceStyleFor(idx: number, dark = false): TraceStyle {
  const pal = dark ? TRACE_COLORS_DARK : TRACE_COLORS;
  const dashes = ["", "5 3", "2 2", "7 2 2 2"];
  return {
    color: pal[idx % pal.length],
    dash: dashes[Math.floor(idx / pal.length) % dashes.length],
  };
}

export function TraceSwatch({ idx, size = 10 }: { idx: number; size?: number }) {
  const st = traceStyleFor(idx, false);
  const cy = size / 2;
  return (
    <svg width={size + 8} height={size} viewBox={`0 0 ${size + 8} ${size}`} className="shrink-0">
      <line x1={0} y1={cy} x2={size + 8} y2={cy} stroke={st.color} strokeWidth={2} strokeDasharray={st.dash || undefined} />
      <rect x={(size + 8) / 2 - 2} y={cy - 2} width={4} height={4} fill={st.color} />
    </svg>
  );
}

function linearAxis(maxVal: number, count = 5): { min: number; max: number; ticks: number[] } {
  if (!Number.isFinite(maxVal) || maxVal <= 0) return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  const raw = maxVal / count;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / pow;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  const step = nice * pow;
  const top = Math.ceil((maxVal * 1.08) / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= top + step * 1e-6; v += step) ticks.push(Number(v.toPrecision(6)));
  return { min: 0, max: top, ticks };
}

function logAxis(vals: number[]): { minExp: number; maxExp: number; major: number[]; minor: number[] } {
  const pos = vals.filter((v) => Number.isFinite(v) && v > 0);
  if (!pos.length) return { minExp: 0, maxExp: 2, major: [1, 10, 100], minor: [] };
  const minExp = Math.floor(Math.log10(Math.min(...pos)));
  const maxExp = Math.max(minExp + 1, Math.ceil(Math.log10(Math.max(...pos) * 1.15)));
  const major: number[] = [];
  const minor: number[] = [];
  for (let e = minExp; e <= maxExp; e++) {
    const base = Math.pow(10, e);
    major.push(Number(base.toPrecision(6)));
    if (e < maxExp) {
      for (const m of [2, 3, 4, 5, 6, 7, 8, 9]) minor.push(Number((base * m).toPrecision(6)));
    }
  }
  return { minExp, maxExp, major, minor };
}

function fmtAxis(v: number): string {
  if (v === 0) return "0";
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(0)}M`;
  if (Math.abs(v) >= 1e3) return `${Number((v / 1e3).toFixed(1))}k`;
  if (Math.abs(v) >= 10) return Number(v.toFixed(1)).toString();
  if (Math.abs(v) >= 1) return Number(v.toFixed(2)).toString();
  return Number(v.toPrecision(2)).toString();
}

// =============================================================================
// 1. Cadence ViVA XL / MATLAB-style Multi-Trace XY Waveform Plot
// =============================================================================

export function EdaScalingPlot({
  series,
  hidden,
  hoverChip,
  onHoverChip,
  onInspectChip,
  metric,
  phase,
}: {
  series: FrontierSeries[];
  hidden: Set<string>;
  hoverChip: string | null;
  onHoverChip: (id: string | null) => void;
  onInspectChip: (pt: FrontierPoint) => void;
  metric: MetricDef;
  phase: string;
}) {
  const [scaleMode, setScaleMode] = useState<"auto" | "loglog" | "logx" | "lin">("auto");
  const [showGrid, setShowGrid] = useState(true);
  const [darkPlot, setDarkPlot] = useState(false);
  const [cursorPt, setCursorPt] = useState<{ sId: string; sShort: string; pt: FrontierPoint; x: number; y: number; color: string } | null>(null);

  const traces = useMemo(
    () =>
      series
        .map((s, idx) => ({
          id: s.id,
          name: s.name,
          short: s.short,
          idx,
          style: traceStyleFor(idx, darkPlot),
          pts: s.points
            .filter((pt) => pt.feasible && pt.interactivity_tps != null && metric.extract(pt, phase) != null)
            .map((pt) => ({ pt, x: Number(pt.interactivity_tps), y: Number(metric.extract(pt, phase)) }))
            .sort((a, b) => a.x - b.x),
        }))
        .filter((s) => !hidden.has(s.id) && s.pts.length > 0),
    [series, hidden, metric, phase, darkPlot],
  );

  const allX = traces.flatMap((t) => t.pts.map((p) => p.x));
  const allY = traces.flatMap((t) => t.pts.map((p) => p.y));
  const posX = allX.filter((v) => v > 0);
  const posY = allY.filter((v) => v > 0);
  const xRatio = posX.length > 1 ? Math.max(...posX) / Math.max(Math.min(...posX), 1e-9) : 1;
  const yRatio = posY.length > 1 ? Math.max(...posY) / Math.max(Math.min(...posY), 1e-9) : 1;

  const useLogX = scaleMode === "loglog" || scaleMode === "logx" ? posX.length > 0 : scaleMode === "lin" ? false : xRatio > 10;
  const useLogY = scaleMode === "loglog" ? posY.length > 0 : scaleMode === "logx" || scaleMode === "lin" ? false : yRatio > 12;

  const xLog = useMemo(() => logAxis(posX), [posX.join(",")]);
  const yLog = useMemo(() => logAxis(posY), [posY.join(",")]);
  const xLin = useMemo(() => linearAxis(Math.max(...allX, 1), 6), [allX.join(",")]);
  const yLin = useMemo(() => linearAxis(Math.max(...allY, 0.1), 5), [allY.join(",")]);

  const W = 820;
  const H = 250;
  const padL = 62;
  const padR = 20;
  const padT = 16;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xAt = (x: number) =>
    useLogX
      ? padL + ((Math.log10(Math.max(x, Math.pow(10, xLog.minExp))) - xLog.minExp) / Math.max(1e-6, xLog.maxExp - xLog.minExp)) * plotW
      : padL + (x / Math.max(xLin.max, 1e-6)) * plotW;

  const yAt = (y: number) =>
    useLogY
      ? padT + plotH - ((Math.log10(Math.max(y, Math.pow(10, yLog.minExp))) - yLog.minExp) / Math.max(1e-6, yLog.maxExp - yLog.minExp)) * plotH
      : padT + plotH - (y / Math.max(yLin.max, 1e-6)) * plotH;

  const bg = darkPlot ? "#0B1017" : "#FFFFFF";
  const frameCol = darkPlot ? "#64748B" : "#111827";
  const majorGrid = darkPlot ? "#1E293B" : "#CBD5E1";
  const minorGrid = darkPlot ? "#131C28" : "#EEF2F6";
  const tickTxt = darkPlot ? "#94A3B8" : "#374151";
  const legendBg = darkPlot ? "rgba(15,23,42,0.9)" : "rgba(255,255,255,0.94)";

  const xMajor = useLogX ? xLog.major : xLin.ticks;
  const yMajor = useLogY ? yLog.major : yLin.ticks;

  const activeScaleLabel = useLogX && useLogY ? "loglog" : useLogX ? "logx" : "lin";

  return (
    <div className="flex flex-col border border-border bg-white">
      {/* ViVA XL Waveform Toolbar */}
      <div className="flex h-7 items-center justify-between border-b border-border bg-[#EDF0F4] px-2 text-[11px]">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-ink">XY Trace: {metric.label} vs. Interactivity</span>
          <span className="font-mono text-[10px] text-ink-subtle">(B=1, 4, 16, 64)</span>
        </div>
        <div className="flex items-center gap-1.5 text-[10.5px]">
          <div className="flex border border-border-strong bg-white">
            {(
              [
                ["loglog", "Log-Log"],
                ["logx", "Log-X"],
                ["lin", "Linear"],
              ] as const
            ).map(([m, lbl]) => {
              const active = scaleMode === m || (scaleMode === "auto" && activeScaleLabel === m);
              return (
                <button
                  key={m}
                  type="button"
                  onClick={() => setScaleMode(m)}
                  className={`px-1.5 py-0.5 ${active ? "bg-rust font-medium text-white" : "text-ink-muted hover:text-ink"}`}
                >
                  {lbl}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={() => setShowGrid((g) => !g)}
            className={`border px-1.5 py-0.5 ${showGrid ? "border-rust bg-rust-soft text-rust" : "border-border-strong bg-white text-ink-muted"}`}
          >
            Grid
          </button>
          <button
            type="button"
            onClick={() => setDarkPlot((d) => !d)}
            className="border border-border-strong bg-white px-1.5 py-0.5 text-ink-muted hover:text-ink"
          >
            {darkPlot ? "Light" : "Dark ViVA"}
          </button>
        </div>
      </div>

      {/* Scientific 4-Sided Boxed SVG Plot */}
      <div className="relative" style={{ backgroundColor: bg }}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-[242px] w-full select-none"
          onMouseLeave={() => { setCursorPt(null); onHoverChip(null); }}
        >
          {/* Minor log gridlines */}
          {showGrid && useLogX && xLog.minor.map((mv) => (
            <line key={`xmn-${mv}`} x1={xAt(mv)} y1={padT} x2={xAt(mv)} y2={padT + plotH} stroke={minorGrid} strokeWidth={0.7} />
          ))}
          {showGrid && useLogY && yLog.minor.map((mv) => (
            <line key={`ymn-${mv}`} x1={padL} y1={yAt(mv)} x2={padL + plotW} y2={yAt(mv)} stroke={minorGrid} strokeWidth={0.7} />
          ))}

          {/* Major gridlines + inward ticks */}
          {xMajor.map((tv) => {
            const xx = xAt(tv);
            return (
              <g key={`xmj-${tv}`}>
                {showGrid && <line x1={xx} y1={padT} x2={xx} y2={padT + plotH} stroke={majorGrid} strokeWidth={0.8} />}
                <line x1={xx} y1={padT + plotH} x2={xx} y2={padT + plotH - 5} stroke={frameCol} strokeWidth={1} />
                <line x1={xx} y1={padT} x2={xx} y2={padT + 4} stroke={frameCol} strokeWidth={0.8} />
                <text x={xx} y={padT + plotH + 14} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill={tickTxt}>
                  {fmtAxis(tv)}
                </text>
              </g>
            );
          })}
          {yMajor.map((tv) => {
            const yy = yAt(tv);
            return (
              <g key={`ymj-${tv}`}>
                {showGrid && <line x1={padL} y1={yy} x2={padL + plotW} y2={yy} stroke={majorGrid} strokeWidth={0.8} />}
                <line x1={padL} y1={yy} x2={padL + 5} y2={yy} stroke={frameCol} strokeWidth={1} />
                <line x1={padL + plotW} y1={yy} x2={padL + plotW - 4} y2={yy} stroke={frameCol} strokeWidth={0.8} />
                <text x={padL - 7} y={yy + 3} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill={tickTxt}>
                  {fmtAxis(tv)}
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={14}
            y={padT + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90, 14, ${padT + plotH / 2})`}
            fontFamily="Inter, sans-serif"
            fontSize="10"
            fontWeight="600"
            fill={tickTxt}
          >
            {metric.unit}
          </text>
          <text x={padL + plotW / 2} y={H - 6} textAnchor="middle" fontFamily="Inter, sans-serif" fontSize="10" fontWeight="600" fill={tickTxt}>
            Interactivity (tok/s/user)
          </text>

          {/* Full-span Oscilloscope / ViVA Crosshair */}
          {cursorPt && (
            <g pointerEvents="none">
              <line x1={xAt(cursorPt.x)} y1={padT} x2={xAt(cursorPt.x)} y2={padT + plotH} stroke={cursorPt.color} strokeWidth={0.9} strokeDasharray="3 2" />
              <line x1={padL} y1={yAt(cursorPt.y)} x2={padL + plotW} y2={yAt(cursorPt.y)} stroke={cursorPt.color} strokeWidth={0.9} strokeDasharray="3 2" />
            </g>
          )}

          {/* Traces */}
          {traces.map((t) => {
            const isDim = Boolean(hoverChip && hoverChip !== t.id);
            const isFocus = hoverChip === t.id;
            const d = t.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xAt(p.x).toFixed(1)},${yAt(p.y).toFixed(1)}`).join(" ");
            return (
              <g key={t.id} opacity={isDim ? 0.2 : 1}>
                <path d={d} fill="none" stroke={t.style.color} strokeWidth={isFocus ? 2.4 : 1.7} strokeDasharray={t.style.dash || undefined} />
                {t.pts.map(({ pt, x, y }) => {
                  const cx = xAt(x);
                  const cy = yAt(y);
                  const isAct = cursorPt?.pt.chip_id === pt.chip_id && cursorPt?.pt.batch === pt.batch;
                  return (
                    <g
                      key={`${t.id}-${pt.batch}`}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => { setCursorPt({ sId: t.id, sShort: t.short, pt, x, y, color: t.style.color }); onHoverChip(t.id); }}
                      onClick={() => onInspectChip(pt)}
                    >
                      <rect
                        x={cx - (isAct ? 3.5 : 2.5)}
                        y={cy - (isAct ? 3.5 : 2.5)}
                        width={isAct ? 7 : 5}
                        height={isAct ? 7 : 5}
                        fill={isAct ? t.style.color : bg}
                        stroke={t.style.color}
                        strokeWidth={1.6}
                      />
                      <circle cx={cx} cy={cy} r={10} fill="transparent" />
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* 4-sided Scientific Frame */}
          <rect x={padL} y={padT} width={plotW} height={plotH} fill="none" stroke={frameCol} strokeWidth={1.1} />

          {/* Classic In-Plot Bordered Scientific Legend (top-left) */}
          {traces.length > 0 && (
            <g transform={`translate(${padL + 10}, ${padT + 8})`}>
              <rect x={0} y={0} width={128} height={traces.length * 15 + 8} fill={legendBg} stroke={majorGrid} strokeWidth={1} />
              {traces.map((t, i) => (
                <g
                  key={`leg-${t.id}`}
                  transform={`translate(6, ${11 + i * 15})`}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => onHoverChip(t.id)}
                  onMouseLeave={() => onHoverChip(null)}
                  onClick={() => t.pts[0] && onInspectChip(t.pts[0].pt)}
                >
                  <line x1={0} y1={0} x2={16} y2={0} stroke={t.style.color} strokeWidth={2} strokeDasharray={t.style.dash || undefined} />
                  <rect x={6} y={-2} width={4} height={4} fill={t.style.color} />
                  <text x={22} y={3} fontFamily="Inter, sans-serif" fontSize="9.5" fontWeight={hoverChip === t.id ? "700" : "500"} fill={tickTxt}>
                    {t.short}
                  </text>
                </g>
              ))}
            </g>
          )}
        </svg>
      </div>

      {/* ViVA Cursor Readout Footer Bar */}
      <div className="flex h-6 items-center justify-between border-t border-border bg-[#F3F4F6] px-2.5 font-mono text-[10.5px] text-ink-muted">
        {cursorPt ? (
          <div className="flex flex-wrap items-center gap-3">
            <span className="font-semibold" style={{ color: cursorPt.color }}>
              {cursorPt.sShort} [B={cursorPt.pt.batch}]
            </span>
            <span>X: <strong className="text-ink">{fmtNum(cursorPt.x, 2)}</strong> tok/s/u</span>
            <span>Y: <strong className="text-ink">{metric.format(cursorPt.y)}</strong></span>
            <span>Tput: <strong className="text-ink">{fmtNum(cursorPt.pt.throughput_tps, 1)}</strong> tok/s</span>
            <span>Pwr: <strong className="text-ink">{fmtNum(cursorPt.pt.power_w, 1)}</strong> W</span>
          </div>
        ) : (
          <span className="text-ink-subtle">Move cursor over any trace point for exact X/Y coordinates · Click point to inspect</span>
        )}
        <span className="text-ink-subtle">{traces.length} traces active</span>
      </div>
    </div>
  );
}

// =============================================================================
// 2. Cadence ViVA / MATLAB-style Single-Chip Parameter Sweep Plot
// =============================================================================

export function EdaSweepPlot({
  sweep,
  metric,
  unit,
}: {
  sweep: SweepResponse;
  metric: "tokens_per_s" | "energy_mj_per_token" | "power_w";
  unit: string;
}) {
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);

  const pts = useMemo(() => {
    const cmpMap = new Map<string, number>();
    for (const cp of sweep.compare_points ?? []) {
      const v = cp[metric];
      if (cp.feasible !== false && typeof v === "number" && Number.isFinite(v)) cmpMap.set(String(cp.value), v);
    }
    return sweep.points.map((pt) => {
      const feasible = pt.feasible !== false;
      const raw = pt[metric];
      const val = feasible && typeof raw === "number" && Number.isFinite(raw) ? raw : null;
      return {
        label: String(pt.value),
        val,
        feasible,
        binding: pt.binding_label ?? "",
        compare: cmpMap.get(String(pt.value)),
      };
    });
  }, [sweep, metric]);

  const W = 780;
  const H = 236;
  const padL = 62;
  const padR = 24;
  const padT = 18;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const vals = pts.flatMap((p) => [p.val, p.compare]).filter((v): v is number => v != null);
  const yAx = linearAxis(Math.max(...vals, 1), 4);
  const xAt = (i: number) => (pts.length <= 1 ? padL + plotW / 2 : padL + (i / (pts.length - 1)) * plotW);
  const yAt = (v: number) => padT + plotH - (v / Math.max(yAx.max, 1e-6)) * plotH;

  let pathD = "";
  let down = false;
  pts.forEach((p, i) => {
    if (p.val == null) { down = false; return; }
    pathD += `${down ? "L" : "M"}${xAt(i).toFixed(1)},${yAt(p.val).toFixed(1)} `;
    down = true;
  });

  const cur = cursorIdx != null ? pts[cursorIdx] : null;

  return (
    <div className="flex flex-col border border-border bg-white">
      <div className="flex h-6 items-center justify-between border-b border-border bg-[#EDF0F4] px-2 text-[11px]">
        <span className="font-semibold text-ink">Parameter Sweep: {unit} vs. {sweep.param_label || sweep.param}</span>
        {(() => {
          const k = pts.find((p, i) => i > 0 && p.binding && pts[i - 1].binding && p.binding !== pts[i - 1].binding);
          return k ? <span className="font-mono text-[10px] text-rust">Transition @ {k.label}</span> : null;
        })()}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-[226px] w-full select-none" onMouseLeave={() => setCursorIdx(null)}>
        {yAx.ticks.map((tv) => {
          const yy = yAt(tv);
          return (
            <g key={tv}>
              <line x1={padL} y1={yy} x2={padL + plotW} y2={yy} stroke="#CBD5E1" strokeWidth={0.8} />
              <line x1={padL} y1={yy} x2={padL + 5} y2={yy} stroke="#111827" strokeWidth={1} />
              <text x={padL - 7} y={yy + 3} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#374151">
                {fmtAxis(tv)}
              </text>
            </g>
          );
        })}

        {pts.map((p, i) => {
          const xx = xAt(i);
          return (
            <g key={`xt-${p.label}`}>
              <line x1={xx} y1={padT} x2={xx} y2={padT + plotH} stroke="#EEF2F6" strokeWidth={0.8} />
              <line x1={xx} y1={padT + plotH} x2={xx} y2={padT + plotH - 5} stroke="#111827" strokeWidth={1} />
              <text x={xx} y={padT + plotH + 14} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill="#374151">
                {p.label}
              </text>
            </g>
          );
        })}

        {cursorIdx != null && (
          <line x1={xAt(cursorIdx)} y1={padT} x2={xAt(cursorIdx)} y2={padT + plotH} stroke="#0B57D0" strokeWidth={0.9} strokeDasharray="3 2" />
        )}

        {pathD && <path d={pathD} fill="none" stroke="#0B57D0" strokeWidth={2} />}

        {pts.map((p, i) => {
          const cx = xAt(i);
          const cy = p.val != null ? yAt(p.val) : padT + plotH - 8;
          return (
            <g key={`pt-${i}`} style={{ cursor: "pointer" }} onMouseEnter={() => setCursorIdx(i)}>
              {p.val != null ? (
                <rect x={cx - 3} y={cy - 3} width={6} height={6} fill={cursorIdx === i ? "#0B57D0" : "#FFFFFF"} stroke="#0B57D0" strokeWidth={1.6} />
              ) : (
                <g stroke="#C5221F" strokeWidth={1.6}>
                  <line x1={cx - 3.5} y1={cy - 3.5} x2={cx + 3.5} y2={cy + 3.5} />
                  <line x1={cx + 3.5} y1={cy - 3.5} x2={cx - 3.5} y2={cy + 3.5} />
                </g>
              )}
              <circle cx={cx} cy={cy} r={12} fill="transparent" />
            </g>
          );
        })}

        <rect x={padL} y={padT} width={plotW} height={plotH} fill="none" stroke="#111827" strokeWidth={1.1} />
        <text x={padL + plotW / 2} y={H - 6} textAnchor="middle" fontFamily="Inter, sans-serif" fontSize="10" fontWeight="600" fill="#374151">
          {sweep.param_label || sweep.param}
        </text>
      </svg>

      <div className="flex h-6 items-center justify-between border-t border-border bg-[#F3F4F6] px-2.5 font-mono text-[10.5px] text-ink-muted">
        {cur ? (
          <span>
            {sweep.param_label || sweep.param} = <strong className="text-ink">{cur.label}</strong>
            {" · "}
            {cur.val != null ? <strong className="text-rust">{fmtNum(cur.val, 2)} {unit}</strong> : <strong className="text-bad">Infeasible (OOM)</strong>}
            {cur.binding && <span className="text-ink-subtle"> · Bound: {cur.binding}</span>}
          </span>
        ) : (
          <span className="text-ink-subtle">Hover any sweep point for exact readout</span>
        )}
      </div>
    </div>
  );
}
