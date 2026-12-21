import { useMemo, useState } from "react";
import type { FrontierPoint, FrontierSeries, SweepResponse } from "../types";
import { fmtNum } from "../config";
import type { MetricDef } from "../canvasPrompt";

// Curated instrument palette × dash patterns × marker shapes = scalable to dozens of designs
const PALETTE = ["#C2532A", "#1F1A17", "#3D5A6C", "#2D7A4F", "#B86B1A", "#6E3B52", "#7C5840"];
const DASHES = ["", "6 3", "2 3", "8 3 2 3"];
export type MarkerShape = "circle" | "square" | "diamond" | "triangle" | "cross" | "ring";
const SHAPES: MarkerShape[] = ["circle", "square", "diamond", "triangle", "cross", "ring"];

export interface SeriesStyle {
  color: string;
  dash: string;
  shape: MarkerShape;
}

export function seriesStyleFor(idx: number, isCustom = false): SeriesStyle {
  if (isCustom) return { color: "#C2532A", dash: "", shape: "diamond" };
  return {
    color: PALETTE[idx % PALETTE.length],
    dash: DASHES[Math.floor(idx / PALETTE.length) % DASHES.length],
    shape: SHAPES[idx % SHAPES.length],
  };
}

export function SeriesGlyph({ style, size = 10 }: { style: SeriesStyle; size?: number }) {
  const c = size / 2;
  const r = size * 0.34;
  return (
    <svg width={size + 10} height={size} viewBox={`0 0 ${size + 10} ${size}`} className="shrink-0">
      <line
        x1={0}
        y1={c}
        x2={size + 10}
        y2={c}
        stroke={style.color}
        strokeWidth={1.8}
        strokeDasharray={style.dash || undefined}
      />
      <MarkerSvg shape={style.shape} cx={c + 5} cy={c} r={r} color={style.color} filled />
    </svg>
  );
}

function MarkerSvg({
  shape,
  cx,
  cy,
  r,
  color,
  filled = false,
}: {
  shape: MarkerShape;
  cx: number;
  cy: number;
  r: number;
  color: string;
  filled?: boolean;
}) {
  const fill = filled ? color : "#FFFFFF";
  if (shape === "square") {
    return <rect x={cx - r} y={cy - r} width={r * 2} height={r * 2} fill={fill} stroke={color} strokeWidth={1.7} />;
  }
  if (shape === "diamond") {
    const d = r * 1.25;
    return <polygon points={`${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`} fill={fill} stroke={color} strokeWidth={1.7} />;
  }
  if (shape === "triangle") {
    const d = r * 1.25;
    return <polygon points={`${cx},${cy - d} ${cx + d},${cy + d * 0.85} ${cx - d},${cy + d * 0.85}`} fill={fill} stroke={color} strokeWidth={1.7} />;
  }
  if (shape === "cross") {
    const d = r * 1.1;
    return (
      <g stroke={color} strokeWidth={1.9} strokeLinecap="square">
        <line x1={cx - d} y1={cy} x2={cx + d} y2={cy} />
        <line x1={cx} y1={cy - d} x2={cx} y2={cy + d} />
      </g>
    );
  }
  if (shape === "ring") {
    return (
      <g>
        <circle cx={cx} cy={cy} r={r * 1.1} fill="#FFFFFF" stroke={color} strokeWidth={1.7} />
        <circle cx={cx} cy={cy} r={r * 0.42} fill={color} />
      </g>
    );
  }
  return <circle cx={cx} cy={cy} r={r} fill={fill} stroke={color} strokeWidth={1.7} />;
}

function niceTicks(maxVal: number, count = 4): { top: number; ticks: number[] } {
  if (!Number.isFinite(maxVal) || maxVal <= 0) return { top: 1, ticks: [0, 0.5, 1] };
  const rawStep = maxVal / count;
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const frac = rawStep / pow;
  const niceFrac = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 5 ? 5 : 10;
  const step = niceFrac * pow;
  const top = Math.ceil((maxVal * 1.08) / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= top + step * 1e-6; v += step) {
    ticks.push(Number(v.toPrecision(6)));
  }
  return { top, ticks };
}

function fmtTick(v: number): string {
  if (v === 0) return "0";
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(v % 1000 === 0 ? 0 : 1)}k`;
  if (Math.abs(v) >= 100) return Math.round(v).toString();
  if (Math.abs(v) >= 10) return Number(v.toFixed(1)).toString();
  return Number(v.toFixed(2)).toString();
}

// ---------------------------------------------------------------------------
// 1. Instrument Sweep Plot (Single-Chip Parameter Sweep)
// ---------------------------------------------------------------------------

export function InstrumentSweepChart({
  sweep,
  metric,
  unit,
}: {
  sweep: SweepResponse;
  metric: "tokens_per_s" | "energy_mj_per_token" | "power_w";
  unit: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const pts = useMemo(
    () =>
      sweep.points.map((pt, i) => {
        const rawVal = pt[metric];
        const feasible = pt.feasible !== false && rawVal != null && Number.isFinite(Number(rawVal));
        return {
          xLabel: String(pt.value),
          feasible,
          value: feasible ? Number(rawVal) : null,
          compare: sweep.compare_points?.[i]?.feasible !== false && sweep.compare_points?.[i]?.[metric] != null
            ? Number(sweep.compare_points[i][metric])
            : undefined,
          binding: pt.binding_label ?? "",
          refusal: (pt as { refusal_reason?: string | null }).refusal_reason ?? null,
        };
      }),
    [sweep, metric],
  );

  // Visual regime bands grouped by consecutive identical binding_label (feasible points only)
  const regimes = useMemo(() => {
    const out: Array<{ label: string; start: number; end: number }> = [];
    for (let i = 0; i < pts.length; i++) {
      if (!pts[i].feasible) continue;
      const lbl = pts[i].binding;
      if (!lbl) continue;
      if (out.length && out[out.length - 1].label === lbl) {
        out[out.length - 1].end = i;
      } else {
        out.push({ label: lbl, start: i, end: i });
      }
    }
    return out;
  }, [pts]);

  const firstInfeasibleIdx = useMemo(() => pts.findIndex((p) => !p.feasible), [pts]);

  const W = 680;
  const H = 264;
  const padL = 56;
  const padR = 24;
  const padT = 32;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxY = Math.max(
    ...pts.map((p) => p.value ?? 0),
    ...pts.map((p) => p.compare ?? 0),
    1e-6,
  );
  const { top: yTop, ticks: yTicks } = niceTicks(maxY, 4);

  const xInset = 16;
  const xAt = (i: number) =>
    pts.length <= 1 ? padL + plotW / 2 : padL + xInset + (i / (pts.length - 1)) * (plotW - xInset * 2);
  const yAt = (v: number) => padT + plotH - (v / yTop) * plotH;

  // Build segmented path skipping infeasible points (never drop to 0)
  const mainPath = useMemo(() => {
    let d = "";
    let penDown = false;
    for (let i = 0; i < pts.length; i++) {
      const v = pts[i].value;
      if (v == null) {
        penDown = false;
        continue;
      }
      d += `${penDown ? "L" : "M"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)} `;
      penDown = true;
    }
    return d.trim();
  }, [pts, yTop]);

  const hasCompare = pts.some((p) => p.compare !== undefined);
  const comparePath = useMemo(() => {
    if (!hasCompare) return "";
    let d = "";
    let penDown = false;
    for (let i = 0; i < pts.length; i++) {
      const v = pts[i].compare;
      if (v == null) {
        penDown = false;
        continue;
      }
      d += `${penDown ? "L" : "M"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)} `;
      penDown = true;
    }
    return d.trim();
  }, [pts, hasCompare, yTop]);

  const fmtPointVal = (v: number) => (v >= 100 ? Math.round(v).toString() : v >= 10 ? v.toFixed(1) : v.toFixed(2));

  const paramLabel = (sweep.param_label || sweep.param).toUpperCase();
  const hoverPt = hoverIdx != null ? pts[hoverIdx] : null;

  return (
    <div className="relative overflow-hidden rounded-xl border-[1.5px] border-ink bg-[#FCFBF9] bg-dot-grid">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block h-[264px] w-full select-none"
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <pattern id="regimeHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="8" stroke="#E4DACB" strokeWidth="1.5" />
          </pattern>
        </defs>

        {/* Regime shading bands & inline regime titles */}
        {regimes.length > 1 && regimes.map((reg, ri) => {
          const x0 = ri === 0 ? padL : (xAt(reg.start - 1) + xAt(reg.start)) / 2;
          const x1 = ri === regimes.length - 1 ? padL + plotW : (xAt(reg.end) + xAt(reg.end + 1)) / 2;
          const midX = (x0 + x1) / 2;
          return (
            <g key={`${reg.label}-${ri}`}>
              {ri % 2 === 1 && (
                <rect x={x0} y={padT} width={Math.max(0, x1 - x0)} height={plotH} fill="url(#regimeHatch)" opacity={0.55} />
              )}
              {ri > 0 && (
                <line x1={x0} y1={padT} x2={x0} y2={padT + plotH} stroke="#1F1A17" strokeWidth={1.1} strokeDasharray="3 3" />
              )}
              <text
                x={midX}
                y={padT + 13}
                textAnchor="middle"
                fontFamily="JetBrains Mono, monospace"
                fontSize="9"
                fontWeight="700"
                fill={ri === 0 ? "#5C5248" : "#C2532A"}
                letterSpacing="0.06em"
              >
                {reg.label.toUpperCase()}
              </text>
            </g>
          );
        })}
        {regimes.length === 1 && (
          <text
            x={padL + plotW - 4}
            y={padT + 12}
            textAnchor="end"
            fontFamily="JetBrains Mono, monospace"
            fontSize="9"
            fontWeight="700"
            fill="#8D8175"
            letterSpacing="0.06em"
          >
            BOUND: {regimes[0].label.toUpperCase()}
          </text>
        )}

        {/* Horizontal hairlines & Y ticks */}
        {yTicks.map((tv) => {
          const yy = yAt(tv);
          return (
            <g key={tv}>
              <line x1={padL} y1={yy} x2={padL + plotW} y2={yy} stroke="#E8DFD3" strokeWidth={1} strokeDasharray={tv === 0 ? undefined : "2 4"} />
              <line x1={padL - 4} y1={yy} x2={padL} y2={yy} stroke="#1F1A17" strokeWidth={1.3} />
              <text x={padL - 8} y={yy + 3.5} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#5C5248">
                {fmtTick(tv)}
              </text>
            </g>
          );
        })}

        {/* Crisp ink axes */}
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1F1A17" strokeWidth={1.5} />
        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#1F1A17" strokeWidth={1.5} />

        {/* Axis units — clean, compact, no clutter */}
        <text x={padL} y={padT - 11} fontFamily="JetBrains Mono, monospace" fontSize="9.5" fontWeight="700" fill="#1F1A17" letterSpacing="0.06em">
          {unit.toUpperCase()}
        </text>
        <text x={padL + plotW} y={H - 7} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fontWeight="700" fill="#8D8175" letterSpacing="0.06em">
          {paramLabel}
        </text>

        {/* X ticks */}
        {pts.map((p, i) => {
          const xx = xAt(i);
          return (
            <g key={`${p.xLabel}-${i}`}>
              <line x1={xx} y1={padT + plotH} x2={xx} y2={padT + plotH + 4} stroke="#1F1A17" strokeWidth={1.3} />
              <text x={xx} y={padT + plotH + 17} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="10" fontWeight={hoverIdx === i ? "700" : "500"} fill={hoverIdx === i ? "#C2532A" : "#5C5248"}>
                {p.xLabel}
              </text>
            </g>
          );
        })}

        {/* Infeasible zone shading (instead of falsely plotting 0) */}
        {firstInfeasibleIdx > 0 && (() => {
          const x0 = (xAt(firstInfeasibleIdx - 1) + xAt(firstInfeasibleIdx)) / 2;
          const w = Math.max(0, padL + plotW - x0);
          return (
            <g>
              <rect x={x0} y={padT} width={w} height={plotH} fill="url(#regimeHatch)" opacity={0.7} />
              <line x1={x0} y1={padT} x2={x0} y2={padT + plotH} stroke="#B8382B" strokeWidth={1.2} strokeDasharray="3 3" />
              <text
                x={x0 + w / 2}
                y={padT + plotH / 2}
                textAnchor="middle"
                fontFamily="JetBrains Mono, monospace"
                fontSize="9.5"
                fontWeight="700"
                fill="#B8382B"
                letterSpacing="0.06em"
              >
                EXCEEDS CAPACITY
              </text>
            </g>
          );
        })()}

        {/* Baseline comparison polyline */}
        {hasCompare && (
          <>
            <path d={comparePath} fill="none" stroke="#8D8175" strokeWidth={1.6} strokeDasharray="5 3" />
            {pts.map((p, i) =>
              p.compare != null ? (
                <rect
                  key={`cmp-${i}`}
                  x={xAt(i) - 2.5}
                  y={yAt(p.compare) - 2.5}
                  width={5}
                  height={5}
                  fill="#FFFFFF"
                  stroke="#8D8175"
                  strokeWidth={1.3}
                />
              ) : null,
            )}
          </>
        )}

        {/* Main crisp polyline — zero gradient fade, breaks cleanly at infeasible points */}
        {mainPath && <path d={mainPath} fill="none" stroke="#C2532A" strokeWidth={2.2} strokeLinejoin="miter" />}

        {/* Hover crosshair */}
        {hoverIdx != null && hoverPt && (
          <line x1={xAt(hoverIdx)} y1={padT} x2={xAt(hoverIdx)} y2={padT + plotH} stroke={hoverPt.feasible ? "#C2532A" : "#B8382B"} strokeWidth={1} strokeDasharray="2 2" opacity={0.6} />
        )}

        {/* Data markers + direct value labels */}
        {pts.map((p, i) => {
          const cx = xAt(i);
          const active = hoverIdx === i;
          if (!p.feasible || p.value == null) {
            const cy = padT + plotH - 8;
            return (
              <g key={`pt-${i}`}>
                <g stroke="#B8382B" strokeWidth={active ? 2 : 1.5} opacity={active ? 1 : 0.7}>
                  <line x1={cx - 3.5} y1={cy - 3.5} x2={cx + 3.5} y2={cy + 3.5} />
                  <line x1={cx + 3.5} y1={cy - 3.5} x2={cx - 3.5} y2={cy + 3.5} />
                </g>
                <rect
                  x={cx - (plotW / Math.max(pts.length, 2)) / 2}
                  y={padT}
                  width={plotW / Math.max(pts.length, 2)}
                  height={plotH}
                  fill="transparent"
                  style={{ cursor: "crosshair" }}
                  onMouseEnter={() => setHoverIdx(i)}
                />
              </g>
            );
          }
          const cy = yAt(p.value);
          const showVal = pts.length <= 8 || i === 0 || i === pts.length - 1 || active;
          return (
            <g key={`pt-${i}`}>
              <circle
                cx={cx}
                cy={cy}
                r={active ? 5 : 3.8}
                fill={active ? "#C2532A" : "#FFFFFF"}
                stroke="#C2532A"
                strokeWidth={2}
              />
              {showVal && (
                <text
                  x={i === 0 ? cx + 4 : i === pts.length - 1 ? cx - 4 : cx}
                  y={Math.max(padT + 22, cy - 10)}
                  textAnchor={i === 0 ? "start" : i === pts.length - 1 ? "end" : "middle"}
                  fontFamily="JetBrains Mono, monospace"
                  fontSize="9.5"
                  fontWeight="700"
                  fill={active ? "#C2532A" : "#1F1A17"}
                  stroke="#FCFBF9"
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  {fmtPointVal(p.value)}
                </text>
              )}
              {/* Invisible wide hit column */}
              <rect
                x={cx - (plotW / Math.max(pts.length, 2)) / 2}
                y={padT}
                width={plotW / Math.max(pts.length, 2)}
                height={plotH}
                fill="transparent"
                style={{ cursor: "crosshair" }}
                onMouseEnter={() => setHoverIdx(i)}
              />
            </g>
          );
        })}
      </svg>

      {/* Dedicated instrument status strip (never overlaps regime labels or curve) */}
      <div className="flex min-h-[28px] items-center justify-between gap-2 border-t border-dashed border-border-strong bg-surface/90 px-3 py-1 font-mono text-[10px]">
        {hoverPt ? (
          hoverPt.feasible && hoverPt.value != null ? (
            <>
              <span className="font-semibold text-ink">
                {sweep.param_label || sweep.param} = <strong className="text-rust">{hoverPt.xLabel}</strong>
                <span className="mx-1.5 text-ink-subtle">·</span>
                <strong className="text-rust">{fmtPointVal(hoverPt.value)} {unit}</strong>
              </span>
              {hoverPt.binding && <span className="truncate text-ink-muted">{hoverPt.binding}</span>}
            </>
          ) : (
            <span className="truncate font-semibold text-bad">
              {sweep.param_label || sweep.param} = {hoverPt.xLabel} · Infeasible (exceeds physical memory capacity)
            </span>
          )
        ) : (
          <span className="text-ink-subtle">Hover any point for exact readout</span>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 2. Instrument Multi-Design Scaling Plot (Arbitrary Series Count)
// ---------------------------------------------------------------------------

export function InstrumentScalingChart({
  series,
  hidden,
  metric,
  phase,
  hoverChip,
  onHoverChip,
  onInspectChip,
}: {
  series: FrontierSeries[];
  hidden: Set<string>;
  metric: MetricDef;
  phase: string;
  hoverChip: string | null;
  onHoverChip: (id: string | null) => void;
  onInspectChip: (pt: FrontierPoint) => void;
}) {
  const [hoverPt, setHoverPt] = useState<FrontierPoint | null>(null);

  const visibleSeries = useMemo(
    () =>
      series
        .map((s, idx) => ({
          ...s,
          style: seriesStyleFor(idx, s.id === "__custom"),
          pts: s.points
            .filter((pt) => pt.feasible && pt.interactivity_tps != null && metric.extract(pt, phase) != null)
            .map((pt) => ({
              pt,
              x: Number(pt.interactivity_tps),
              y: Number(metric.extract(pt, phase)),
            }))
            .sort((a, b) => a.x - b.x),
        }))
        .filter((s) => !hidden.has(s.id) && s.pts.length > 0),
    [series, hidden, metric, phase],
  );

  const W = 760;
  const H = 290;
  const padL = 58;
  const padR = 112; // room for direct inline series labels
  const padT = 26;
  const padB = 40;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allX = visibleSeries.flatMap((s) => s.pts.map((p) => p.x));
  const allY = visibleSeries.flatMap((s) => s.pts.map((p) => p.y));
  const { top: xTop, ticks: xTicks } = niceTicks(Math.max(...allX, 1), 5);
  const { top: yTop, ticks: yTicks } = niceTicks(Math.max(...allY, 0.1), 4);

  const xAt = (x: number) => padL + (x / xTop) * plotW;
  const yAt = (y: number) => padT + plotH - (y / yTop) * plotH;

  // Collision-avoiding inline end labels (so arbitrary # of designs remain legible without color hunting)
  const endLabels = useMemo(() => {
    const raw = visibleSeries.map((s) => {
      const last = s.pts[s.pts.length - 1];
      return {
        id: s.id,
        short: s.short,
        style: s.style,
        pt: last.pt,
        ax: xAt(last.x),
        ay: yAt(last.y),
        ly: yAt(last.y),
      };
    });
    raw.sort((a, b) => a.ay - b.ay);
    const minGap = 14;
    for (let i = 1; i < raw.length; i++) {
      if (raw[i].ly - raw[i - 1].ly < minGap) {
        raw[i].ly = raw[i - 1].ly + minGap;
      }
    }
    // Clamp inside bottom bound
    for (let i = raw.length - 1; i >= 0; i--) {
      const maxY = padT + plotH - 4;
      if (raw[i].ly > maxY) raw[i].ly = maxY;
      if (i > 0 && raw[i].ly - raw[i - 1].ly < minGap) {
        raw[i - 1].ly = Math.max(padT + 8, raw[i].ly - minGap);
      }
    }
    return raw;
  }, [visibleSeries, xTop, yTop]);

  return (
    <div className="relative overflow-hidden rounded-xl border-[1.5px] border-ink bg-[#FCFBF9] bg-dot-grid">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block h-[290px] w-full select-none"
        onMouseLeave={() => { setHoverPt(null); onHoverChip(null); }}
      >
        {/* Hairline engineering grid */}
        {yTicks.map((tv) => {
          const yy = yAt(tv);
          return (
            <g key={`y-${tv}`}>
              <line x1={padL} y1={yy} x2={padL + plotW} y2={yy} stroke="#E8DFD3" strokeWidth={1} strokeDasharray={tv === 0 ? undefined : "2 4"} />
              <line x1={padL - 4} y1={yy} x2={padL} y2={yy} stroke="#1F1A17" strokeWidth={1.3} />
              <text x={padL - 8} y={yy + 3.5} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#5C5248">
                {fmtTick(tv)}
              </text>
            </g>
          );
        })}
        {xTicks.map((tv) => {
          const xx = xAt(tv);
          return (
            <g key={`x-${tv}`}>
              <line x1={xx} y1={padT} x2={xx} y2={padT + plotH} stroke="#E8DFD3" strokeWidth={1} strokeDasharray={tv === 0 ? undefined : "2 4"} />
              <line x1={xx} y1={padT + plotH} x2={xx} y2={padT + plotH + 4} stroke="#1F1A17" strokeWidth={1.3} />
              <text x={xx} y={padT + plotH + 17} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="10" fill="#5C5248">
                {fmtTick(tv)}
              </text>
            </g>
          );
        })}

        {/* Crisp ink axes */}
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1F1A17" strokeWidth={1.5} />
        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#1F1A17" strokeWidth={1.5} />

        {/* Axis units */}
        <text x={padL} y={padT - 9} fontFamily="JetBrains Mono, monospace" fontSize="9.5" fontWeight="700" fill="#1F1A17" letterSpacing="0.06em">
          {metric.unit.toUpperCase()}
        </text>
        <text x={padL + plotW} y={H - 7} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fontWeight="700" fill="#8D8175" letterSpacing="0.06em">
          INTERACTIVITY (TOK/S/USER)
        </text>

        {/* Series polylines + distinct geometric markers (hovered series paints on top) */}
        {[...visibleSeries].sort((a, b) => (a.id === hoverChip ? 1 : b.id === hoverChip ? -1 : 0)).map((s) => {
          const isFocus = hoverChip === s.id;
          const isDim = Boolean(hoverChip && hoverChip !== s.id);
          const strokeCol = isFocus ? "#C2532A" : s.style.color;
          const d = s.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xAt(p.x).toFixed(1)},${yAt(p.y).toFixed(1)}`).join(" ");
          return (
            <g key={s.id} opacity={isDim ? 0.2 : 1} style={{ transition: "opacity 120ms ease" }}>
              <path
                d={d}
                fill="none"
                stroke={strokeCol}
                strokeWidth={isFocus ? 2.6 : 1.9}
                strokeDasharray={s.style.dash || undefined}
                strokeLinejoin="miter"
              />
              {s.pts.map(({ pt, x, y }) => {
                const cx = xAt(x);
                const cy = yAt(y);
                const ptActive = hoverPt?.chip_id === pt.chip_id && hoverPt?.batch === pt.batch;
                return (
                  <g
                    key={`${s.id}-${pt.batch}`}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={() => { setHoverPt(pt); onHoverChip(s.id); }}
                    onClick={() => onInspectChip(pt)}
                  >
                    <MarkerSvg shape={s.style.shape} cx={cx} cy={cy} r={ptActive ? 5 : 3.8} color={strokeCol} filled={isFocus || ptActive} />
                    {isFocus && (
                      <text
                        x={cx}
                        y={Math.max(padT + 12, cy - 9)}
                        textAnchor="middle"
                        fontFamily="JetBrains Mono, monospace"
                        fontSize="8.5"
                        fontWeight="700"
                        fill="#C2532A"
                        stroke="#FCFBF9"
                        strokeWidth={3}
                        paintOrder="stroke"
                      >
                        B{pt.batch}
                      </text>
                    )}
                    <circle cx={cx} cy={cy} r={10} fill="transparent" />
                  </g>
                );
              })}
            </g>
          );
        })}

        {/* Direct inline end labels */}
        {endLabels.map((lbl) => {
          const isFocus = hoverChip === lbl.id;
          const isDim = Boolean(hoverChip && hoverChip !== lbl.id);
          const col = isFocus ? "#C2532A" : lbl.style.color;
          const tx = padL + plotW + 10;
          return (
            <g
              key={`lbl-${lbl.id}`}
              opacity={isDim ? 0.22 : 1}
              style={{ cursor: "pointer", transition: "opacity 120ms ease" }}
              onMouseEnter={() => onHoverChip(lbl.id)}
              onClick={() => onInspectChip(lbl.pt)}
            >
              <line x1={lbl.ax + 5} y1={lbl.ay} x2={tx - 3} y2={lbl.ly} stroke={col} strokeWidth={0.9} strokeDasharray="2 2" opacity={0.65} />
              <text
                x={tx}
                y={lbl.ly + 3}
                fontFamily="JetBrains Mono, monospace"
                fontSize="9.5"
                fontWeight="700"
                fill={col}
              >
                {lbl.short}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Crisp hover readout */}
      {hoverPt && (() => {
        const yv = metric.extract(hoverPt, phase);
        return (
          <div className="pointer-events-none absolute top-2.5 right-3 rounded-lg border-[1.5px] border-ink bg-surface px-2.5 py-1.5 font-mono text-[10.5px] text-ink shadow-[2px_2px_0_#1F1A17]">
            <span className="font-bold text-rust">{hoverPt.chip_short} · B={hoverPt.batch}</span>
            <span className="text-ink-subtle"> · </span>
            <span>{fmtNum(hoverPt.interactivity_tps, 1)} t/s/u</span>
            {yv != null && (
              <>
                <span className="text-ink-subtle"> · </span>
                <span>{metric.format(yv)}</span>
              </>
            )}
            <span className="text-ink-subtle"> · </span>
            <span>{fmtNum(hoverPt.power_w, 0)} W</span>
          </div>
        );
      })()}
    </div>
  );
}
