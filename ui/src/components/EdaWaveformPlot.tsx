import { partName } from "../labels";
import { useLayoutEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import type { FrontierPoint, FrontierSeries, SweepResponse, SweepValue } from "../types";
import { fmtNum } from "../config";
import { nearestPoint, tipPosition } from "../chartTip";
import { frontierEdge, logAxis, placeLabels } from "../plotLayout";
import { baselineGap, limitOf } from "../feasibility";
import type { SweepMetric } from "../parameters";
import { LimitBadge } from "./Banners";
import type { MetricDef } from "../canvasPrompt";
import { useElementSize, useElementWidth } from "../util";
import { Button, EmptyNote, Segmented, cn, pressable } from "./ui/primitives";

/* ------------------------------------------------------------------------ */
/* Palette + shared helpers                                                  */
/* ------------------------------------------------------------------------ */

const PALETTE_SIZE = 7;
const DASHES = ["", "5 3", "2 2", "7 2 2 2"];

/** Categorical series color from the --s1..--s7 tokens (theme-aware). Past seven, the hues repeat in a clearly different shade. */
export function seriesColor(idx: number): string {
  const hue = `var(--s${(idx % PALETTE_SIZE) + 1})`;
  const cycle = Math.floor(idx / PALETTE_SIZE) % 3;
  return cycle === 0 ? hue : `color-mix(in oklab, ${hue} ${cycle === 1 ? "55%, var(--ink)" : "50%, var(--bg)"})`;
}

function seriesDash(idx: number): string {
  return DASHES[Math.floor(idx / PALETTE_SIZE) % DASHES.length];
}

export function TraceSwatch({ idx, size = 10 }: { idx: number; size?: number }) {
  const w = size + 6;
  const cy = size / 2;
  return (
    <svg width={w} height={size} viewBox={`0 0 ${w} ${size}`} className="shrink-0" aria-hidden>
      <line x1={0} y1={cy} x2={w} y2={cy} style={{ stroke: seriesColor(idx) }} strokeWidth={2} strokeDasharray={seriesDash(idx) || undefined} />
      <circle cx={w / 2} cy={cy} r={2.5} style={{ fill: seriesColor(idx) }} />
    </svg>
  );
}

export function linearAxis(minVal: number, maxVal: number, count = 5): { min: number; max: number; ticks: number[] } {
  const lo = Math.min(0, minVal);
  const hi = maxVal;
  if (!Number.isFinite(hi) || hi <= lo) return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  const raw = (hi - lo) / count;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / pow;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  const step = nice * pow;
  const bottom = Math.floor(lo / step) * step;
  const top = Math.ceil((hi * 1.06) / step) * step;
  const ticks: number[] = [];
  for (let v = bottom; v <= top + step * 1e-6; v += step) ticks.push(Number(v.toPrecision(6)));
  return { min: bottom, max: top, ticks };
}

/** Axis tick label — never emits JS exponent strings like "1e+1". */
function fmtAxis(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e9) return `${Number((v / 1e9).toFixed(1))}G`;
  if (a >= 1e6) return `${Number((v / 1e6).toFixed(1))}M`;
  if (a >= 1e3) return `${Number((v / 1e3).toFixed(1))}k`;
  if (a >= 10) return String(Number(v.toFixed(1)));
  if (a >= 1) return String(Number(v.toFixed(2)));
  if (a >= 1e-3) return String(Number(v.toFixed(Math.min(6, Math.max(2, 1 - Math.floor(Math.log10(a)))))));
  const exp = Math.floor(Math.log10(a));
  return `${Number((v / Math.pow(10, exp)).toFixed(1))}×10${toSup(exp)}`;
}

function toSup(n: number): string {
  const map: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  return String(n).split("").map((c) => map[c] ?? c).join("");
}

/** Auto until the reader picks one: logarithmic when values span more than about a decade. */
type ScaleMode = "auto" | "log" | "lin";

/** Marks the scale in use, whether it was picked or automatic. */
function ScaleToggle({ log, onChange }: { log: boolean; onChange: (m: ScaleMode) => void }) {
  return <Segmented ariaLabel="Axis scale" value={log ? "log" : "lin"} onChange={onChange} options={[{ value: "log", label: "Log" }, { value: "lin", label: "Linear" }]} />;
}

function PlotFrame({ title, sub, toolbar, children, legend }: { title: ReactNode; sub?: ReactNode; toolbar?: ReactNode; children: ReactNode; legend?: ReactNode }) {
  return (
    <div className="flex flex-col">
      <div className="flex min-h-9 flex-wrap items-center justify-between gap-2 pb-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
          <div className="flex min-w-0 items-center text-[12px] font-medium text-ink">{title}</div>
          {sub && <span className="truncate text-[11px] text-ink-3">{sub}</span>}
        </div>
        {toolbar && <div className="flex items-center gap-2">{toolbar}</div>}
      </div>
      {children}
      {legend && <div className="flex min-h-6 items-center gap-4 pt-1 text-[11px] text-ink-2">{legend}</div>}
    </div>
  );
}

/** What a log axis leaves out. Drawing those values on its lowest line would state a number they do not have. */
function omittedNote(count: number): string {
  return count ? `${count} value${count === 1 ? "" : "s"} at or below zero not shown on the log scale` : "";
}

/** Metric formats shorten tok/s to fit table cells; the readout has room for it. */
const fullUnit = (text: string) => text.replace(/ \//, " tok/s/").replace(/ t\/s$/, " tok/s");

interface TipText {
  title: ReactNode;
  value?: ReactNode;
  rows: Array<[string, ReactNode]>;
  note?: ReactNode;
}

export const TIP_BOX = "pointer-events-none flex w-max flex-col gap-1 rounded-md border border-rule-strong bg-raised px-2.5 py-2 text-[11px] text-ink-2 shadow-[0_4px_16px_rgba(0,0,0,0.14)]";

export function TipBody({ title, value, rows, note }: TipText) {
  return (
    <>
      <div className="flex items-center gap-1.5 font-medium text-ink">{title}</div>
      {value && <div className="num text-[13px] leading-5 font-medium text-ink">{value}</div>}
      {rows.length > 0 && (
        <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
          {rows.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-ink-3">{k}</dt>
              <dd className="num m-0 text-right text-ink">{v}</dd>
            </div>
          ))}
        </dl>
      )}
      {note && <div className="text-ink-3">{note}</div>}
    </>
  );
}

/** Readout beside the point it describes, kept inside the plot. */
function ChartTip({ x, y, plotW, plotH, ...text }: { x: number; y: number; plotW: number; plotH: number } & TipText) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const next = { width: el.offsetWidth, height: el.offsetHeight };
    setSize((cur) => (cur && cur.width === next.width && cur.height === next.height ? cur : next));
  });
  const at = tipPosition(x, y, size ?? { width: 0, height: 0 }, { width: plotW, height: plotH });
  return (
    <div
      ref={ref}
      aria-hidden
      className={cn("absolute z-[2]", TIP_BOX)}
      style={{ ...at, maxWidth: Math.min(260, plotW), visibility: size ? "visible" : "hidden" }}
    >
      <TipBody {...text} />
    </div>
  );
}

const TICK_FONT = { fontFamily: "JetBrains Mono, ui-monospace, monospace", fontSize: 10 } as const;
const LABEL_FONT = { fontFamily: "Inter, sans-serif", fontSize: 11 } as const;

/* ------------------------------------------------------------------------ */
/* 1. The designs of a comparison against each other                         */
/* ------------------------------------------------------------------------ */

const NAME_W = 6.3, VALUE_W = 6.7, LABEL_H = 14;
const FRONTIER_W = 13;

const linePath = (pts: Array<{ x: number; y: number }>) => pts.map((q, i) => `${i ? "L" : "M"}${q.x.toFixed(1)},${q.y.toFixed(1)}`).join("");

/**
 * Each design's operating points: how fast it is for one user against the plotted metric. The solid dot is the point the
 * design's table row describes. The table beside the chart is its legend, so hovering either one highlights both.
 */
export function EdaScalingPlot({
  series, hidden, hoverChip, onHoverChip, onInspectChip, metric, phase, colorIndex, shownBatch, axisMenu, onPlotThroughput,
}: {
  series: FrontierSeries[];
  hidden: Set<string>;
  hoverChip: string | null;
  onHoverChip: (id: string | null) => void;
  onInspectChip: (pt: FrontierPoint) => void;
  metric: MetricDef;
  phase: string;
  /** Color slot of a design, shared with its table row. */
  colorIndex: (id: string) => number;
  /** The batch a design's table row describes. */
  shownBatch: (id: string) => number | null;
  /** Names the Y axis and changes it. */
  axisMenu: ReactNode;
  /** Plot the metric that every design with a result has. */
  onPlotThroughput: () => void;
}) {
  const [mode, setMode] = useState<ScaleMode>("auto");
  const [cursorAt, setCursorAt] = useState<{ sId: string; batch: number } | null>(null);
  const [boxRef, { width: W, height: H }] = useElementSize<HTMLDivElement>({ width: 640, height: 360 });

  const traces = useMemo(
    () =>
      series
        .map((s) => ({
          id: s.id,
          short: s.short,
          idx: colorIndex(s.id),
          pts: s.points
            .filter((pt) => pt.feasible && pt.interactivity_tps != null && metric.extract(pt, phase) != null)
            .map((pt) => ({ pt, x: Number(pt.interactivity_tps), y: Number(metric.extract(pt, phase)) }))
            .filter((q) => Number.isFinite(q.x) && Number.isFinite(q.y))
            .sort((a, b) => a.x - b.x),
        }))
        .filter((s) => !hidden.has(s.id) && s.pts.length > 0),
    [series, hidden, metric, phase, colorIndex],
  );
  // The table says which designs cannot run. That a design runs and still has no curve is said here.
  const unreported = useMemo(
    () => series.filter((s) => !hidden.has(s.id) && s.points.some((pt) => pt.feasible) && !traces.some((t) => t.id === s.id)).map((s) => s.short),
    [series, hidden, traces],
  );
  const name = metric.label.replace(/ \(.*/, "");
  const wrongPhase = metric.phase && metric.phase !== phase ? `${name} only applies to ${metric.phase}.` : null;
  const xLabel = phase === "prefill" ? "Prompt tokens per second for each request" : "Tokens per second for each user";

  const allX = traces.flatMap((t) => t.pts.map((p) => p.x));
  const allY = traces.flatMap((t) => t.pts.map((p) => p.y));
  const posX = allX.filter((v) => v > 0);
  const posY = allY.filter((v) => v > 0);
  const span = (v: number[]) => (v.length > 1 ? Math.max(...v) / Math.max(Math.min(...v), 1e-12) : 1);
  const autoLogX = posX.length === allX.length && span(posX) > 10;
  const autoLogY = posY.length === allY.length && span(posY) > 12;
  const logX = mode === "log" ? posX.length > 0 : mode === "lin" ? false : autoLogX;
  const logY = mode === "log" ? posY.length > 0 : mode === "lin" ? false : autoLogY;

  const xLog = logAxis(posX);
  const yLog = logAxis(posY);
  const xLin = linearAxis(Math.min(0, ...allX), Math.max(0, ...allX), Math.max(3, Math.min(7, Math.round(W / 90))));
  const yLin = linearAxis(Math.min(0, ...allY), Math.max(0, ...allY), Math.max(3, Math.min(8, Math.round(H / 64))));
  const xAxis = logX ? xLog : xLin, yAxis = logY ? yLog : yLin;

  const padL = 46, padR = 18, padT = 10, padB = 40;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);
  const along = (v: number, a: { min: number; max: number }, log: boolean) =>
    log ? Math.log10(Math.max(v, a.min) / a.min) / Math.log10(a.max / a.min) : (v - a.min) / Math.max(a.max - a.min, 1e-12);
  const xAt = (x: number) => padL + along(x, xAxis, logX) * plotW;
  const yAt = (y: number) => padT + plotH - along(y, yAxis, logY) * plotH;

  const drawn = (q: { x: number; y: number }) => (!logX || q.x > 0) && (!logY || q.y > 0);
  const placedTraces = traces.map((t) => ({ ...t, at: t.pts.filter(drawn).map((q) => ({ ...q, px: xAt(q.x), py: yAt(q.y) })) }));
  const omitted = traces.reduce((n, t) => n + t.pts.filter((q) => !drawn(q)).length, 0);

  // Only a design with something drawn can stand out. Pointing at any other row leaves the curves as they are.
  const focusId = hoverChip != null && placedTraces.some((t) => t.id === hoverChip && t.at.length > 0) ? hoverChip : null;

  // What the compared designs can reach together. One design has no frontier but itself, and a share of energy has no better end.
  const curves = placedTraces.map((t) => t.at.map((q) => ({ x: q.px, y: q.py })));
  const edge = curves.length > 1 && metric.unit !== "%" ? frontierEdge(curves, metric.higherIsBetter) : [];
  const onEdge = (q: { px: number; py: number }) => edge.some((e) => Math.abs(e.x - q.px) < 0.01 && Math.abs(e.y - q.py) < 0.01);

  // The fastest design gets its label first; hovering never moves the labels.
  const labelled = placedTraces
    .flatMap((t) => { const q = t.at.find((r) => r.pt.batch === shownBatch(t.id)) ?? t.at[0]; return q ? [{ t, q, value: metric.format(q.y).replace(/ ?(\/W|t\/s|J|ms)$/, "") }] : []; })
    .sort((a, b) => (b.q.pt.throughput_tps ?? 0) - (a.q.pt.throughput_tps ?? 0));
  const labels = placeLabels(
    labelled.map(({ t, q, value }) => ({ id: t.id, x: q.px, y: q.py, w: t.short.length * NAME_W + value.length * VALUE_W + 6, h: LABEL_H })),
    curves.flat(),
    curves,
    { x: padL + 2, y: padT, w: plotW + padR - 4, h: plotH },
    edge,
  );

  // Looked up again on every render, so a readout never outlives the values it was opened on.
  const cursorTrace = placedTraces.find((t) => t.id === cursorAt?.sId);
  const cursorPoint = cursorTrace?.at.find((q) => q.pt.batch === cursorAt?.batch);
  const cursor = cursorTrace && cursorPoint ? { ...cursorPoint, sId: cursorTrace.id, short: cursorTrace.short, idx: cursorTrace.idx } : null;
  const clearCursor = () => { setCursorAt(null); onHoverChip(null); };
  const snap = (e: ReactMouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const near = nearestPoint(placedTraces.flatMap((t) => t.at.map((q) => ({ sId: t.id, pt: q.pt, px: q.px, py: q.py }))), e.clientX - box.left, e.clientY - box.top);
    if (near?.sId === cursorAt?.sId && near?.pt.batch === cursorAt?.batch) return near;
    if (!near) { if (cursorAt) clearCursor(); return near; }
    setCursorAt({ sId: near.sId, batch: near.pt.batch });
    onHoverChip(near.sId);
    return near;
  };

  const notes = [
    unreported.length ? `No ${metric.shortLabel} reported for ${unreported.join(", ")}` : "",
    omittedNote(omitted),
  ].filter(Boolean).join(" · ");

  return (
    <div className="@container flex h-full min-h-0 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-3 pr-3 pl-2">
        {axisMenu}
        <div className="ml-auto flex min-w-0 items-center gap-3 text-[11px] whitespace-nowrap text-ink-3">
          {traces.length > 0 && <span className="inline-flex items-center gap-1.5 @max-[600px]:hidden"><Dot solid /> in the table</span>}
          {traces.length > 0 && <span className="inline-flex items-center gap-1.5 @max-[600px]:hidden"><Dot /> other batches</span>}
          {edge.length > 1 && (
            <span className="inline-flex items-center gap-1.5 @max-[440px]:hidden" title={`The best ${name.toLowerCase()} any of these designs reaches at each speed or faster`}>
              <svg width="18" height="8" aria-hidden><line x1="4" x2="14" y1="4" y2="4" className="stroke-ink" strokeWidth={8} strokeLinecap="round" opacity={0.16} /></svg> Pareto frontier
            </span>
          )}
          {traces.length > 0 && <ScaleToggle log={logX || logY} onChange={setMode} />}
        </div>
      </div>
      <div ref={boxRef} className="relative min-h-0 flex-1 overflow-hidden">
        {!traces.length ? (
          <div className="flex h-full flex-col items-center justify-center">
            <EmptyNote className="py-1">
              {wrongPhase ?? (unreported.length ? `No ${metric.shortLabel} value reported for ${unreported.join(", ")}.`
                : series.length && series.every((s) => hidden.has(s.id)) ? "Every design is hidden. Click a color key in the table to show it."
                : "No design in the table has results for this workload.")}
            </EmptyNote>
            {unreported.length > 0 && metric.id !== "throughput_tps" && (
              <Button variant="ghost" size="sm" className="text-accent hover:text-accent" onClick={onPlotThroughput}>Plot throughput instead</Button>
            )}
          </div>
        ) : (
          <svg width={W} height={H} className="absolute inset-0 block select-none" onMouseMove={snap} onMouseLeave={clearCursor} onClick={(e) => { const near = snap(e); if (near) onInspectChip(near.pt); }} style={{ cursor: cursor ? "pointer" : undefined }} role="group" aria-label={`${metric.label} against ${xLabel.toLowerCase()}`}>
            <g className="stroke-rule" strokeWidth={1} shapeRendering="crispEdges">
              {logX && xLog.minor.map((v) => <line key={`xm${v}`} x1={xAt(v)} x2={xAt(v)} y1={padT} y2={padT + plotH} opacity={0.5} />)}
              {logY && yLog.minor.map((v) => <line key={`ym${v}`} x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} opacity={0.5} />)}
              {(logX ? xLog.major : xLin.ticks).map((v) => <line key={`x${v}`} x1={xAt(v)} x2={xAt(v)} y1={padT} y2={padT + plotH} />)}
              {(logY ? yLog.major : yLin.ticks).map((v) => <line key={`y${v}`} x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} />)}
            </g>
            {(logX ? xLog.major : xLin.ticks).map((v) => <text key={v} x={xAt(v)} y={padT + plotH + 15} textAnchor="middle" className="fill-ink-3" style={TICK_FONT}>{fmtAxis(v)}</text>)}
            {(logY ? yLog.major : yLin.ticks).map((v) => <text key={v} x={padL - 7} y={yAt(v) + 3.5} textAnchor="end" className="fill-ink-3" style={TICK_FONT}>{fmtAxis(v)}</text>)}
            <path d={`M${padL},${padT}V${padT + plotH}H${padL + plotW}`} fill="none" className="stroke-rule-strong" strokeWidth={1} shapeRendering="crispEdges" />
            <text x={padL + plotW} y={H - 8} textAnchor="end" className="fill-ink-2" style={LABEL_FONT}>{xLabel}</text>

            {/* Not one more line among the lines: a wide mark behind the stretches of curve that lead. */}
            {edge.length > 1 && <path d={linePath(edge)} fill="none" className="stroke-ink" strokeWidth={FRONTIER_W} strokeLinecap="round" strokeLinejoin="round" opacity={0.09} />}

            {cursor && (
              <path d={`M${cursor.px},${cursor.py}V${padT + plotH}M${cursor.px},${cursor.py}H${padL}`} className="stroke-ink-3" strokeWidth={1} strokeDasharray="2 3" pointerEvents="none" />
            )}

            {placedTraces.map((t) => {
              const focus = focusId === t.id;
              const col = seriesColor(t.idx);
              const shown = shownBatch(t.id);
              return (
                <g key={t.id} opacity={focusId && !focus ? 0.16 : 1} style={{ transition: "opacity 120ms" }}>
                  <path d={linePath(t.at.map((q) => ({ x: q.px, y: q.py })))} fill="none" style={{ stroke: col }} strokeWidth={focus ? 2.5 : 2} strokeDasharray={seriesDash(t.idx) || undefined} strokeLinejoin="round" />
                  {t.at.map(({ pt, x, y, px, py }, i) => {
                    const solid = pt.batch === shown;
                    const active = cursor?.sId === t.id && cursor.pt.batch === pt.batch;
                    return (
                      <g
                        key={pt.batch}
                        role="button"
                        {...pressable(() => onInspectChip(pt))}
                        // One tab stop for each curve; the arrow keys walk its batches.
                        tabIndex={solid || (i === 0 && !t.at.some((q) => q.pt.batch === shown)) ? 0 : -1}
                        onKeyUp={(e) => {
                          const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
                          if (step) (e.currentTarget.parentElement?.querySelectorAll<SVGGElement>('[role="button"]')[i + step])?.focus();
                        }}
                        aria-label={`${t.short}, batch ${pt.batch}: ${fullUnit(metric.format(y))} at ${fmtNum(x, 2)} tok/s. Inspect.`}
                        onFocus={() => { setCursorAt({ sId: t.id, batch: pt.batch }); onHoverChip(t.id); }}
                        onBlur={clearCursor}
                      >
                        <circle cx={px} cy={py} r={(solid ? 5 : 3.5) + (active ? 1.5 : 0)} style={solid || active ? { fill: col, stroke: "var(--bg)" } : { fill: "var(--bg)", stroke: col }} strokeWidth={solid || active ? 2 : 1.75} />
                      </g>
                    );
                  })}
                </g>
              );
            })}

            {/* Names over the curves they belong to; the halo keeps them readable where a line passes behind. */}
            <g pointerEvents="none" style={{ ...LABEL_FONT, paintOrder: "stroke" }} className="stroke-bg" strokeWidth={3} strokeLinejoin="round">
              {labelled.map(({ t, value }) => {
                const spot = labels.get(t.id);
                if (!spot) return null;
                const x = spot.x + (spot.anchor === "end" ? spot.w : spot.anchor === "middle" ? spot.w / 2 : 0);
                return (
                  <text key={t.id} x={x} y={spot.y + 11} textAnchor={spot.anchor} opacity={focusId && focusId !== t.id ? 0 : 1} style={{ transition: "opacity 120ms" }}>
                    <tspan className="fill-ink font-medium">{t.short}</tspan>
                    <tspan dx={5} className="num fill-ink-2">{value}</tspan>
                  </text>
                );
              })}
              {/* The batch behind each dot of the curve in focus. The readout says it for the dot it stands beside. */}
              {placedTraces.filter((t) => t.id === focusId).flatMap((t) => t.at.filter((q) => cursor?.sId !== t.id || cursor.pt.batch !== q.pt.batch).map((q) => {
                const solid = q.pt.batch === shownBatch(t.id), name = labels.get(t.id);
                // Above its dot, or beside it where the design's name is above.
                const beside = solid && name && name.y < q.py - name.h && q.px - padL > 60;
                return (
                  <text key={`${t.id}${q.pt.batch}`} x={q.px - (beside ? 9 : 0)} y={q.py + (beside ? 3.5 : -9)} textAnchor={beside ? "end" : "middle"} className="fill-ink-2" style={TICK_FONT}>
                    {solid ? "batch " : ""}{q.pt.batch}
                  </text>
                );
              }))}
            </g>
          </svg>
        )}
        {/* Beside the axis title, which is set right. */}
        {notes && traces.length > 0 && <div className="absolute bottom-[3px] left-3 truncate text-[11px] text-ink-3" style={{ maxWidth: W - xLabel.length * 5.7 - 50 }} title={notes}>{notes}</div>}
        {cursor && (
          <ChartTip
            x={cursor.px}
            y={cursor.py}
            plotW={W}
            plotH={H}
            title={<><TraceSwatch idx={cursor.idx} size={8} /><span className="truncate">{cursor.short}</span><span className="num ml-auto pl-2 font-normal text-ink-3">batch {cursor.pt.batch}</span></>}
            value={fullUnit(metric.format(cursor.y))}
            rows={[
              [phase === "prefill" ? "Per request" : "Per user", `${fmtNum(cursor.x, 1)} tok/s`],
              ...(metric.id === "throughput_tps" ? [] : [["Throughput", `${fmtNum(cursor.pt.throughput_tps, 1)} tok/s`] as [string, ReactNode]]),
              ...(cursor.pt.energy_j_per_token != null && metric.id !== "energy_j_per_token" ? [["Energy", `${fmtNum(cursor.pt.energy_j_per_token * 1000, 1)} mJ/tok`] as [string, ReactNode]] : []),
              ...(cursor.pt.binding_label ? [["Limited by", <span className="font-sans">{partName(cursor.pt.binding_label)}</span>] as [string, ReactNode]] : []),
            ]}
            note={onEdge(cursor) ? "On the Pareto frontier" : undefined}
          />
        )}
      </div>
    </div>
  );
}

/** Key for a point of the chart: solid is the one the table lists. */
function Dot({ solid }: { solid?: boolean }) {
  return (
    <svg width="10" height="10" aria-hidden>
      <circle cx="5" cy="5" r={solid ? 4 : 3.5} className={solid ? "fill-ink-3" : "fill-bg stroke-ink-3"} strokeWidth={solid ? 0 : 1.5} />
    </svg>
  );
}

/* ------------------------------------------------------------------------ */
/* 2. Single-design parameter sweep (Inspect → Sweep tab)                    */
/* ------------------------------------------------------------------------ */

export function EdaSweepPlot({
  sweep,
  metric,
  unit,
  title,
  toolbar,
  baseline,
  current,
  cursor,
  onCursor,
  onUse,
  nameOf,
  height: H,
}: {
  sweep: SweepResponse;
  metric: SweepMetric;
  unit: string;
  /** Names the swept setting, and changes it. */
  title: ReactNode;
  toolbar?: ReactNode;
  /** Name of the design the dashed line shows. */
  baseline?: string | null;
  /** The point the design is at now, drawn solid. */
  current: number;
  /** The point under the pointer, here or in the table. */
  cursor: number | null;
  onCursor: (i: number | null) => void;
  /** Make a point's value the design's own. */
  onUse?: (i: number) => void;
  nameOf: (v: SweepValue) => string;
  height: number;
}) {
  const [mode, setMode] = useState<ScaleMode>("auto");
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();

  const pts = useMemo(() => {
    const cmp = new Map<string, number>();
    for (const cp of sweep.compare_points ?? []) {
      const v = cp[metric];
      if (cp.feasible !== false && typeof v === "number" && Number.isFinite(v)) cmp.set(String(cp.value), v);
    }
    return sweep.points.map((pt) => {
      const raw = pt[metric];
      const feasible = pt.feasible !== false;
      return {
        label: nameOf(pt.value),
        val: feasible && typeof raw === "number" && Number.isFinite(raw) ? raw : null,
        limit: feasible ? null : limitOf(pt),
        /** Why there is no point here, for a value that is not ruled out. */
        blank: pt.pending ? "Evaluating…" : "No value reported",
        binding: pt.binding_label ? partName(pt.binding_label) : "",
        compare: cmp.get(String(pt.value)) ?? null,
      };
    });
  }, [sweep, metric, nameOf]);

  const hasCompare = pts.some((p) => p.compare != null);
  const gap = baselineGap(sweep.compare_points ?? []);
  const vals = pts.flatMap((p) => [p.val, p.compare]).filter((v): v is number => v != null);
  const pos = vals.filter((v) => v > 0);
  const autoLog = pos.length === vals.length && pos.length > 1 && Math.max(...pos) / Math.min(...pos) > 12;
  const useLog = mode === "log" ? pos.length > 0 : mode === "lin" ? false : autoLog;

  const yLin = linearAxis(Math.min(0, ...vals), Math.max(0, ...vals), 4);
  const yLog = logAxis(pos);

  const W = Math.max(260, width);
  const padL = 56;
  const padR = 16;
  const padT = 10;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xAt = (i: number) => (pts.length <= 1 ? padL + plotW / 2 : padL + 12 + (i / (pts.length - 1)) * (plotW - 24));
  const yAt = (v: number) =>
    useLog
      ? padT + plotH - (Math.log10(Math.max(v, yLog.min) / yLog.min) / Math.log10(yLog.max / yLog.min)) * plotH
      : padT + plotH - ((v - yLin.min) / Math.max(yLin.max - yLin.min, 1e-12)) * plotH;

  const drawn = (v: number | null): v is number => v != null && (!useLog || v > 0);
  const omitted = vals.filter((v) => !drawn(v)).length;

  const pathFor = (key: "val" | "compare") => {
    let d = "";
    let pen = false;
    pts.forEach((p, i) => {
      const v = p[key];
      if (!drawn(v)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)} `;
      pen = true;
    });
    return d;
  };

  const transition = pts.find((p, i) => i > 0 && p.binding && pts[i - 1].binding && p.binding !== pts[i - 1].binding);
  const cur = cursor != null ? pts[cursor] : null;
  const yTicks = useLog ? yLog.major : yLin.ticks;
  const paramLabel = sweep.param_label || sweep.param;
  // Without a value there is no axis to draw.
  if (!vals.length) {
    return (
      <PlotFrame title={title} toolbar={toolbar}>
        <div ref={wrapRef}><EmptyNote>No {unit} value reported for this design.</EmptyNote></div>
      </PlotFrame>
    );
  }
  const labelEvery = Math.max(1, Math.ceil((pts.length * 44) / plotW));

  return (
    <PlotFrame
      title={title}
      sub={[transition ? `Bottleneck changes at ${transition.label}, to ${transition.binding}` : "", omittedNote(omitted)].filter(Boolean).join(" · ") || undefined}
      toolbar={<>{toolbar}<ScaleToggle log={useLog} onChange={setMode} /></>}
      legend={(hasCompare || gap) && (
        <>
          <span className="inline-flex items-center gap-1.5"><svg width="18" height="8" aria-hidden><line x1="0" x2="18" y1="4" y2="4" className="stroke-accent" strokeWidth={2} /></svg> This design</span>
          <span className="inline-flex items-center gap-1.5"><svg width="18" height="8" aria-hidden><line x1="0" x2="18" y1="4" y2="4" style={{ stroke: seriesColor(1) }} strokeWidth={2} strokeDasharray="4 3" /></svg> {baseline ?? "Baseline"}{gap && <span className="text-ink-3" title={gap.title}>{gap.note}</span>}</span>
        </>
      )}
    >
      <div ref={wrapRef} className="relative w-full">
        <svg width={W} height={H} className="block select-none" onMouseLeave={() => onCursor(null)} role="group" aria-label={`${unit} versus ${paramLabel}`}>
          {useLog && yLog.minor.map((v) => <line key={`ym${v}`} x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={1} opacity={0.5} shapeRendering="crispEdges" />)}
          {yTicks.map((v) => (
            <g key={`y${v}`}>
              <line x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={1} shapeRendering="crispEdges" />
              <text x={padL - 8} y={yAt(v) + 3} textAnchor="end" className="fill-ink-3" style={TICK_FONT}>{fmtAxis(v)}</text>
            </g>
          ))}
          {pts.map((p, i) => (
            <g key={`x${i}`}>
              <line x1={xAt(i)} x2={xAt(i)} y1={padT + plotH} y2={padT + plotH + 4} className="stroke-rule-strong" strokeWidth={1} />
              {i % labelEvery === 0 && (
                <text x={xAt(i)} y={padT + plotH + 15} textAnchor="middle" className="fill-ink-3" style={TICK_FONT}>{p.label}</text>
              )}
            </g>
          ))}
          <line x1={padL} x2={padL} y1={padT} y2={padT + plotH} className="stroke-rule-strong" strokeWidth={1} />
          <line x1={padL} x2={padL + plotW} y1={padT + plotH} y2={padT + plotH} className="stroke-rule-strong" strokeWidth={1} />
          <text x={padL + plotW / 2} y={H - 4} textAnchor="middle" className="fill-ink-2" style={LABEL_FONT}>{paramLabel}</text>
          <text x={12} y={padT + plotH / 2} textAnchor="middle" transform={`rotate(-90 12 ${padT + plotH / 2})`} className="fill-ink-2" style={LABEL_FONT}>
            {unit}{useLog ? " · log" : ""}
          </text>

          {cur && cursor != null && (
            <line x1={xAt(cursor)} x2={xAt(cursor)} y1={padT} y2={padT + plotH} className="stroke-ink-3" strokeWidth={1} strokeDasharray="2 2" pointerEvents="none" />
          )}

          {hasCompare && <path d={pathFor("compare")} fill="none" style={{ stroke: seriesColor(1) }} strokeWidth={2} strokeDasharray="4 3" />}
          {/* A baseline point without a neighbor has no line to be on. */}
          {pts.map((p, i) => drawn(p.compare) && !drawn(pts[i - 1]?.compare ?? null) && !drawn(pts[i + 1]?.compare ?? null) && (
            <circle key={`c${i}`} cx={xAt(i)} cy={yAt(p.compare)} r={3.5} style={{ fill: seriesColor(1) }} />
          ))}
          <path d={pathFor("val")} fill="none" className="stroke-accent" strokeWidth={2} strokeLinejoin="round" />

          {pts.map((p, i) => {
            const cx = xAt(i);
            const cy = drawn(p.val) ? yAt(p.val) : padT + plotH - 8;
            const active = cursor === i;
            const last = i === pts.length - 1;
            const use = onUse && i !== current ? () => onUse(i) : undefined;
            return (
              <g key={`p${i}`} style={{ cursor: use ? "pointer" : "default" }} onMouseEnter={() => onCursor(i)}
                role={use ? "button" : "img"} onFocus={() => onCursor(i)} onBlur={() => onCursor(null)} onClick={use} {...(use ? pressable(use) : { tabIndex: 0 })}
                aria-label={`${paramLabel} ${p.label}: ${p.val != null ? `${fmtNum(p.val, 3)} ${unit}` : p.limit ? `${p.limit.badge}. ${p.limit.reason}` : p.blank}${i === current ? ", current" : ""}`}
              >
                {drawn(p.val) ? (
                  <circle cx={cx} cy={cy} r={active || i === current ? 5 : 4} className={active || i === current ? "fill-accent stroke-bg" : "fill-bg stroke-accent"} strokeWidth={active || i === current ? 2 : 1.75} />
                ) : p.limit && (
                  <>
                    <g className={p.limit.ruledOut ? "stroke-danger" : "stroke-ink-3"} strokeWidth={active ? 2.25 : 1.5}>
                      <line x1={cx - 3.5} y1={cy - 3.5} x2={cx + 3.5} y2={cy + 3.5} />
                      <line x1={cx + 3.5} y1={cy - 3.5} x2={cx - 3.5} y2={cy + 3.5} />
                    </g>
                    {/* Said once for a run of values that stop for the same reason. */}
                    {p.limit.badge !== pts[i - 1]?.limit?.badge && (
                      <text x={last ? cx + 6 : cx} y={cy - 9} textAnchor={last ? "end" : "middle"} className={p.limit.ruledOut ? "fill-danger" : "fill-ink-3"} style={{ ...LABEL_FONT, fontSize: 10, fontWeight: 600 }}>{p.limit.badge}</text>
                    )}
                  </>
                )}
                <rect x={cx - 14} y={padT} width={28} height={plotH} fill="transparent" />
              </g>
            );
          })}
        </svg>
        {cur && cursor != null && (
          <ChartTip
            x={xAt(cursor)}
            y={drawn(cur.val) ? yAt(cur.val) : padT + plotH - 8}
            plotW={W}
            plotH={H}
            title={<>{paramLabel} <span className="num">{cur.label}</span></>}
            value={cur.val != null ? `${fmtNum(cur.val, 3)} ${unit}` : cur.limit ? <LimitBadge limit={cur.limit} /> : <span className="font-sans text-[11.5px] text-ink-3">{cur.blank}</span>}
            rows={[
              ...(cur.compare != null ? [[baseline ?? "Baseline", `${fmtNum(cur.compare, 3)} ${unit}`] as [string, ReactNode]] : []),
              ...(cur.binding ? [["Bound by", <span className="font-sans">{cur.binding}</span>] as [string, ReactNode]] : []),
            ]}
            note={cur.limit?.reason}
          />
        )}
      </div>
    </PlotFrame>
  );
}
