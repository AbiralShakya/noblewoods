import { useMemo, useState, type ReactNode } from "react";
import type { FrontierPoint, FrontierSeries, SweepResponse } from "../types";
import { fmtNum } from "../config";
import { cleanReason } from "./Banners";
import type { MetricDef } from "../canvasPrompt";
import { useElementWidth } from "../util";
import { EmptyNote, Segmented, cn, pressable } from "./ui/primitives";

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

function logAxis(vals: number[]): { minExp: number; maxExp: number; major: number[]; minor: number[] } {
  const pos = vals.filter((v) => Number.isFinite(v) && v > 0);
  if (!pos.length) return { minExp: 0, maxExp: 2, major: [1, 10, 100], minor: [] };
  const minExp = Math.floor(Math.log10(Math.min(...pos)));
  const maxExp = Math.max(minExp + 1, Math.ceil(Math.log10(Math.max(...pos) * 1.1)));
  const major: number[] = [];
  const minor: number[] = [];
  for (let e = minExp; e <= maxExp; e++) {
    const base = Math.pow(10, e);
    major.push(Number(base.toPrecision(6)));
    if (e < maxExp) for (const m of [2, 3, 4, 5, 6, 7, 8, 9]) minor.push(Number((base * m).toPrecision(6)));
  }
  return { minExp, maxExp, major, minor };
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
  if (a >= 1e-3) return v.toFixed(Math.min(6, Math.max(2, 1 - Math.floor(Math.log10(a)))));
  const exp = Math.floor(Math.log10(a));
  return `${Number((v / Math.pow(10, exp)).toFixed(1))}×10${toSup(exp)}`;
}

function toSup(n: number): string {
  const map: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  return String(n).split("").map((c) => map[c] ?? c).join("");
}

type ScaleMode = "auto" | "log" | "lin";

function ScaleToggle({ mode, setMode, resolvedLog }: { mode: ScaleMode; setMode: (m: ScaleMode) => void; resolvedLog: boolean }) {
  return (
    <Segmented<ScaleMode>
      ariaLabel="Axis scale"
      value={mode}
      onChange={setMode}
      options={[
        { value: "auto", label: `Auto${mode === "auto" ? ` · ${resolvedLog ? "LOG" : "LIN"}` : ""}`, title: "Log scale when values span more than ~12×" },
        { value: "log", label: "LOG" },
        { value: "lin", label: "LIN" },
      ]}
    />
  );
}

function PlotFrame({ title, sub, toolbar, children, footer }: { title: ReactNode; sub?: ReactNode; toolbar?: ReactNode; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="flex flex-col">
      <div className="flex min-h-8 flex-wrap items-center justify-between gap-2 pb-1.5">
        <div className="flex min-w-0 items-baseline gap-2">
          <span className="truncate text-[12px] font-medium text-ink">{title}</span>
          {sub && <span className="truncate text-[11px] text-ink-3">{sub}</span>}
        </div>
        {toolbar && <div className="flex items-center gap-2">{toolbar}</div>}
      </div>
      {children}
      <div className="num flex min-h-6 items-center gap-3 border-t border-rule pt-1.5 text-[11px] text-ink-2">{footer}</div>
    </div>
  );
}

/** What a log axis leaves out. Drawing those values on its lowest line would state a number they do not have. */
function omittedNote(count: number): string {
  return count ? `${count} value${count === 1 ? "" : "s"} at or below zero not shown on the log scale` : "";
}

const TICK_FONT = { fontFamily: "JetBrains Mono, ui-monospace, monospace", fontSize: 10 } as const;
const LABEL_FONT = { fontFamily: "Inter, sans-serif", fontSize: 11 } as const;

/* ------------------------------------------------------------------------ */
/* 1. Multi-series frontier plot (Compare view)                              */
/* ------------------------------------------------------------------------ */

export function EdaScalingPlot({
  series,
  hidden,
  hoverChip,
  onHoverChip,
  onInspectChip,
  metric,
  phase,
  colorIndex,
}: {
  series: FrontierSeries[];
  hidden: Set<string>;
  hoverChip: string | null;
  onHoverChip: (id: string | null) => void;
  onInspectChip: (pt: FrontierPoint) => void;
  metric: MetricDef;
  phase: string;
  /** Stable color index per series id (so plot, cards and legend agree). */
  colorIndex?: (id: string) => number;
}) {
  const [mode, setMode] = useState<ScaleMode>("auto");
  const [cursor, setCursor] = useState<{ sId: string; short: string; idx: number; pt: FrontierPoint; x: number; y: number } | null>(null);
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();

  const traces = useMemo(
    () =>
      series
        .map((s, i) => ({
          id: s.id,
          short: s.short,
          idx: colorIndex ? colorIndex(s.id) : i,
          pts: s.points
            .filter((pt) => pt.feasible && pt.interactivity_tps != null && metric.extract(pt, phase) != null)
            .map((pt) => ({ pt, x: Number(pt.interactivity_tps), y: Number(metric.extract(pt, phase)) }))
            .filter((q) => Number.isFinite(q.x) && Number.isFinite(q.y))
            .sort((a, b) => a.x - b.x),
        }))
        .filter((s) => !hidden.has(s.id) && s.pts.length > 0),
    [series, hidden, metric, phase, colorIndex],
  );
  // Designs that are missing from the plot, and why.
  const absent = useMemo(() => {
    const gone = series.filter((s) => !hidden.has(s.id) && !traces.some((t) => t.id === s.id));
    const infeasible = gone.filter((s) => !s.points.some((pt) => pt.feasible)).map((s) => s.short);
    const unreported = gone.map((s) => s.short).filter((n) => !infeasible.includes(n));
    return { infeasible, unreported };
  }, [series, hidden, traces]);
  const wrongPhase = metric.phase && metric.phase !== phase ? `${metric.label.replace(/ \(.*/, "")} only applies to ${metric.phase}.` : null;
  const xLabel = phase === "prefill" ? "Prompt rate per request (tok/s)" : "Interactivity (tok/s/user)";
  const xName = phase === "prefill" ? "prompt rate" : "interactivity";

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
  const xLin = linearAxis(Math.min(0, ...allX), Math.max(0, ...allX), 6);
  const yLin = linearAxis(Math.min(0, ...allY), Math.max(0, ...allY), 5);

  const W = Math.max(360, width);
  const H = 280;
  const padL = 56;
  const padR = 16;
  const padT = 10;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xAt = (x: number) =>
    logX
      ? padL + ((Math.log10(Math.max(x, Math.pow(10, xLog.minExp))) - xLog.minExp) / Math.max(1e-6, xLog.maxExp - xLog.minExp)) * plotW
      : padL + ((x - xLin.min) / Math.max(xLin.max - xLin.min, 1e-12)) * plotW;
  const yAt = (y: number) =>
    logY
      ? padT + plotH - ((Math.log10(Math.max(y, Math.pow(10, yLog.minExp))) - yLog.minExp) / Math.max(1e-6, yLog.maxExp - yLog.minExp)) * plotH
      : padT + plotH - ((y - yLin.min) / Math.max(yLin.max - yLin.min, 1e-12)) * plotH;

  const drawn = (q: { x: number; y: number }) => (!logX || q.x > 0) && (!logY || q.y > 0);
  const omitted = traces.reduce((n, t) => n + t.pts.filter((q) => !drawn(q)).length, 0);

  const xTicks = logX ? xLog.major : xLin.ticks;
  const yTicks = logY ? yLog.major : yLin.ticks;

  return (
    <PlotFrame
      title={`${metric.label} vs ${xName}`}
      sub={["batch 1 · 4 · 16 · 64", omittedNote(omitted)].filter(Boolean).join(" · ")}
      toolbar={<ScaleToggle mode={mode} setMode={setMode} resolvedLog={autoLogX || autoLogY} />}
      footer={
        cursor ? (
          <>
            <span className="inline-flex items-center gap-1.5 font-sans font-medium text-ink"><TraceSwatch idx={cursor.idx} size={8} />{cursor.short}</span>
            <span>B={cursor.pt.batch}</span>
            <span>{fmtNum(cursor.x, 2)} {phase === "prefill" ? "prompt tok/s per request" : "tok/s/user"}</span>
            <span className="text-ink">{metric.format(cursor.y)}</span>
            <span>{fmtNum(cursor.pt.throughput_tps, 1)} tok/s</span>
            <span>{fmtNum(cursor.pt.system_power_w, 1)} W system</span>
            <span className="ml-auto font-sans text-ink-3">Click to inspect</span>
          </>
        ) : (
          <span className="font-sans text-ink-3">
            {traces.length ? "Hover a point for exact values · click to inspect" : wrongPhase ?? "No values to plot"}
          </span>
        )
      }
    >
      <div ref={wrapRef} className="w-full">
        {traces.length > 0 && (
          <div className="mb-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-1 px-1 text-[11px]">
            {traces.map((t) => {
              const dim = Boolean(hoverChip && hoverChip !== t.id);
              return (
                <button
                  key={t.id}
                  type="button"
                  onMouseEnter={() => onHoverChip(t.id)}
                  onMouseLeave={() => onHoverChip(null)}
                  onFocus={() => onHoverChip(t.id)}
                  onBlur={() => onHoverChip(null)}
                  onClick={() => t.pts[0] && onInspectChip(t.pts[0].pt)}
                  className="inline-flex items-center gap-1.5 text-ink-2 transition-opacity hover:text-ink"
                  style={{ opacity: dim ? 0.35 : 1 }}
                >
                  <TraceSwatch idx={t.idx} size={8} />
                  <span className="font-medium">{t.short}</span>
                </button>
              );
            })}
            {absent.unreported.length > 0 && <span className="text-ink-3">No {metric.shortLabel} reported: {absent.unreported.join(", ")}</span>}
            {absent.infeasible.length > 0 && <span className="text-ink-3">Infeasible: {absent.infeasible.join(", ")}</span>}
          </div>
        )}
        {!traces.length ? (
          <div className="grid place-items-center" style={{ height: H }}>
            <EmptyNote>
              {wrongPhase ?? (absent.unreported.length ? `No ${metric.shortLabel} value reported for ${absent.unreported.join(", ")}.`
                : absent.infeasible.length ? "Every design shown is infeasible at this workload." : "Every design is hidden from the plot.")}
            </EmptyNote>
          </div>
        ) : (
        <svg width={W} height={H} className="block select-none" onMouseLeave={() => { setCursor(null); onHoverChip(null); }} role="group" aria-label={`${metric.label} versus ${xName}`}>
          {/* grid */}
          {logX && xLog.minor.map((v) => <line key={`xm${v}`} x1={xAt(v)} x2={xAt(v)} y1={padT} y2={padT + plotH} className="stroke-rule" strokeWidth={0.5} strokeDasharray="1 3" />)}
          {logY && yLog.minor.map((v) => <line key={`ym${v}`} x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={0.5} strokeDasharray="1 3" />)}
          {xTicks.map((v) => (
            <g key={`x${v}`}>
              <line x1={xAt(v)} x2={xAt(v)} y1={padT} y2={padT + plotH} className="stroke-rule" strokeWidth={1} strokeDasharray="3 3" />
              <text x={xAt(v)} y={padT + plotH + 14} textAnchor="middle" className="fill-ink-3" style={TICK_FONT}>{fmtAxis(v)}</text>
            </g>
          ))}
          {yTicks.map((v) => (
            <g key={`y${v}`}>
              <line x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={1} strokeDasharray="3 3" />
              <text x={padL - 8} y={yAt(v) + 3} textAnchor="end" className="fill-ink-3" style={TICK_FONT}>{fmtAxis(v)}</text>
            </g>
          ))}
          {/* axes */}
          <line x1={padL} x2={padL} y1={padT} y2={padT + plotH} className="stroke-rule-strong" strokeWidth={1} />
          <line x1={padL} x2={padL + plotW} y1={padT + plotH} y2={padT + plotH} className="stroke-rule-strong" strokeWidth={1} />
          <text x={padL + plotW / 2} y={H - 4} textAnchor="middle" className="fill-ink-2" style={LABEL_FONT}>
            {xLabel}{logX ? " · log" : ""}
          </text>
          <text x={12} y={padT + plotH / 2} textAnchor="middle" transform={`rotate(-90 12 ${padT + plotH / 2})`} className="fill-ink-2" style={LABEL_FONT}>
            {metric.unit}{logY ? " · log" : ""}
          </text>

          {/* crosshair */}
          {cursor && drawn(cursor) && (
            <g pointerEvents="none">
              <line x1={xAt(cursor.x)} x2={xAt(cursor.x)} y1={padT} y2={padT + plotH} className="stroke-ink-3" strokeWidth={1} strokeDasharray="2 2" />
              <line x1={padL} x2={padL + plotW} y1={yAt(cursor.y)} y2={yAt(cursor.y)} className="stroke-ink-3" strokeWidth={1} strokeDasharray="2 2" />
            </g>
          )}

          {/* series */}
          {traces.map((t) => {
            const dim = Boolean(hoverChip && hoverChip !== t.id);
            const focus = hoverChip === t.id;
            const col = seriesColor(t.idx);
            const pts = t.pts.filter(drawn);
            const d = pts.map((p, i) => `${i ? "L" : "M"}${xAt(p.x).toFixed(1)},${yAt(p.y).toFixed(1)}`).join(" ");
            return (
              <g key={t.id} opacity={dim ? 0.18 : 1} style={{ transition: "opacity 120ms" }}>
                <path d={d} fill="none" style={{ stroke: col }} strokeWidth={focus ? 2.25 : 1.5} strokeDasharray={seriesDash(t.idx) || undefined} strokeLinejoin="round" />
                {pts.map(({ pt, x, y }) => {
                  const active = cursor?.sId === t.id && cursor.pt.batch === pt.batch;
                  const focusPoint = () => { setCursor({ sId: t.id, short: t.short, idx: t.idx, pt, x, y }); onHoverChip(t.id); };
                  return (
                    <g
                      key={`${t.id}-${pt.batch}`}
                      role="button"
                      {...pressable(() => onInspectChip(pt))}
                      aria-label={`${t.short}, batch ${pt.batch}: ${metric.format(y)} at ${fmtNum(x, 2)} tok/s. Inspect.`}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={focusPoint}
                      onFocus={focusPoint}
                      onBlur={() => { setCursor(null); onHoverChip(null); }}
                      onClick={() => onInspectChip(pt)}
                    >
                      <circle cx={xAt(x)} cy={yAt(y)} r={active ? 4.5 : 3} className={active ? undefined : "fill-bg"} style={{ stroke: col, ...(active ? { fill: col } : {}) }} strokeWidth={1.5} />
                      <circle cx={xAt(x)} cy={yAt(y)} r={10} fill="transparent" />
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
        )}
      </div>
    </PlotFrame>
  );
}

/* ------------------------------------------------------------------------ */
/* 2. Single-design parameter sweep (Inspect → Sweep tab)                    */
/* ------------------------------------------------------------------------ */

export function EdaSweepPlot({
  sweep,
  metric,
  unit,
  toolbar,
}: {
  sweep: SweepResponse;
  metric: "tokens_per_s" | "energy_mj_per_token" | "system_power_w";
  unit: string;
  toolbar?: ReactNode;
}) {
  const [mode, setMode] = useState<ScaleMode>("auto");
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);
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
        label: String(pt.value),
        val: feasible && typeof raw === "number" && Number.isFinite(raw) ? raw : null,
        feasible,
        reason: pt.refusal_reason ?? pt.error ?? null,
        binding: pt.binding_label ?? "",
        compare: cmp.get(String(pt.value)) ?? null,
      };
    });
  }, [sweep, metric]);

  const hasCompare = pts.some((p) => p.compare != null);
  const vals = pts.flatMap((p) => [p.val, p.compare]).filter((v): v is number => v != null);
  const pos = vals.filter((v) => v > 0);
  const autoLog = pos.length === vals.length && pos.length > 1 && Math.max(...pos) / Math.min(...pos) > 12;
  const useLog = mode === "log" ? pos.length > 0 : mode === "lin" ? false : autoLog;

  const yLin = linearAxis(Math.min(0, ...vals), Math.max(0, ...vals), 4);
  const yLog = logAxis(pos);

  const W = Math.max(360, width);
  const H = 280;
  const padL = 56;
  const padR = 16;
  const padT = 10;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xAt = (i: number) => (pts.length <= 1 ? padL + plotW / 2 : padL + 12 + (i / (pts.length - 1)) * (plotW - 24));
  const yAt = (v: number) =>
    useLog
      ? padT + plotH - ((Math.log10(Math.max(v, Math.pow(10, yLog.minExp))) - yLog.minExp) / Math.max(1e-6, yLog.maxExp - yLog.minExp)) * plotH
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
  const cur = cursorIdx != null ? pts[cursorIdx] : null;
  const yTicks = useLog ? yLog.major : yLin.ticks;
  const paramLabel = sweep.param_label || sweep.param;
  // With nothing evaluated there is no axis to draw: say why instead.
  if (!vals.length) {
    const reason = pts.find((p) => p.reason)?.reason;
    return (
      <PlotFrame title={`${unit} vs ${paramLabel}`} toolbar={toolbar} footer={<span className="font-sans text-ink-3">Nothing to plot</span>}>
        <div ref={wrapRef} className="grid place-items-center" style={{ height: H }}>
          <EmptyNote>
            {pts.some((p) => p.feasible) ? `No ${unit} value reported for this design.` : <>Infeasible at every point of this sweep.{reason && <> {cleanReason(reason)}</>}</>}
          </EmptyNote>
        </div>
      </PlotFrame>
    );
  }
  const labelEvery = Math.max(1, Math.ceil((pts.length * 44) / plotW));

  return (
    <PlotFrame
      title={`${unit} vs ${paramLabel}`}
      sub={[transition ? `bottleneck shifts at ${transition.label}` : "", omittedNote(omitted)].filter(Boolean).join(" · ") || undefined}
      toolbar={<>{toolbar}<ScaleToggle mode={mode} setMode={setMode} resolvedLog={autoLog} /></>}
      footer={
        cur ? (
          <>
            <span className="font-sans text-ink-2">{paramLabel} = <span className="num text-ink">{cur.label}</span></span>
            {cur.val != null ? <span className="text-accent">{fmtNum(cur.val, 3)} {unit}</span> : cur.feasible ? <span className="font-sans text-ink-3">No value reported</span> : <span className="font-sans text-danger">Infeasible{cur.reason ? `: ${cleanReason(cur.reason)}` : ""}</span>}
            {cur.compare != null && <span style={{ color: seriesColor(1) }}>A: {fmtNum(cur.compare, 3)} {unit}</span>}
            {cur.binding && <span className="font-sans text-ink-3">bound by {cur.binding}</span>}
          </>
        ) : (
          <span className="font-sans text-ink-3">
            Hover a point for exact values{hasCompare ? " · dashed = pinned baseline A" : ""}
          </span>
        )
      }
    >
      <div ref={wrapRef} className="w-full">
        <svg width={W} height={H} className="block select-none" onMouseLeave={() => setCursorIdx(null)} role="group" aria-label={`${unit} versus ${paramLabel}`}>
          {useLog && yLog.minor.map((v) => <line key={`ym${v}`} x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={0.5} strokeDasharray="1 3" />)}
          {yTicks.map((v) => (
            <g key={`y${v}`}>
              <line x1={padL} x2={padL + plotW} y1={yAt(v)} y2={yAt(v)} className="stroke-rule" strokeWidth={1} strokeDasharray="3 3" />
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

          {cursorIdx != null && (
            <line x1={xAt(cursorIdx)} x2={xAt(cursorIdx)} y1={padT} y2={padT + plotH} className="stroke-ink-3" strokeWidth={1} strokeDasharray="2 2" pointerEvents="none" />
          )}

          {hasCompare && <path d={pathFor("compare")} fill="none" style={{ stroke: seriesColor(1) }} strokeWidth={1.25} strokeDasharray="4 3" />}
          <path d={pathFor("val")} fill="none" className="stroke-accent" strokeWidth={1.75} strokeLinejoin="round" />

          {pts.map((p, i) => {
            const cx = xAt(i);
            const cy = drawn(p.val) ? yAt(p.val) : padT + plotH - 8;
            const active = cursorIdx === i;
            return (
              <g key={`p${i}`} style={{ cursor: "default" }} onMouseEnter={() => setCursorIdx(i)}
                role="button" tabIndex={0} onFocus={() => setCursorIdx(i)} onBlur={() => setCursorIdx(null)}
                aria-label={`${paramLabel} ${p.label}: ${p.val != null ? `${fmtNum(p.val, 3)} ${unit}` : p.feasible ? "no value reported" : "infeasible"}`}
              >
                {drawn(p.val) ? (
                  <circle cx={cx} cy={cy} r={active ? 4.5 : 3} className={cn("stroke-accent", active ? "fill-accent" : "fill-bg")} strokeWidth={1.5} />
                ) : p.feasible ? null : (
                  <g className="stroke-danger" strokeWidth={1.5}>
                    <line x1={cx - 3.5} y1={cy - 3.5} x2={cx + 3.5} y2={cy + 3.5} />
                    <line x1={cx + 3.5} y1={cy - 3.5} x2={cx - 3.5} y2={cy + 3.5} />
                  </g>
                )}
                <rect x={cx - 14} y={padT} width={28} height={plotH} fill="transparent" />
              </g>
            );
          })}
        </svg>
      </div>
    </PlotFrame>
  );
}
