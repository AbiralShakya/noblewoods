import { partName } from "../labels";
import { useId, useLayoutEffect, useRef, useState, type FocusEvent, type MouseEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { ArrowDown, ArrowUp, X } from "lucide-react";
import type { SweepPoint, SweepResponse, SweepValue } from "../types";
import { fmtNum, fmtSmall } from "../config";
import { baselineGap, limitOf } from "../feasibility";
import { SWEEP_METRICS, type SweepMetric } from "../parameters";
import { useElementWidth } from "../util";
import { LimitBadge } from "./Banners";
import { TIP_BOX, TipBody, seriesColor } from "./EdaWaveformPlot";
import { Bar, Delta, IconButton, cn, pressable } from "./ui/primitives";

interface Props {
  sweep: SweepResponse;
  /** Names the swept setting, and changes it. */
  title: ReactNode;
  /** The value the design has. */
  current?: SweepValue;
  nameOf: (v: SweepValue) => string;
  /** What a value stands for, beyond its name. */
  factsOf?: (v: SweepValue) => string | undefined;
  /** Rank the rows by a metric. Off for values that come in an order of their own. */
  ranked: boolean;
  /** Name of the design the ticks on the bars show. */
  baseline?: string | null;
  onCursor: (pt: SweepPoint | null) => void;
  /** Make a value the design's own. */
  onUse?: (v: SweepValue) => void;
  onRemove?: (v: SweepValue) => void;
  /** Below the rows: what adds one. */
  add?: ReactNode;
}

const reported = (pt: SweepPoint | undefined, id: SweepMetric) => {
  const v = pt && !pt.pending && pt.feasible !== false ? pt[id] : null;
  return typeof v === "number" && Number.isFinite(v) ? v : null;
};

/** Best first. Rows without the number follow, then those still being evaluated, then the ones that cannot run. */
export function rankPoints(points: SweepPoint[], id: SweepMetric, worstFirst = false): SweepPoint[] {
  const sign = (SWEEP_METRICS.find((m) => m.id === id)!.better === "high" ? -1 : 1) * (worstFirst ? -1 : 1);
  const group = (pt: SweepPoint) => (reported(pt, id) != null ? 0 : pt.pending ? 2 : pt.feasible === false ? 3 : 1);
  return [...points].sort((a, b) => group(a) - group(b) || (group(a) === 0 ? sign * (reported(a, id)! - reported(b, id)!) : 0));
}

/** What one step means to whoever waits for it. */
const stepText = (phase: SweepValue, ms?: number | null) =>
  ms == null ? null : `${fmtSmall(ms, 2)} ms ${phase === "prefill" ? "to first token" : "per output token"}`;

/**
 * A sweep over names, such as models or phases. Names have no distance between them, so nothing is plotted along an axis:
 * each one is a row, with every metric as a number over its bar. That makes the table the chart, and says all of it once.
 */
export function CategorySweep({ sweep, title, current, nameOf, factsOf, ranked, baseline, onCursor, onUse, onRemove, add }: Props) {
  const [sort, setSort] = useState<{ id: SweepMetric; worstFirst: boolean }>({ id: "tokens_per_s", worstFirst: false });
  const [tip, setTip] = useState<{ value: SweepValue; x: number; top: number; bottom: number } | null>(null);
  const tipId = useId();
  const [tableRef, width] = useElementWidth<HTMLTableElement>();
  // A narrow pane has room for two of the numbers. The readout has all three.
  const metrics = width < 460 ? SWEEP_METRICS.slice(0, 2) : SWEEP_METRICS;

  // Decode and prefill count different tokens, so neither is better than the other and no change between them is shown.
  const phases = sweep.param === "workload.phase";
  const rows = ranked ? rankPoints(sweep.points, sort.id, sort.worstFirst) : sweep.points;
  const isCurrent = (pt: SweepPoint) => String(pt.value) === String(current);
  const now = sweep.points.find(isCurrent);
  const against = new Map((sweep.compare_points ?? []).map((pt) => [String(pt.value), pt]));
  const scale = new Map(SWEEP_METRICS.map((m) => {
    const own = rows.flatMap((pt) => reported(pt, m.id) ?? []);
    const best = own.length > 1 && !phases ? (m.better === "high" ? Math.max(...own) : Math.min(...own)) : null;
    return [m.id, { best, max: Math.max(...own, ...rows.flatMap((pt) => reported(against.get(String(pt.value)), m.id) ?? []), 1e-12) }];
  }));

  const point = (pt: SweepPoint, el: Element, x?: number) => {
    const r = el.getBoundingClientRect();
    setTip({ value: pt.value, x: x ?? r.left + 24, top: r.top, bottom: r.bottom });
    onCursor(pt);
  };
  const leave = () => { setTip(null); onCursor(null); };
  const gap = baselineGap(sweep.compare_points ?? []);
  const tipped = tip && rows.find((pt) => pt.value === tip.value);

  const tipText = (pt: SweepPoint) => {
    const own = isCurrent(pt);
    const limit = pt.feasible === false ? limitOf(pt) : null;
    const facts = factsOf?.(pt.value);
    const step = pt.pending || limit ? null : pt.step_time_ms;
    // The same reference as in the row: the baseline where there is one, and otherwise what the design has now.
    const from = limit || pt.pending ? undefined : against.size ? against.get(String(pt.value)) : own || phases ? undefined : now;
    const fromName = reported(from, "tokens_per_s") == null ? null : against.size ? baseline : nameOf(from!.value);
    return (
      <TipBody
        title={nameOf(pt.value)}
        rows={limit || pt.pending ? [] : [
          ...SWEEP_METRICS.map((m): [string, ReactNode] => {
            const v = reported(pt, m.id), was = reported(from, m.id);
            return [m.label, <>{v == null ? "not reported" : fmtNum(v, m.digits)}{was != null && v != null && <span className="ml-2"><Delta cur={v} base={was} better={m.better} /></span>}</>];
          }),
          ...(step != null ? [["Step", `${fmtSmall(step, 2)} ms`] as [string, ReactNode]] : []),
          ...(pt.binding_label ? [["Limited by", <span className="font-sans">{partName(pt.binding_label)}</span>] as [string, ReactNode]] : []),
        ]}
        note={
          <>
            {facts && <div>{facts}</div>}
            {fromName && <div>Changes are from {fromName}</div>}
            {pt.pending && <div>Evaluating…</div>}
            {own ? <div>What this design has now</div> : onUse && <div>Click to use {nameOf(pt.value)}</div>}
          </>
        }
      />
    );
  };

  return (
    <>
      <table ref={tableRef} className="w-full table-fixed border-collapse">
        <colgroup>
          <col className="w-[34%] @max-[520px]:w-[38%]" />
          {metrics.map((m) => <col key={m.id} />)}
          {onRemove && <col className="w-8" />}
        </colgroup>
        <thead className="sticky top-0 z-[1] bg-bg shadow-[inset_0_-1px_0_var(--rule)] narrow:static">
          <tr className="h-12">
            <th className="pr-2 pl-4 text-left text-[12px] font-normal">{title}</th>
            {metrics.map((m) => {
              const on = ranked && sort.id === m.id;
              const Arrow = (m.better === "low") !== sort.worstFirst ? ArrowUp : ArrowDown;
              return (
                <th
                  key={m.id}
                  scope="col"
                  aria-sort={on ? (Arrow === ArrowUp ? "ascending" : "descending") : undefined}
                  className={cn("px-1.5 text-left text-[11px] font-medium", on ? "text-ink" : "text-ink-3")}
                >
                  {ranked ? (
                    <button
                      type="button"
                      onClick={() => setSort({ id: m.id, worstFirst: on && !sort.worstFirst })}
                      aria-label={`Sort by ${m.unit}`}
                      className="hit inline-flex h-7 items-center gap-1 rounded px-1.5 whitespace-nowrap hover:bg-hover hover:text-ink"
                    >
                      {m.label} {on && <Arrow className="h-3 w-3 shrink-0" aria-hidden />}
                    </button>
                  ) : <span className="px-1.5">{m.label}</span>}
                </th>
              );
            })}
            {onRemove && <th className="p-0"><span className="sr-only">Remove</span></th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((pt) => {
            const own = isCurrent(pt);
            const name = nameOf(pt.value);
            const limit = pt.feasible === false ? limitOf(pt) : null;
            const step = phases ? stepText(pt.value, pt.step_time_ms) : null;
            const use = onUse && !own ? () => { leave(); onUse(pt.value); } : undefined;
            const over = tip?.value === pt.value;
            return (
              <tr
                key={String(pt.value)}
                aria-current={own || undefined}
                aria-describedby={over ? tipId : undefined}
                onMouseEnter={(e: MouseEvent) => point(pt, e.currentTarget, e.clientX)}
                onMouseLeave={leave}
                onFocus={(e: FocusEvent) => { if (e.target === e.currentTarget && e.currentTarget.matches(":focus-visible")) point(pt, e.currentTarget); }}
                onBlur={leave}
                onClick={use}
                {...(use ? pressable(use) : { tabIndex: 0 })}
                className={cn("group border-b border-rule align-top", over && "bg-shell", use && "cursor-pointer")}
              >
                <th scope="row" className="py-2 pr-2 pl-4 text-left font-normal">
                  <span className="flex flex-wrap items-baseline gap-x-2">
                    <span className="min-w-0 text-[12.5px] leading-[17px] font-medium [overflow-wrap:anywhere] text-ink">{name}</span>
                    {own && <span className="text-[11px] leading-[17px] text-accent">current</span>}
                  </span>
                  {pt.binding_label && <span className="mt-0.5 block text-[11.5px] leading-[15px] text-ink-2">Limited by {partName(pt.binding_label)}</span>}
                  {/* The line its answer will have, so that rows do not move apart one by one as the answers arrive. */}
                  {pt.pending && <span className="mt-0.5 block text-[11.5px] leading-[15px]" aria-hidden>&nbsp;</span>}
                  {pt.pending && phases && <span className="mt-0.5 block text-[11px] leading-[15px]" aria-hidden>&nbsp;</span>}
                  {step && <span className="mt-0.5 block text-[11px] leading-[15px] text-ink-3">{step}</span>}
                </th>
                {limit ? (
                  <td colSpan={metrics.length} className="py-2 pr-4 pl-3 text-[12px] leading-[17px] text-ink-2">
                    <LimitBadge limit={limit} className="mr-1.5 align-[1px]" />{limit.reason}
                  </td>
                ) : pt.pending ? (
                  <td colSpan={metrics.length} className="py-2 pr-4 pl-3 text-[12px] leading-[17px] text-ink-3">Evaluating…</td>
                ) : metrics.map((m) => {
                  const v = reported(pt, m.id);
                  const base = reported(against.get(String(pt.value)), m.id);
                  const { best, max } = scale.get(m.id)!;
                  return (
                    <td key={m.id} className="py-2 pr-4 pl-3">
                      <div className="flex flex-wrap items-baseline gap-x-1.5">
                        <span className={cn("num text-[12.5px] leading-[17px]", v == null ? "text-ink-3" : "text-ink", v != null && v === best && "font-bold")}>
                          {v == null ? <span title="Not reported">—</span> : fmtNum(v, m.digits)}
                        </span>
                        {base != null && <span className="num text-[10.5px]"><Delta cur={v} base={base} better={m.better} /></span>}
                      </div>
                      <div className="relative mt-[5px] h-2.5" aria-hidden>
                        {v != null && <Bar of={v / max} on={own} />}
                        {base != null && <span className="absolute -inset-y-[2px] w-[2px] -translate-x-1/2" style={{ left: `${(base / max) * 100}%`, background: seriesColor(1) }} />}
                      </div>
                    </td>
                  );
                })}
                {onRemove && (
                  <td className="p-0 pt-1.5">
                    {!own && <IconButton reveal label={`Remove ${name}`} onClick={(e) => { e.stopPropagation(); leave(); onRemove(pt.value); }}><X className="h-3.5 w-3.5" /></IconButton>}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      {(add || baseline) && (
        <div className="flex min-h-10 flex-wrap items-center justify-between gap-x-4 px-2">
          {add ?? <span />}
          {baseline && against.size > 0 && (
            <span className="inline-flex items-center gap-1.5 px-2 text-[11px] text-ink-2">
              <span className="h-3 w-[2px]" style={{ background: seriesColor(1) }} aria-hidden /> {baseline}
              {gap && <span className="text-ink-3" title={gap.title}>{gap.note}</span>}
            </span>
          )}
        </div>
      )}
      {tip && tipped && <RowTip id={tipId} at={tip}>{tipText(tipped)}</RowTip>}
    </>
  );
}

/** Readout for a row: above it where there is room, so that the rows still to be read stay in view. Never off the window. */
function RowTip({ id, at, children }: { id: string; at: { x: number; top: number; bottom: number }; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const next = { width: el.offsetWidth, height: el.offsetHeight };
    setSize((cur) => (cur && cur.width === next.width && cur.height === next.height ? cur : next));
  });
  const { width, height } = size ?? { width: 0, height: 0 };
  const above = at.top - height - 6;
  return createPortal(
    <div
      ref={ref}
      id={id}
      role="tooltip"
      className={cn("fixed z-50 max-w-[min(300px,calc(100vw-16px))]", TIP_BOX)}
      style={{
        left: Math.max(8, Math.min(at.x + 12, window.innerWidth - width - 8)),
        top: above >= 8 ? above : Math.max(8, Math.min(at.bottom + 6, window.innerHeight - height - 8)),
        visibility: size ? "visible" : "hidden",
      }}
    >
      {children}
    </div>,
    document.body,
  );
}
