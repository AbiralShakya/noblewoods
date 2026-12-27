import { fmtNum } from "../config";
import type { CSSProperties, MouseEvent, ReactNode } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, EyeOff, Pin, X } from "lucide-react";
import { ACTIONS_W, bestValue, type CompareColumn } from "../compareTable";
import { systemLabel, type SeriesSummary } from "../frontierSummary";
import { limitOf } from "../feasibility";
import { formatWords, partName } from "../labels";
import type { Quality } from "../chipFormats";
import { chipOf, formatFacts, formatOf } from "../chipFormats";
import { orderKept, orderLine, orderText } from "../orderKept";
import { LimitBadge } from "./Banners";
import { TraceSwatch } from "./EdaWaveformPlot";
import { Delta, Elapsed, IconButton, MenuSelect, cn, type MenuOption } from "./ui/primitives";

export interface CompareRow {
  id: string;
  name: string;
  short: string;
  /** Color slot, the same on the chart. */
  idx: number;
  /** Null while the design has not been evaluated. */
  sum: SeriesSummary | null;
  removable: boolean;
}

/** What a design is, whatever the workload. */
export interface About {
  status?: "built" | "design" | "template";
  facts?: string | null;
  /** How far past answers for it were from measurements in this phase; null: nobody compared. */
  record?: string | null;
  /** The error a comparison gives it alone, at each size shown. */
  sides?: number[];
  /** Set for a proposed design: the condition its results hold under. */
  proposal?: string | null;
  /** The number format it runs in here and what is known of the model's quality in it. Only for designs of ours. */
  quality?: Quality | null;
  /** The number formats it can be shown in, as menu options. */
  formats?: MenuOption[];
}

const STATUS: Record<NonNullable<About["status"]>, string> = { built: "", design: "our design, not built", template: "template, not a chip" };

interface Props {
  rows: CompareRow[];
  about?: Map<string, About>;
  /** The numbers there is room for. */
  columns: CompareColumn[];
  rowHeight: number;
  /** Width of the design's own cell. */
  nameWidth: number;
  /** Room left at the end of the numbers by the columns a lens took over. */
  slack?: number;
  /** What the lens draws beside each row, in a last cell as wide as the space left over. */
  lens?: (row: CompareRow) => ReactNode;
  /** The number the lens draws. */
  lensColumn?: CompareColumn | null;
  /** Sort by it from the table's own header. Off where the lens tabs cover that header and carry the control. */
  lensSort?: boolean;
  baselineId: string | null;
  hidden: Set<string>;
  hoverId: string | null;
  sortKey: string;
  sortAsc: boolean;
  /** Designs without numbers are being evaluated; otherwise the evaluation failed. */
  busy: boolean;
  onSort: (key: string) => void;
  onHover: (id: string | null) => void;
  /** Show or hide a design on the chart. */
  onToggle: (id: string) => void;
  onBaseline: (id: string | null) => void;
  onRemove: (id: string) => void;
  onInspect: (row: CompareRow) => void;
  /** Show the same chip in another number format, in a row of its own. */
  onFormat?: (id: string, format: string) => void;
  onRemoveColumn: (id: string) => void;
  /** Menu that adds a column, at the end of the header. */
  addColumn: ReactNode;
}

/** From this height a row has room for names on two lines. */
const TALL_ROW = 84;

/**
 * One row for each design: its color on the chart, what it looks like, what limits it, and its numbers at one operating
 * point. It is the comparison's table and the chart's legend in one, so nothing has to be stated twice.
 */
export function CompareTable(p: Props) {
  const baseline = p.rows.find((r) => r.id === p.baselineId && r.sum?.feasible) ?? null;
  const shownSums = p.rows.flatMap((r) => (r.sum?.feasible && !p.hidden.has(r.id) ? [r.sum] : []));
  const best = new Map(p.columns.map((c) => [c.id, bestValue(c, shownSums)]));
  const comparable = p.rows.filter((r) => r.sum?.feasible);

  return (
    <table className="w-full table-fixed border-collapse">
      <colgroup>
        <col style={p.lens ? { width: p.nameWidth } : undefined} />
        {p.columns.map((c) => <col key={c.id} style={{ width: c.width }} />)}
        <col style={{ width: ACTIONS_W + (p.slack ?? 0) }} />
        {p.lens && <col />}
      </colgroup>
      <thead className="sticky top-0 z-[2] bg-bg shadow-[inset_0_-1px_0_var(--rule)]">
        <tr className="h-9">
          <th scope="col" aria-sort={ariaSort(p, "name")} className="p-0 pl-2 text-left font-normal">
            <div className="flex items-center justify-between gap-2">
              <button type="button" onClick={() => p.onSort("name")} className="inline-flex h-7 items-center gap-1 rounded px-1.5 text-[11px] font-medium text-ink-2 hover:bg-hover hover:text-ink">
                Design <SortArrow p={p} k="name" />
              </button>
              {comparable.length > 1 && (
                <MenuSelect
                  ariaLabel="Baseline"
                  value={baseline?.id ?? ""}
                  onChange={(id) => p.onBaseline(id || null)}
                  options={[{ value: "", label: "No baseline" }, ...comparable.map((r) => ({ value: r.id, label: r.name }))]}
                  triggerLabel={baseline ? <>vs <span className="font-medium text-ink">{baseline.short}</span></> : "Compare to…"}
                  className="h-7 border-transparent bg-transparent text-[11px] text-ink-2 hover:border-transparent hover:bg-hover hover:text-ink"
                  align="end"
                />
              )}
            </div>
          </th>
          {p.columns.map((c) => (
            <th key={c.id} scope="col" aria-sort={ariaSort(p, c.id)} title={c.title} className="group/th relative p-0 font-normal">
              <button type="button" onClick={() => p.onSort(c.id)} aria-label={`Sort by ${c.label}, ${c.unit}`} className="flex h-9 w-full flex-col items-end justify-center pr-2 pl-1 leading-[14px] text-ink-3 hover:bg-shell hover:text-ink">
                <span className={cn("max-w-full truncate text-[11px] font-medium", p.sortKey === c.id ? "text-ink" : "text-ink-2")}>{c.label}</span>
                <span className="inline-flex max-w-full items-center gap-0.5 text-[10px]"><SortArrow p={p} k={c.id} /><span className="truncate">{c.unit}</span></span>
              </button>
              {c.pinned && (
                <IconButton label={`Remove the ${c.label} column`} onClick={() => p.onRemoveColumn(c.id)} className="absolute top-1.5 left-0 bg-bg opacity-0 group-hover/th:opacity-100 hover:text-danger focus-visible:opacity-100 touch:opacity-100">
                  <X className="h-3 w-3" />
                </IconButton>
              )}
            </th>
          ))}
          <th className="p-0 font-normal">{p.addColumn}</th>
          {p.lens && (p.lensColumn ? (
            <th scope="col" aria-sort={ariaSort(p, p.lensColumn.id)} className="p-0 pr-4 pl-2 text-left font-normal">
              {p.lensSort ? <SortButton column={p.lensColumn} sortKey={p.sortKey} sortAsc={p.sortAsc} onSort={p.onSort} /> : <span className="sr-only">{p.lensColumn.label}</span>}
            </th>
          ) : <td />)}
        </tr>
      </thead>
      {/* Before any result there is no order to list the designs in, so a short wait shows none rather than reorder them. */}
      <tbody className={p.busy && p.rows.every((r) => !r.sum) ? "vlsr-late" : undefined}>
        {p.rows.map((r) => <Row key={r.id} r={r} p={p} baseline={baseline} best={best} />)}
      </tbody>
    </table>
  );
}

/** Sorts by the number a lens draws as bars, which has no column of figures to sit above. */
export function SortButton({ column: c, sortKey, sortAsc, onSort }: { column: CompareColumn } & Pick<Props, "sortKey" | "sortAsc" | "onSort">) {
  const on = sortKey === c.id;
  return (
    <button
      type="button"
      onClick={() => onSort(c.id)}
      title={`Sort by ${c.title.charAt(0).toLowerCase()}${c.title.slice(1)}`}
      aria-label={`Sort by ${c.label}, ${c.unit}${on ? `: ${sortAsc ? "ascending" : "descending"}` : ""}`}
      className={cn("inline-flex h-7 max-w-full items-center gap-1 rounded px-1.5 text-[11px] font-medium whitespace-nowrap hover:bg-hover hover:text-ink", on ? "text-ink" : "text-ink-2")}
    >
      <span className="@max-[430px]:sr-only">{c.label}</span>
      {on ? <SortArrow p={{ sortKey, sortAsc }} k={c.id} /> : <ArrowUpDown className="h-3 w-3 shrink-0 text-ink-3" aria-hidden />}
    </button>
  );
}

const ariaSort = (p: Props, key: string) => (p.sortKey === key ? (p.sortAsc ? "ascending" : "descending") : undefined);

function SortArrow({ p, k }: { p: Pick<Props, "sortKey" | "sortAsc">; k: string }) {
  if (p.sortKey !== k) return null;
  const Icon = p.sortAsc ? ArrowUp : ArrowDown;
  return <Icon className="h-3 w-3 shrink-0" aria-hidden />;
}

function Row({ r, p, baseline, best }: { r: CompareRow; p: Props; baseline: CompareRow | null; best: Map<string, number | null> }) {
  const hidden = p.hidden.has(r.id);
  const hover = p.hoverId === r.id;
  const isBase = baseline?.id === r.id;
  const sum = r.sum;
  const ready = Boolean(sum?.feasible);
  // A design tab shows a chip in the format its file states, so a row in another one has no tab to open.
  const opens = Boolean(sum) && !formatOf(r.id) && !sum?.op?.stored;
  const limit = sum && !ready ? limitOf(sum.refused ?? {}) : null;
  // As many lines as the row has room for. The badge makes the first one 4px taller.
  const reason = (badge?: ReactNode) => limit && (
    <div className="text-[11.5px] leading-[15px] [overflow-wrap:anywhere] text-ink-2" style={clamped(1 + Math.floor((p.rowHeight - 26) / 15))} title={limit.reason}>{badge}{limit.reason}</div>
  );
  const act = (fn: () => void) => (e: MouseEvent) => { e.stopPropagation(); fn(); };

  return (
    <tr
      style={{ height: p.rowHeight }}
      onMouseEnter={() => p.onHover(r.id)}
      onMouseLeave={() => p.onHover(null)}
      onFocus={() => p.onHover(r.id)}
      onBlur={() => p.onHover(null)}
      onClick={opens ? () => p.onInspect(r) : undefined}
      className={cn("group border-b border-rule", hover && "bg-shell", opens && "cursor-pointer")}
    >
      <th scope="row" className="p-0 text-left font-normal">
        <DesignCell r={r} p={p} against={baseline && !isBase ? baseline : null} hidden={hidden} onToggle={act(() => p.onToggle(r.id))} />
      </th>

      {sum && ready ? p.columns.map((c, i) => {
        const v = c.value(sum);
        const kept = baseline && !isBase && (c.id === "throughput" || c.id === "energy") ? orderKept(v, c.value(baseline.sum!), p.about?.get(r.id)?.sides, p.about?.get(baseline.id)?.sides) : null;
        return (
          <td key={c.id} className={cn("px-2 text-right whitespace-nowrap", hidden && "opacity-45")}>
            <div className={cn("num text-[12.5px] leading-[18px]", v == null ? "text-ink-3" : "text-ink", v != null && v === best.get(c.id) && "font-bold")}>
              {v == null ? <span title="Not reported">—</span> : c.format(v)}
            </div>
            {baseline && (
              <div className="num h-[15px] text-[10.5px] leading-[15px]" title={kept ? `${orderText(kept)}. Assumed scenarios, not a chance: vlsr compare counts them with every other error.` : undefined}>
                {!isBase ? <Delta cur={v} base={c.value(baseline.sum!)} better={c.better} /> : i === 0 && <span className="text-accent">baseline</span>}
              </div>
            )}
          </td>
        );
      }) : (
        <td colSpan={p.columns.length} className={cn("px-2 text-[11.5px]", hidden && "opacity-45")}>
          {/* Under a lens the reason stands where the drawing would be. The columns may be down to two, too few for a sentence. */}
          {limit ? (
            p.lens ? <span title={limit.reason}><LimitBadge limit={limit} /></span> : reason(<LimitBadge limit={limit} className="mr-1.5 align-[1px]" />)
          ) : (
            <span className="text-ink-3">{p.busy ? <Elapsed>Evaluating…</Elapsed> : "Not evaluated"}</span>
          )}
        </td>
      )}

      <td className="p-0">
        <div className="flex flex-col items-center" style={{ width: ACTIONS_W }}>
          {ready && (
            <IconButton
              label={isBase ? "Stop comparing to this design" : `Compare the others to ${r.short}`}
              aria-pressed={isBase}
              reveal={!isBase}
              onClick={act(() => p.onBaseline(isBase ? null : r.id))}
              className={isBase ? "text-accent" : undefined}
            >
              <Pin className="h-3.5 w-3.5" />
            </IconButton>
          )}
          {r.removable && <IconButton reveal label={`Remove ${r.short}`} onClick={act(() => p.onRemove(r.id))}><X className="h-3.5 w-3.5" /></IconButton>}
        </div>
      </td>

      {p.lens && <td className={cn("py-0 pr-4 pl-4", hidden && "opacity-45")}>{reason() || p.lens(r)}</td>}
    </tr>
  );
}

function DesignCell({ r, p, against, hidden, onToggle }: { r: CompareRow; p: Props; /** What the row is compared to, if anything. */ against: CompareRow | null; hidden: boolean; onToggle: (e: MouseEvent) => void }) {
  const { sum } = r;
  const tall = p.rowHeight >= TALL_ROW, about = p.about?.get(r.id);
  // On one line a cut-off name loses its telling end ("AMD Instinct MI…"), so the short one takes over.
  const name = (tall || r.name.length * 6.7 <= p.nameWidth - 60 ? r.name : r.short).replace(/(\d) nm\b/, "$1\u00a0nm");
  const sides = [about?.sides, against && p.about?.get(against.id)?.sides] as const;
  const kept = tall && against ? orderLine(orderKept(sum?.throughput, against.sum?.throughput, sides[0], sides[1] ?? undefined), orderKept(sum?.energyMj, against.sum?.energyMj, sides[0], sides[1] ?? undefined)) : null;
  const opens = Boolean(sum) && !formatOf(r.id) && !sum?.op?.stored, changed = formatOf(r.id) ? formatFacts(sum?.op) : null;
  const small = "text-[11px] leading-[15px] text-ink-3", clip = tall ? "line-clamp-2" : "truncate", status = about?.proposal ? "proposal, not built" : about?.status && STATUS[about.status];
  const record = about && about.record !== undefined ? (about.record ? (about.status === "design" ? about.record : `Against measurements: ${about.record}`) : "Never compared with a measurement") : null;

  return (
    <div className="flex items-start gap-2 py-2 pr-1 pl-1.5" style={{ maxHeight: tall ? undefined : p.rowHeight - 1 }}>
      <button
        type="button"
        onClick={onToggle}
        aria-pressed={!hidden}
        aria-label={`Show ${r.short} on the chart`}
        title={hidden ? "Show on the chart" : "Hide from the chart"}
        className="group/key -mt-1 grid h-7 w-6 shrink-0 place-items-center rounded hover:bg-hover"
      >
        {hidden ? <EyeOff className="h-3.5 w-3.5 text-ink-3" /> : <TraceSwatch idx={r.idx} size={10} />}
      </button>
      <span className={cn("flex min-w-0 flex-1 flex-col gap-0.5", hidden && "opacity-45")}>
        <span className="flex min-w-0 flex-wrap items-baseline gap-x-1.5">
          {opens ? (
            <button type="button" title={`Open ${r.name}`} className={cn("min-w-0 rounded text-left text-[12.5px] leading-[17px] font-medium text-ink group-hover:text-accent", clip)}>{name}</button>
          ) : (
            <span className={cn("min-w-0 text-[12.5px] leading-[17px] font-medium text-ink", clip)} title={r.name}>{name}</span>
          )}
          {tall && r.id.startsWith("chip:") && <span className={cn(small, "font-mono whitespace-nowrap")}>{chipOf(r.id).slice(5)}</span>}
          {status && tall && <span className={cn(small, "whitespace-nowrap")} title={record ?? undefined}>{status}</span>}
        </span>
        {about?.facts && tall && <span className={cn(small, "line-clamp-3")} title={about.facts}>{about.facts}</span>}
        {sum?.op?.stored && <span className="text-[11px] leading-[15px] text-ink-2"><Elapsed>Past run, running again</Elapsed></span>}
        {sum?.binding && (
          <span className={cn("text-[11.5px] leading-[15px] text-ink-2", clip)} title={`${sum.binding}: the largest part of the step time`}>
            <span className="text-ink-3">Limited by </span>{partName(sum.binding)}
          </span>
        )}
        {sum?.op && (
          <span className={cn(small, tall ? "flex flex-wrap gap-x-1" : "truncate")} title={systemTitle(sum)}>
            <span className="whitespace-nowrap">batch {sum.batch} ·</span>{" "}
            {/* One line has room for one of them. Where a design stops says more about its numbers than how many chips it takes. */}
            {(tall || !sum.beyond) && <span className="whitespace-nowrap">{systemLabel(sum.op)}{sum.formats && " ·"}</span>}{" "}
            {sum.formats && (tall || !sum.beyond) && <span>{formatWords(sum.formats)}</span>}{" "}
            {sum.beyond && <span className={cn("whitespace-nowrap", tall && "basis-full")}>{limitOf(sum.beyond).badge} from {tall && "batch "}{sum.beyond.batch}</span>}
            {sum.formatNote && <span className={cn("text-warn", tall ? "basis-full" : "whitespace-nowrap")} title={sum.formatNote}>{tall ? `Not in the model's own format. ${sum.formatNote}` : "not the model's own format"}</span>}{!tall && sum.formatNote && " "}
            {against?.sum?.formats && sum.formats && against.sum.formats !== sum.formats && <span className={cn("text-warn", tall ? "basis-full" : "whitespace-nowrap")}>{formatWords(sum.formats)} against {formatWords(against.sum.formats)}</span>}{" "}
            {sum.caution && <span className={cn("whitespace-nowrap text-warn", tall && "basis-full")}>{sum.caution[0]}</span>}{!tall && sum.caution && " "}
            {sum.samplerNote && <span className={cn("whitespace-nowrap text-warn", tall && "basis-full")}>speed set by a slow sampler</span>}{!tall && sum.samplerNote && " "}
            {tall && sum.memNote && <span className="basis-full">{sum.memNote}</span>}
          </span>
        )}
        {about?.formats && (sum || !p.busy) && (
          <span className={cn(small, "flex min-w-0 items-center gap-1")} title={about.quality?.long}>
            {p.onFormat && (
              <span onClick={(e) => e.stopPropagation()} className="-ml-1 shrink-0">
                <MenuSelect
                  ariaLabel={`Number format of ${r.short}`}
                  value={formatOf(r.id)}
                  options={about.formats}
                  onChange={(f) => p.onFormat!(r.id, f)}
                  triggerLabel="Number format"
                  className="h-5 border-transparent bg-transparent px-1 text-[11px] text-accent hover:border-transparent hover:bg-hover"
                />
              </span>
            )}
            {about.quality && tall && <span className={cn("min-w-0 line-clamp-2", !about.quality.known && "text-warn")}>Quality: {about.quality.short}</span>}
          </span>
        )}
        {changed && tall && <span className={cn(small, "line-clamp-2")} title={changed}>{changed}</span>}
        {kept && <span className={cn(small, "line-clamp-3")} title="Upper bounds: the errors of the parts are left out, and they only lower it. vlsr compare counts them all.">{kept}</span>}
        {about?.proposal && tall && <span className={cn(small, "line-clamp-4")} title={about.proposal}>{about.proposal}</span>}
        {record && about?.status !== "design" && tall && !sum?.caution && <span className={cn(small, "line-clamp-2")} title={record}>{record}</span>}
      </span>
    </div>
  );
}

/** As many lines of a text as the row has room for. */
const clamped = (lines: number): CSSProperties => ({ display: "-webkit-box", WebkitBoxOrient: "vertical", WebkitLineClamp: Math.max(1, lines), overflow: "hidden" });

function systemTitle(sum: SeriesSummary): string {
  const active = sum.op?.chips ?? 1, installed = sum.op?.installed_chips ?? active;
  return [
    `Batch ${sum.batch}${sum.formats ? `, ${sum.formats}` : ""}.`,
    active < installed && `Power and energy: ${active} of ${installed} installed chips${sum.op?.installed_power_w != null ? ` (${fmtNum(sum.op.installed_power_w, 0)} W with the idle ones)` : ""}.`,
    sum.caution && `${sum.caution[1]}.`,
    sum.samplerNote && `${sum.samplerNote}.`,
    sum.memNote && `The model does not fit in the chip's memory: ${sum.memNote}.`,
    sum.beyond && `Batch ${sum.beyond.batch}: ${limitOf(sum.beyond).reason}`,
  ].filter(Boolean).join(" ");
}
