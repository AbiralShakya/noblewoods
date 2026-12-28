import { Fragment } from "react";
import { cn } from "../components/ui/primitives";
import { SPLITS } from "../thread";
import type { Answer, Row } from "./data";
import { Hint } from "./Hint";
import { LIMITS, helpOf } from "./words";
import { barScale, judged, levelName, lostLine, more, nothing, num, racks, same, times, topDown, unitOf } from "./format";

/** The rack's own words, without its codes. */
const reason = (why: string) => why.replace(/^(tp|pp|ep|dp)( on \d+ chips)?: /, "").replace(/(\d+) chips > (\d+) attention heads/, "a matrix is cut by attention heads, and this model has $2").replace(/(\d+) stages > (\d+) layers/, "this model has $2 layers").replace(/ of hbm and has /, " of HBM and has ");
const TERMS: Record<string, string> = { tokens: "tokens", loader: "weight loader", sum_ports: "sum ports", bus: "bus", wait: "wait for a sum" };

function Change({ ratio, x }: { ratio: number | null; x: (r: number) => number }) {
  if (ratio == null || ratio <= 0) return <span className="text-ink-3">none</span>;
  const w = same(ratio) ? 0 : x(ratio);
  return (
    <span className="flex items-center gap-2">
      <span aria-hidden className="relative h-3 min-w-[56px] flex-1"><i className="absolute inset-y-0 left-1/2 w-px bg-rule-strong" />{w !== 0 && <i className="absolute inset-y-[2px]" style={{ left: w > 0 ? "50%" : `${50 + w}%`, width: `${Math.abs(w)}%`, background: w > 0 ? "var(--ok)" : "var(--danger)" }} />}</span>
      <span className={cn("num w-12 shrink-0 text-right", same(ratio) ? "text-ink-3" : "font-medium text-ink")}>{times(ratio)}</span>
    </span>
  );
}
const behind = (r?: number | null) => { if (!r) return ""; const p = Math.round(100 * (1 - (r > 1 ? 1 / r : r))); return p < 1 ? ", level with it" : `, ${p}% behind`; };
/** A runner-up this far back is no limit to speak of. */
const far = (r?: number | null) => !!r && Math.max(r, 1 / r) > 5;
const share = (x?: number | null) => (x == null ? "" : `${Math.round(100 * x)}%`);
function Limit({ r }: { r: ReturnType<typeof racks> }) {
  const a = r.limit_before, b = r.limit_after;
  if (!a && !b) return null;
  return <>
    <span className="text-ink">{a && b && a !== b ? <>{a} <span aria-label="then" className="text-ink-3">→</span> {b}</> : b ?? a}</span>
    {r.runner_up && r.network_after == null && !far(r.runner_up_ratio) && <span className="text-ink-3">{`; then ${r.runner_up}${behind(r.runner_up_ratio)}`}</span>}
    {r.each && <span className="text-ink-3">{num(r.each[0]) === num(r.each[1]) ? `; ${num(r.each[1])} a chip` : `; ${num(r.each[0])} → ${num(r.each[1])} a chip`}</span>}
    {r.network_after != null && <span className="text-ink-3">{share(r.network_before) === share(r.network_after) ? `; network ${share(r.network_after)}` : `; network ${share(r.network_before)} → ${share(r.network_after)}`}</span>}
  </>;
}

const LevelHead = ({ name, wide }: { name: string; wide: number }) => <tr><th scope="rowgroup" colSpan={wide} className="border-t border-rule-strong px-2 pt-1.5 pb-0 pl-3 text-left text-[11px] font-semibold text-ink-2">{name}</th></tr>;

/** Says nothing until two chips differ: one chip at its own traffic is one that never waits. */
const TWICE = "chip.mj_same_traffic";

/** Every level at once, for the baseline and for this design. Until something differs there is one design, and one column. */
export function LevelsTable({ answer, estimate, changed, old, open, onOpen, onSplit }: { /** Another split of the model, for a number of chips this one cannot do. */ onSplit: (to: "ep" | "dp" | "tp") => void; answer: Answer; changed: string[]; estimate: Answer | null; old: boolean; open: string | null; onOpen: (r: Row) => void }) {
  const skipped = [...(answer.skipped ?? [])].sort((a, b) => b.chips - a.chips), told = answer.rows.map(racks), plain = told.every((r) => r.ratio == null || same(r.ratio)) && !changed.length, rows = topDown(told).filter((r) => !plain || r.id !== TWICE), x = barScale(told), said = changed.length && told.every((r) => same(r.ratio)) ? nothing(answer.rows, changed) : lostLine(told), next = answer.next;
  const guess = (r: Row) => { const e = r.kind === "simulation" ? estimate?.rows.map(racks).find((q) => q.id === r.id)?.after : null; return e && r.after && Math.abs(e / r.after - 1) > 0.05 ? e : null; };
  return (
    <div className={cn("transition-opacity", old && "opacity-50")}>
      <table className="w-full table-fixed text-[12px]" aria-label="What the design does at every level">
        <colgroup>{plain ? <><col className="w-[34%]" /><col className="w-[18%]" /></> : <><col className="w-[22%]" /><col className="w-[10%]" /><col className="w-[15%]" /><col className="w-[17%]" /></>}<col /><col className="w-[12%]" /></colgroup>
        <thead><tr className="text-left text-[11px] text-ink-3">{(plain ? ["Level", "This chip", "What limits it", "Source"] : ["Level", "Baseline", "Yours", "Change, above 1 is better", "What limits it, before → after", "Source"]).map((h, i) => <th key={h} scope="col" className={cn("sticky top-0 z-10 border-b border-rule bg-bg px-2 py-1.5 font-normal first:pl-3", (i === 1 || (i === 2 && !plain)) && "text-right")}>{h}</th>)}</tr></thead>
        <tbody>
          {skipped.length > 0 && <><LevelHead wide={plain ? 4 : 6} name={levelName({ level: "scale", id: "scale" } as Row)} />{skipped.map((x) => { const to = answer.rows.some((r) => r.id === "layer.experts") ? "ep" : x.why.startsWith("tp") ? "dp" : "tp", memory = /needs/.test(x.why); return (
            <tr key={x.chips} data-skipped={x.chips}><th scope="row" className="border-t border-rule/60 px-2 py-[3px] pl-3 text-left align-top font-normal text-ink">{x.chips} chips</th>
              <td colSpan={plain ? 3 : 5} className="border-t border-rule/60 px-2 py-[3px] align-top text-ink-2">Cannot: {reason(x.why)}.{!memory && !x.why.startsWith(to) && <> <button type="button" className="text-accent hover:underline" onClick={() => onSplit(to)}>Use {SPLITS[to]}</button></>}</td></tr>); })}</>}
          {rows.map((r, i) => {
            const first = i === 0 || levelName(rows[i - 1]) !== levelName(r), on = open === r.id, g = guess(r);
            return (
              <Fragment key={r.id}>
                {first && !(skipped.length > 0 && levelName(r) === "Many chips") && <LevelHead wide={plain ? 4 : 6} name={levelName(r)} />}
                <tr data-row={r.id} data-kind={r.kind} aria-selected={on} className={cn("group/row cursor-pointer hover:bg-hover", on && "bg-accent-soft/60")} onClick={() => onOpen(r)}>
                  <th scope="row" className={cn("group relative px-2 py-[3px] pl-3 text-left align-top font-normal", "border-t border-rule/60")}>
                    <button type="button" aria-expanded={on} className="text-left text-ink hover:underline" onClick={(e) => { e.stopPropagation(); onOpen(r); }}>{r.name}</button>{helpOf(r.id) && <Hint>{helpOf(r.id)}</Hint>}
                  </th>
                  {!plain && <td data-cell="before" className={cn("num px-2 py-[3px] text-right align-top text-ink-2", "border-t border-rule/60")}>{num(r.before == null ? null : r.before / unitOf(r)[1])}</td>}
                  <td data-cell="after" className={cn("num px-2 py-[3px] text-right align-top text-ink", "border-t border-rule/60")}>{num(r.after == null ? null : r.after / unitOf(r)[1])} <span className="font-sans text-[11px] text-ink-3">{unitOf(r)[0]}</span></td>
                  {!plain && <td data-cell="ratio" className={cn("px-2 py-[3px] align-top", "border-t border-rule/60")}>{judged(r) ? <Change ratio={r.ratio} x={x} /> : <span className="num block text-right text-ink-3">{more(r)}</span>}</td>}
                  <td className={cn("px-2 py-[3px] align-top leading-[1.4]", "border-t border-rule/60", "group relative")}><Limit r={r} />{LIMITS[r.limit_after ?? ""] && <Hint className="right-2 left-auto">{r.limit_after}: {LIMITS[r.limit_after!]}</Hint>}</td>
                  <td className={cn("px-2 py-[3px] align-top text-[11px] leading-[1.4] text-ink-3", "border-t border-rule/60")}>{r.kind}{g ? <span className="text-ink-2" title={`The estimate said ${num(g)} ${r.unit}`}>, est. {num(g / unitOf(r)[1])}</span> : null}</td>
                </tr>
              </Fragment>
            );
          })}
        </tbody>
      </table>
      {(said || next) && <p data-testid="lost" className="border-t border-rule-strong px-3 py-2 text-[12.5px] leading-[1.5] text-ink">{said} {!next ? null : same(next.ratio) ? `Next limit: ${next.limit}, and another one is level with it.` : `Next limit: ${next.limit}. If it took no time, one chip would be ${times(next.ratio)} as fast.`}</p>}
    </div>
  );
}

/** A tile's clocks, term by term: the largest sets the time. */
export function Terms({ r }: { r: Row }) {
  const all = Object.entries(r.terms ?? {}).filter((e): e is [string, number] => e[1] != null);
  if (!all.length) return null;
  const most = Math.max(...all.map(([, v]) => v));
  const was = r.terms_before ?? {};
  return <dl className="flex flex-wrap gap-x-5 gap-y-1 text-[12px]" aria-label="Clocks of a tile, term by term">{all.map(([k, v]) => <div key={k} className="flex gap-1.5"><dt className="text-ink-2">{TERMS[k] ?? k.replace(/_/g, " ")}</dt><dd className={cn("num", v === most ? "font-semibold text-ink" : "text-ink-2")}>{was[k] != null && num(was[k]) !== num(v) ? `${num(was[k])} → ` : ""}{num(v)}</dd></div>)}<div className="text-ink-3">{r.unit}; the largest sets the time</div></dl>;
}
