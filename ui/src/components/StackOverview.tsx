import { askRow } from "../workbench/focus";
import { Fragment, useEffect, useRef, useState } from "react";
import { fmtNum } from "../config";
import { fetchStack, fetchStackHelp, type StackAnswer, type StackNumber, type StackRow } from "../stackOverview";
import { FIRST, type Thread } from "../thread";
import { FIRST_CHIPS, useKnobs } from "../workbench/data";
import first from "../workbench/first.json";
import { Downloads } from "./Downloads";
import { Button, Elapsed, MenuSelect, cn, pressable } from "./ui/primitives";

const LEVELS: Array<[StackRow["level"], string]> = [["circuit", "Circuit"], ["array", "Array"], ["die", "Die"], ["model", "Model"], ["step", "One step"], ["scale", "Many chips"]];
const KIND: Record<StackNumber["kind"], string> = { estimate: "estimate", simulation: "simulated", layout: "from layout", design: "chosen" };

/** Where a time stands on the page's one scale, from a nanosecond to a hundred seconds: 0 to 1. */
export const place = (ms: number) => Math.max(0, Math.min(1, (Math.log10(ms) + 6) / 11));
const TICKS: Array<[number, string]> = [[1e-6, "1 ns"], [1e-3, "1 µs"], [1, "1 ms"], [1e3, "1 s"]];

export const sayTime = (ms: number) => (ms >= 1e3 ? `${fmtNum(ms / 1e3, 2)} s` : ms >= 1 ? `${fmtNum(ms, 1)} ms` : ms >= 1e-3 ? `${fmtNum(ms * 1e3, 1)} µs` : `${fmtNum(ms * 1e6, 1)} ns`);
export const num = (n: StackNumber) => (n.unit === "%" ? `${n.value > 0 && n.value < 0.5 ? "<1" : Math.round(n.value)}%`
  : `${fmtNum(n.value, n.value >= 100 ? 0 : n.value >= 10 ? 1 : 2)} ${n.unit.replace("mm2", "mm²").replace("um2", "µm²")}`);

const title = (phase?: string) => ({ prefill: "Reading prompts", forward: "The forward pass", backward: "The backward pass", training: "The training step" } as Record<string, string>)[phase ?? ""] ?? "Generating";

/** One row's numbers. The time has a column of its own, so it is not said twice. */
const numbersOf = (r: StackRow) => r.numbers.filter((n) => n.name !== "time" && n.name !== "clock" && n.name !== "period" && !n.name.startsWith("shortest clock"));

type StackState = Partial<Thread>;
export interface StackChip { id: string; name: string; facts?: string | null; proposal?: string | null }
interface Column { answer: StackAnswer | null; error: string | null; running: boolean; estimated: number | null }

/** Why a number of chips has no answer, without the engine's short name of the split. */
export const inWords = (refused: string) => refused.replace(/^(tp|ep|pp|dp)( on \d+ chips)?: /, "").replace(/ of hbm\b/, " of HBM").replace(/^each/, "Each");

/** What to try then: fewer sequences where memory runs out, else a copy of the model on each chip. */
export const ways = (t: Pick<Thread, "split" | "users" | "phase">, refused: string): Array<[string, Partial<Thread>]> => {
  const fewer = Math.max(1, Math.floor(t.users / 4)), of = t.phase === "decode" ? "user" : "sequence";
  if (/needs [\d.,]+ GB/.test(refused)) return t.users > 1 ? [[`Try ${fewer} ${of}${fewer > 1 ? "s" : ""}`, { users: fewer }]] : [];
  return t.split !== "dp" ? [["Put a copy on each chip", { split: "dp" }]] : [];
};

/** What the sentence's own words for a limit mean, in the order it says them. */
export const wordsOf = (a: StackAnswer): Array<[string, string]> => {
  const said = new Map((a.rows ?? []).filter((r) => r.limit && r.limit_says && a.sentence?.includes(r.limit)).map((r) => [r.limit!, r.limit_says!]));
  return [...said].sort(([x], [y]) => a.sentence!.indexOf(x) - a.sentence!.indexOf(y));
};

const speed = (a: StackAnswer | null) => a?.rows?.find((r) => r.chosen)?.numbers.find((n) => n.name === "speed")?.value ?? null;

const OPENS = JSON.stringify({ ...FIRST, compare: null, base: FIRST.chip });
/** A chip's answer: the estimate at once, then the engine's. An answer for anything but what is on screen is dropped. */
function useColumn(state: StackState | null, tries: number): Column {
  const key = JSON.stringify([state, tries]);
  const [held, setHeld] = useState<{ key: string } & Column | null>(null);
  useEffect(() => {
    if (!state) return;
    const ctl = new AbortController(), of = state;
    const put = (patch: Partial<Column>) => { if (!ctl.signal.aborted) setHeld((h) => ({ ...(h?.key === key ? h : { answer: null, error: null, running: true, estimated: null }), ...patch, key })); };
    // The page that opens has the engine's answer with it, so that nobody waits for a first look. The engine runs again all the same.
    const stored = JSON.stringify(of) === OPENS ? (first.stack as unknown as StackAnswer) : null;
    put(stored ? { answer: stored } : {});
    fetchStack(of, "estimate", ctl.signal).then((a) => { put(stored && a.ok ? { estimated: speed(a) } : { answer: a, estimated: speed(a) }); if (!a.ok && !a.engine_can) put({ running: false }); return a.ok || a.engine_can; })
      .catch((e: Error) => { put({ error: e.message, running: false }); return false; })
      .then((go) => (go && !ctl.signal.aborted ? fetchStack(of, "run", ctl.signal).then((a) => {
        // The same speed again: the stored rows stay, since they have the other kinds of step too.
        put(stored && a.ok && Math.abs(speed(a)! / speed(stored)! - 1) < 1e-6 ? { running: false } : { answer: a, running: false }); return a.ok; }) : false))
      // The other kinds of step after it: they take a minute or two, and their rows say estimate until then.
      .then((go) => (go && !ctl.signal.aborted ? fetchStack(of, "passes", ctl.signal).then((a) => { if (a.ok) put({ answer: a }); }) : undefined))
      .catch(() => put({ running: false }));
    return () => ctl.abort();
  }, [key]);
  return held?.key === key ? held : { answer: null, error: null, running: true, estimated: null };
}

/** The whole stack for one chip and one model, from a circuit to 64 chips, each level a row. */
export function StackOverview({ thread, chips, beside, onBeside, onFix, onClear, onOpen }: {
  /** The design and its work, the same on every page. */
  thread: Thread;
  chips: StackChip[];
  /** A second chip in a column of its own, as its file has it. */
  beside: string | null;
  onBeside: (id: string | null) => void;
  /** Take a refusal's way out. */
  onFix: (fix: Record<string, unknown>) => void;
  /** The design without its changes. */
  onClear: () => void;
  /** Open a level's page in Circuits. */
  onOpen: (page: string) => void;
}) {
  const [tries, setTries] = useState(0), [open, setOpen] = useState<string | null>(null), [help, setHelp] = useState<{ key: string; text: string | null } | null>(null);
  const state: StackState = { ...thread, compare: null, base: thread.chip }, changes = Object.entries(thread.set);
  const page = useRef<HTMLDivElement>(null);
  const one = useColumn(state, tries), two = useColumn(beside ? { ...state, chip: beside, base: beside, set: {}, format: {} } : null, tries);
  const a = one.answer, key = JSON.stringify(state);
  useEffect(() => {
    if (!a?.ok || help?.key === key) return;
    const ctl = new AbortController();
    if (a.helps) setHelp({ key, text: a.helps });
    else fetchStackHelp(state, ctl.signal).then((text) => { if (!ctl.signal.aborted) setHelp({ key, text }); }, () => undefined);
    return () => ctl.abort();
  }, [a?.ok, key]);
  const other = new Map((two.answer?.rows ?? []).map((r) => [r.level + r.name.replace(/, \d+ users?$/, ""), r]));
  // The engine's number for the best next step comes with its answer; until then the step is named without one.
  const next = (a?.kind === "simulation" && a.helps) || (help?.key === key ? help.text : null), alike = a?.kind === two.answer?.kind;
  const now = speed(a), off = a?.kind === "simulation" && one.estimated && now ? now / one.estimated - 1 : null;
  const options = chips.map((c) => ({ value: c.id, label: c.name, sub: [c.proposal ? "Proposal, not built" : "Our design, not built", c.facts].filter(Boolean).join(". ") }));
  const knobName = new Map(useKnobs(thread.chip, thread.model).knobs?.levels.flatMap((l) => l.knobs.map((k) => [k.id, k.name.charAt(0).toLowerCase() + k.name.slice(1)] as const)) ?? []);
  const nameOf = (id: string) => chips.find((c) => c.id === id)?.name ?? FIRST_CHIPS.find((c) => c.value === id)?.label ?? id;

  return (
    <section ref={page} aria-label="The whole stack for one chip and one model" className="@container bg-bg px-4 pt-3 pb-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[12px]">
        <span className="font-medium text-ink">{nameOf(thread.chip)}</span>
        {changes.length > 0 && <span className="text-ink-2">with {changes.map(([k, v]) => `${knobName.get(k) ?? k} ${v}`).join(", ")} <button type="button" onClick={onClear} className="text-accent hover:underline">Show the chip without {changes.length === 1 ? "it" : "them"}</button></span>}
        <span role="status" className="text-ink-3">{a?.ok ? (a.kind === "simulation" ? `${title(state.phase)} simulated${one.running ? ` on ${new Date(first.made).toLocaleDateString("en-US", { month: "short", day: "numeric" })}, being run again` : a.rows?.some((r) => r.level === "step" && r.kind === "estimate" && !r.refused) ? ", the other steps being run" : ""}` : one.running ? <Elapsed>estimate, the engine is running twice: this design, and the best next step</Elapsed> : "estimate") : one.running ? <Elapsed>working</Elapsed> : ""}
          {off != null && Math.abs(off) >= 0.1 ? `; the estimate had said ${fmtNum(one.estimated!, 1)} tokens/s, ${Math.abs(100 * off).toFixed(0)}% ${off < 0 ? "more" : "less"}` : ""}</span>
        <span className="ml-auto flex items-center gap-1">
          <MenuSelect ariaLabel="Show a second chip" value={beside ?? ""} onChange={(id) => onBeside(id || null)} groups={[{ label: "", options: [{ value: "", label: "No second chip" }] }, { label: "Our designs, not built", options: options.filter((o) => o.value !== thread.chip || changes.length > 0) },
            { label: "Chips for sale", options: [{ value: "#", label: "A100, H100, B200, MI300X and others", sub: "No circuits are published for them. Under Compare chips, below", disabled: true }] }]} triggerLabel={beside ? `Beside ${nameOf(beside)}` : "Add a second chip"} align="end" className="h-7 border-transparent bg-transparent text-accent hover:border-transparent hover:bg-hover" />
          {a?.ok && <Downloads page={page} name={() => `${thread.chip}_${thread.model.split("/").slice(-2)[0]}_stack`} />}
        </span>
      </div>
      {a?.ok && <p className="mt-2 max-w-[1100px] text-[13.5px] leading-[1.45] text-ink">{a.sentence}{next ? ` ${next}` : ""} <button type="button" onClick={() => onOpen(a.rows?.find((r) => r.limits_token)?.page ?? "array")} className="text-accent hover:underline">Change it in Circuits</button></p>}
      {a?.ok && wordsOf(a).length > 0 && <dl aria-label="What these words mean" className="mt-1 max-w-[1100px] text-[12px] leading-[1.45] text-ink-3">{wordsOf(a).map(([word, means]) => <div key={word}><dt className="inline font-medium text-ink-2">{word.charAt(0).toUpperCase() + word.slice(1)}:</dt> <dd className="inline">{means}</dd></div>)}</dl>}
      {a?.ok && [a.note, a.split_note].filter(Boolean).map((n) => <p key={n} className="mt-1 text-[12px] text-warn">{n}.</p>)}
      {one.error && <p role="alert" className="mt-3 flex items-center gap-3 text-[12.5px] text-danger">The server did not answer: {one.error}. <Button size="sm" onClick={() => setTries((n) => n + 1)}>Try again</Button></p>}
      {a && !a.ok && !one.running && (
        <div role="alert" className="mt-3 text-[12.5px] text-ink"><p>{a.reason}{a.reason && !/[.?!]$/.test(a.reason) ? "." : ""}{a.fix?.length ? " This would run:" : ""}</p>
          <div className="mt-2 flex flex-wrap gap-2">{(a.fix ?? []).map((f, i) => <Button key={i} size="sm" onClick={() => onFix(f)}>{String(f.label)}</Button>)}</div></div>
      )}
      {a?.rows && (
        <table aria-label="The stack, level by level" className="mt-2 w-full table-fixed border-collapse text-[12px]">
          <colgroup><col className="w-[25%]" /><col className={beside ? "w-[24%]" : "w-[32%]"} /><col className="w-[8%]" />{beside && <col className="w-[11%]" />}<col /><col className="w-[14%]" /><col className="w-[72px]" /></colgroup>
          <thead><tr className="h-7 border-b border-rule text-left text-[11px] text-ink-3">
            <th className="font-medium">Level</th><th className="font-medium">Numbers</th><th className="pr-3 text-right font-medium">Time</th>{beside && <th className="pr-3 text-right font-medium">{nameOf(beside)}{two.answer?.ok && !alike ? `, ${two.answer.kind === "simulation" ? "simulated" : "still an estimate"}` : ""}</th>}
            <th className="pl-3 font-medium"><span className="relative block h-4" aria-label="Time, each step of the scale a thousand times the last">{TICKS.map(([ms, label]) => <span key={label} className="absolute font-normal whitespace-nowrap" style={{ left: `${100 * place(ms)}%` }}>{label}</span>)}</span></th>
            <th className="pl-3 font-medium">Waits for</th><th className="text-right font-medium">Source</th></tr></thead>
          <tbody>
            {LEVELS.map(([level, title]) => {
              const rows = a.rows!.filter((r) => r.level === level);
              return rows.length > 0 && (
                <Fragment key={level}>
                  <tr><th scope="colgroup" colSpan={beside ? 7 : 6} className="pt-2.5 pb-0.5 text-left text-[11px] font-semibold text-ink-2">{title}</th></tr>
                  {rows.map((r) => {
                    const id = level + r.name, on = open === id, there = other.get(level + r.name.replace(/, \d+ users?$/, "")), toggle = () => setOpen(on ? null : id);
                    return (
                      <Fragment key={id}>
                        <tr onClick={toggle} {...pressable(toggle)} aria-expanded={on} title={r.what} className={cn("cursor-pointer border-t border-rule align-baseline hover:bg-shell", r.limits_token && "bg-accent-soft")}>
                          <td className="py-1.5 pr-3"><span className={cn("text-ink", (r.limits_token || r.chosen) && "font-medium")}>{r.name}</span>{r.limits_token && <span className="ml-2 text-[11px] text-accent">largest part of the token</span>}</td>
                          <td className="py-1.5 pr-3 text-ink-2">{r.refused ? <>{inWords(r.refused)}{level === "scale" && ways(thread, r.refused).map(([label, fix]) => <button key={label} type="button" onClick={(e) => { e.stopPropagation(); onFix(fix); }} onKeyDown={(e) => e.stopPropagation()} className="ml-2 text-accent hover:underline">{label}</button>)}</> : numbersOf(r).slice(0, level === "die" ? 7 : 3).map((n, i) => <span key={n.name} title={KIND[n.kind]}>{i > 0 && ", "}{n.name === n.unit ? "" : `${n.name} `}<span className="num text-ink">{num(n)}</span></span>)}</td>
                          <td className="num py-1.5 pr-3 text-right text-ink">{r.time_ms ? sayTime(r.time_ms) : ""}</td>
                          {beside && <td className="num py-1.5 pr-3 text-right text-ink-2">{there?.time_ms ? <>{sayTime(there.time_ms)}{r.time_ms && alike ? <span className="ml-1.5 text-[11px]">{Math.abs(r.time_ms / there.time_ms - 1) < 0.005 ? "same" : `${(r.time_ms / there.time_ms).toFixed(2)}×`}</span> : null}</> : ""}</td>}
                          <td className="py-1.5 pl-3"><span className="relative block h-3">{TICKS.map(([ms]) => <i key={ms} className="absolute inset-y-[-8px] w-px bg-rule" style={{ left: `${100 * place(ms)}%` }} />)}
                            {r.time_ms ? <i className={cn("absolute inset-y-0 left-0 rounded-r-[2px]", r.limits_token ? "bg-accent" : "bg-ink-3/45")} style={{ width: `${100 * place(r.time_ms)}%` }} /> : null}
                            {there?.time_ms ? <i className="absolute inset-y-[-2px] w-[2px] bg-ink" style={{ left: `${100 * place(there.time_ms)}%` }} title={nameOf(beside!)} /> : null}</span></td>
                          <td className="py-1.5 pl-3 text-ink" title={r.limit_says ?? undefined}>{r.limit ?? ""}</td><td className="py-1.5 text-right text-[11px] text-ink-3">{r.kind ? KIND[r.kind] : ""}</td>
                        </tr>
                        {on && (
                          <tr><td colSpan={beside ? 7 : 6} className="bg-shell px-3 py-2.5 text-[12px] leading-[1.5] text-ink-2">
                            <p>{r.what}{r.limit && r.limit_says ? ` It waits for ${r.limit}: ${r.limit_says.charAt(0).toLowerCase()}${r.limit_says.slice(1)}` : ""}</p>
                            {r.note && <p className="text-warn">{r.note}.</p>}
                            {r.equation && <p className="num mt-1 text-[11.5px] text-ink [overflow-wrap:anywhere]">{r.equation}</p>}
                            <p className="mt-1">{r.numbers.map((n) => `${n.name} ${num(n)} (${KIND[n.kind]})`).join(", ")}</p>
                            <Button size="sm" className="mt-2" onClick={(e) => { e.stopPropagation(); askRow(r.name); onOpen(r.page); }}>Open in Circuits</Button>
                          </td></tr>
                        )}
                      </Fragment>
                    );
                  })}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      )}
      {!a && one.running && <div className="mt-3 h-[420px] text-[12px] text-ink-3"><Elapsed>Working out every level</Elapsed></div>}
      {a?.rows && <p className="mt-2 text-[11px] text-ink-3">Bars share one scale of time; each mark is a thousand times the last. A row opens how it is worked out. No chip here was built: circuits come from routed blocks, the rest is {a.kind === "simulation" ? "simulated or estimated" : "estimated"}.</p>}
    </section>
  );
}
