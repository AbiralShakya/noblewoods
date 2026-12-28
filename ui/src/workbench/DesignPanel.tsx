import { Fragment, useEffect, useId, useMemo, useState } from "react";
import { Button, Input, MenuSelect, cn, type MenuGroup } from "../components/ui/primitives";
import { setThread, type KnobValue, type Thread } from "../thread";
import { useKnobs, useOrder, type Answer, type Knob, type Knobs, type Refusal, type Step } from "./data";
import { baselineValue, check, labelOf, put, sameValue, valueOf } from "./knobs";
import { num, times } from "./format";
import { Hint } from "./Hint";

/** The die: how much of it the design uses, and by what. */
function Die({ die, old }: { die: Answer["die"] | undefined; old: boolean }) {
  if (!die) return <p className="text-[12px] text-ink-3">Working out the die area…</p>;
  const over = die.used_mm2 > die.of_mm2, whole = Math.max(die.of_mm2, die.used_mm2);
  const parts = [...die.parts].sort((a, b) => b.mm2 - a.mm2);
  return (
    <div className={cn(old && "opacity-60")} data-testid="die">
      <div className="flex items-baseline justify-between gap-2 text-[12px]"><span className="text-ink-2">Die used</span><span className={cn("num", over ? "font-medium text-danger" : "text-ink")}>{Math.round(die.used_mm2)} of {Math.round(die.of_mm2)} mm²</span></div>
      <div className="relative mt-1 flex h-2 overflow-hidden rounded-[2px] bg-hover">
        {parts.map((p, i) => <i key={p.name} title={`${p.name}: ${num(p.mm2)} mm²`} className="border-r border-bg" style={{ width: `${(100 * p.mm2) / whole}%`, background: over ? "var(--danger)" : "var(--ink-3)", opacity: 1 - 0.13 * Math.min(i, 5) }} />)}
      </div>
      <p className={cn("mt-1 text-[11px] leading-[1.4]", over ? "text-danger" : "text-ink-3")}>{over ? `${Math.ceil(die.used_mm2 - die.of_mm2)} mm² too much. ` : ""}{parts.slice(0, 4).map((p) => `${p.name} ${Math.round(p.mm2)}`).join(", ")} mm². Estimate</p>
    </div>
  );
}

const near = (r: number) => Math.abs(r - 1) < 2e-3;
/** The area a refusal names. */
const tooLarge = (said: string): Answer["die"] | null => { const m = said.match(/needs ([\d.,]+) mm2?.*? (?:has|of) ([\d.]+)/); return m ? { used_mm2: Number(m[1].replace(/,/g, "")), of_mm2: Number(m[2]), parts: [{ name: "all parts", mm2: Number(m[1].replace(/,/g, "")) }] } : null; };

function Control({ k, value, onChange, name }: { k: Knob; value: KnobValue; onChange: (v: KnobValue) => void; name: string }) {
  const [typed, setTyped] = useState<string | null>(null), why = useId();
  useEffect(() => setTyped(null), [value]);
  if (k.choices?.length) return <MenuSelect ariaLabel={name} className="w-full" value={String(value)} onChange={(v) => onChange(typeof (k.choices!.map((c) => (typeof c === "object" ? c.value : c)).find((c) => String(c) === v)) === "number" ? Number(v) : v)}
    options={k.choices.map((c) => (typeof c === "object" ? { value: String(c.value), label: c.label } : { value: String(c), label: labelOf(k, c) }))} />;
  const now = typed ?? String(value), found = typed === null ? null : check(k, now), wrong = found && "wrong" in found ? found : null;
  const commit = () => { if (typed !== null && found && "value" in found) { onChange(found.value); setTyped(null); } };
  return (
    <div>
      {k.kind === "factor" && !k.assumed && k.min !== undefined && k.max !== undefined && <input type="range" aria-label={`${name}, slider`} className="block w-full accent-accent" min={k.min} max={k.max} step={k.step ?? 0.05} value={Number(value)} onChange={(e) => onChange(Number(e.target.value))} />}
      <Input aria-label={name} aria-invalid={!!wrong} aria-describedby={wrong ? why : undefined} inputMode="decimal" className={cn("num h-6 px-1.5 text-right", wrong && "border-danger")} value={now}
        onChange={(e) => setTyped(e.target.value)} onBlur={commit} onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          if ((e.key === "ArrowUp" || e.key === "ArrowDown") && k.step) { e.preventDefault(); const next = Number(value) + (e.key === "ArrowUp" ? 1 : -1) * k.step; const c = check(k, String(+next.toPrecision(12))); if ("value" in c) onChange(c.value); }
        }} />
      {wrong && <p id={why} role="alert" className="mt-1 text-[11px] text-danger">{wrong.wrong}. <button type="button" className="underline" onMouseDown={(e) => e.preventDefault()} onClick={() => { onChange(wrong.use); setTyped(null); }}>Use {wrong.use.toLocaleString("en-US")}</button></p>}
    </div>
  );
}

function KnobRow({ k, t, base, effect, level }: { k: Knob; t: Thread; base: Knobs | null; effect?: Step; level: string | null }) {
  const now = valueOf(t, k), was = baselineValue(t, k, base), changed = was !== null && !sameValue(now, was);
  const reset = () => setThread((x) => put(x, k.id, sameValue(was, k.value) ? null : was));
  return (
    <li data-knob={k.id} data-changed={changed || undefined} className={cn("group relative grid grid-cols-[minmax(0,1fr)_116px] items-start gap-x-3 border-t border-rule py-1.5 pr-3 pl-2.5", changed ? "border-l-2 border-l-accent bg-accent-soft/40" : "border-l-2 border-l-transparent")}>
      <div className="min-w-0 pt-0.5">
        <div className="text-[12px] leading-[1.35] text-ink">{k.name}</div>
        <div className="text-[11px] leading-[1.4] text-ink-3">{[level, effect?.ratio ? `${labelOf(k, effect.to ?? null)} gives ${[!near(effect.ratio) ? `${times(effect.ratio)} speed` : "", effect.energy_ratio && !near(effect.energy_ratio) ? `${effect.energy_ratio > 1 ? "−" : "+"}${Math.abs(100 * (1 / effect.energy_ratio - 1)).toFixed(1)}% energy` : ""].filter(Boolean).join(", ") || "no change alone"}` : effect?.why ? `${labelOf(k, effect.to ?? null)} ${effect.why}` : null].filter(Boolean).join(". ")}</div>
        </div>
      {(k.help ?? k.note) && <Hint className="group-last:top-auto group-last:bottom-full">{k.help ?? k.note}</Hint>}
      <div className="min-w-0">
        <Control k={k} name={k.name} value={now} onChange={(v) => setThread((x) => put(x, k.id, sameValue(v, k.value) ? null : v), k.id)} />
        <div className="mt-0.5 flex flex-wrap items-center justify-between gap-x-1 text-[11px] leading-[1.4] text-ink-3">
          <span>{k.unit ?? (k.kind === "factor" ? "times ours" : "")}</span>
          {changed ? <button type="button" onClick={reset} aria-label={`Reset ${k.name} to ${labelOf(k, was)}`} className="shrink-0 text-accent hover:underline">was {labelOf(k, was)}, reset</button> : null}
        </div>
      </div>
    </li>
  );
}

export function DesignPanel({ t, answer, refusal, old }: { t: Thread; answer: Answer | null; refusal: Refusal | null; old: boolean }) {
  const { knobs, failed, retry } = useKnobs(t.chip, t.model), base = useKnobs(t.compare?.chip ?? t.base, t.model).knobs, can = knobs?.can ?? [], order = useOrder(t, can.includes("order"));
  const [query, setQuery] = useState(""), [level, setLevel] = useState("all");
  const shown = useMemo(() => {
    const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const all = (knobs?.levels ?? []).flatMap((l) => l.knobs.map((k) => ({ k, level: l })));
    const hit = all.filter(({ k, level: l }) => (level === "all" || l.id === level) && words.every((w) => `${k.name} ${k.help ?? ""} ${k.note ?? ""} ${l.name} ${k.id} ${k.unit ?? ""}`.toLowerCase().includes(w)));
    const weight = (id: string) => { const o = order[id]; return !o ? 0 : o.ratio ? 1 + Math.abs(Math.log(o.ratio)) + 1e-3 * Math.abs(Math.log(o.energy_ratio || 1)) : 0.5; };      // what one step does, then what does not fit, then the work
    return level === "all" && Object.keys(order).length ? hit.map((h, i) => ({ ...h, i })).sort((a, b) => weight(b.k.id) - weight(a.k.id) || a.i - b.i) : [...hit].sort((a, b) => Number(a.level.id === "circuit") - Number(b.level.id === "circuit"));
  }, [knobs, query, level, order]);
  const [all, setAll] = useState(false);
  const chips = knobs?.chips ?? [], sorted = level === "all" && Object.keys(order).length > 0;
  // Until they are searched for, or changed, settings whose next step moves neither speed nor energy, and gains somebody assumes, wait behind one line.
  const quiet = ({ k }: { k: Knob }) => { const e = order[k.id], now = valueOf(t, k), was = baselineValue(t, k, base); return sorted && !query.trim() && (was === null || sameValue(now, was)) && (!!k.assumed || (!!e?.ratio && near(e.ratio) && (!e.energy_ratio || near(e.energy_ratio)))); };
  const idle = shown.filter(quiet), listed = all ? [...shown.filter((x) => !quiet(x)), ...idle] : shown.filter((x) => !quiet(x));
  const has = (id: string) => chips.some((c) => c.value === id);
  const against: MenuGroup[] = [{ label: "", options: [{ value: "now", disabled: !!refusal, label: "The design as it is now", sub: "Later changes are compared with it" }, ...(t.compare ? [{ value: "kept", label: `${t.compare.chip}, as it was`, sub: "The design you kept" }] : [])] }, { label: "Chips", options: has(t.base) ? chips : [...chips, { value: t.base, label: t.base }] }];
  return (
    <section aria-label="Your design" className="flex min-h-0 w-[312px] shrink-0 flex-col border-r border-rule bg-bg @max-[760px]:w-full @max-[760px]:border-r-0">
      <div className="flex flex-col gap-2.5 border-b border-rule px-3 py-2.5">
        <h2 className="text-[13px] font-semibold text-ink"><span className="num mr-1.5 text-ink-3">1</span>Change your design</h2>
        <div className="grid grid-cols-[84px_minmax(0,1fr)] items-center gap-x-2 gap-y-1.5 text-[12px] text-ink-2">
          <span>Start from</span><MenuSelect ariaLabel="Start from" className="w-full" value={t.chip} onChange={(chip) => setThread((x) => ({ chip, set: {}, format: {}, base: can.includes("compare") ? x.base : chip }))} options={has(t.chip) ? chips : [...chips, { value: t.chip, label: t.chip }]} />
          {can.includes("compare") && <><span>Compare with</span><MenuSelect ariaLabel="Compare with" className="w-full" value={t.compare ? "kept" : t.base} onChange={(v) => { if (v === "now") setThread((x) => ({ compare: { ...x, compare: null } })); else if (v !== "kept") setThread({ base: v, compare: null }); }} groups={against} /></>}
        </div>
        <Die die={refusal ? refusal.die ?? tooLarge(refusal.reason) ?? answer?.die : answer?.die} old={old} />
        <div className="flex items-center gap-2">
          <Input type="search" aria-label="Search the settings" placeholder="Search settings" className="h-6 min-w-0 flex-1" value={query} onChange={(e) => setQuery(e.target.value)} />
          <MenuSelect ariaLabel="Level" className="w-[118px]" value={level} onChange={setLevel} options={[{ value: "all", label: "All levels" }, ...(knobs?.levels ?? []).filter((l) => l.knobs.length).map((l) => ({ value: l.id, label: l.name }))]} />
        </div>
        <div className="flex items-center justify-between gap-2 text-[11px] text-ink-3"><span>{sorted ? "Largest effect first, one step each, estimated" : knobs ? `${shown.length} settings` : ""}</span>
          <Button size="sm" disabled={!Object.keys(t.set).length && !Object.keys(t.format).length} onClick={() => setThread({ set: {}, format: {} })}>Start from this chip</Button></div>
      </div>
      {failed && <div role="alert" className="flex items-start gap-2 px-3 py-2 text-[12px] text-danger"><span className="min-w-0 flex-1">{failed}</span><Button size="sm" onClick={retry}>Try again</Button></div>}
      {!knobs && !failed && <p role="status" className="px-3 py-3 text-[12px] text-ink-3">Reading the chip file…</p>}
      <ul className="min-h-0 flex-1 overflow-y-auto border-b border-rule @max-[760px]:max-h-[360px]" aria-label="Settings">
        {listed.map(({ k, level: l }, i) => <Fragment key={k.id}>{!sorted && listed[i - 1]?.level.id !== l.id && <li className="border-t border-rule bg-shell px-3 py-1 text-[11px] font-semibold text-ink-2">{l.name}</li>}<KnobRow k={k} t={t} base={base} effect={order[k.id]} level={sorted ? l.name : null} /></Fragment>)}
        {idle.length > 0 && <li className="border-t border-rule px-3 py-2 text-[12px]"><button type="button" aria-expanded={all} className="text-accent hover:underline" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show ${idle.length} more settings`}</button></li>}
        {knobs && !shown.length && <li className="flex items-center justify-between gap-2 px-3 py-3 text-[12px] text-ink-2">No setting matches. <Button size="sm" onClick={() => { setQuery(""); setLevel("all"); }}>Show all</Button></li>}
      </ul>
    </section>
  );
}
