import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Document, parseDocument } from "yaml";
import { Button, MenuSelect, cn } from "../components/ui/primitives";
import type { Control, Ctx, Facts, Note, Opt, PointResult, StackView, Sweep } from "./types";
import { GROUPS, NOTES } from "./notes";
import { WORTH, shareOf } from "./worth";
import { setPath, stated } from "./chipfile";
import { Downloads } from "../components/Downloads";
import { downloadText } from "../util";

const VIEWS = Object.values(import.meta.glob<{ view: StackView }>("./views/*.ts", { eager: true })).map((m) => m.view).sort((a, b) => a.order - b.order);

function ControlRow({ c }: { c: Control }) {
  if (c.type === "check") return <label className="flex items-center gap-2 text-[12px] text-ink-2"><input type="checkbox" className="accent-accent" checked={c.value} onChange={(e) => c.set(e.target.checked)} />{c.label}</label>;
  return (
    <div className="grid grid-cols-[minmax(0,118px)_minmax(0,1fr)] items-center gap-3 text-[12px]">
      <span className="text-ink-2">{c.label}</span>
      {c.type === "select"
        ? <MenuSelect ariaLabel={c.label} value={String(c.value)} onChange={c.set} options={c.options.map(([value, label]) => ({ value: String(value), label }))} className="w-full" />
        : <span className="flex min-w-0 items-center gap-2"><input type="range" aria-label={c.label} className="min-w-0 flex-1 accent-accent" min={c.min} max={c.max} step={c.step} value={c.value} onChange={(e) => c.set(Number(e.target.value))} /><span className="num w-16 shrink-0 text-right text-ink">{c.format ? c.format(c.value) : `${c.value}${c.unit ? ` ${c.unit}` : ""}`}</span></span>}
    </div>
  );
}

const KV = ({ rows }: { rows: Array<[string, string]> }) => <dl className="grid grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-[12px] leading-[1.35]">{rows.map(([k, v], i) => <div key={i} className="contents"><dt className="text-ink-2">{k}</dt><dd className="num text-right text-ink">{v}</dd></div>)}</dl>;

function FactsBox({ f }: { f: Facts }) {
  const tot = f.bars?.parts.reduce((s, p) => s + p[1], 0) || 1;
  return (
    <div className="flex flex-col gap-3 text-[12px]">
      {f.bars && <div><div className="mb-2 flex h-3 overflow-hidden rounded-[4px] bg-hover">{f.bars.parts.map(([k, v], i) => <i key={k} title={k} style={{ width: `${(100 * v) / tot}%`, background: `var(--s${(i % 7) + 1})` }} />)}</div>
        <ul className="flex flex-col gap-1">{f.bars.parts.map(([k, v], i) => <li key={k} className="flex items-center gap-2"><i className="h-2 w-2 shrink-0 rounded-[2px]" style={{ background: `var(--s${(i % 7) + 1})` }} /><span className="flex-1 text-ink-2">{k}</span><span className="num">{v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toPrecision(2)} {f.bars!.unit}</span></li>)}</ul></div>}
      {f.rows && <KV rows={f.rows} />}
      {f.equations && <pre className="overflow-x-auto rounded-[5px] bg-shell p-2 font-mono text-[11px] leading-5 text-ink">{f.equations.join("\n")}</pre>}
      {f.notes?.map((n, i) => <p key={i} className="leading-[1.45] text-ink-2">{n}</p>)}
      {f.sources?.length ? <details className="text-ink-3"><summary className="cursor-pointer">Sources</summary><ul className="mt-1 list-disc pl-4">{f.sources.map((s) => <li key={s} className="break-words">{s}</li>)}</ul></details> : null}
    </div>
  );
}

const Section = ({ title, right, children }: { title: string; right?: React.ReactNode; children: React.ReactNode }) => <section className="border-b border-rule px-4 py-3"><div className="mb-2 flex items-center justify-between gap-2"><h3 className="text-[12px] font-semibold text-ink">{title}</h3>{right}</div>{children}</section>;

/** A step's governing equations with this chip's values, and changes to the chip file to try on it. */
function NoteBox({ n, ctx, o, active, go }: { n: Note; ctx: Ctx; o: Opt; active: string | null; go: (s: Sweep | null) => void }) {
  const eqs = n.equations.map((e) => [e.eq, e.value(ctx, o)] as const), h = "mb-1 text-[12px] font-semibold text-ink";
  return (
    <section className="flex flex-col gap-3.5 border-b border-rule px-4 py-4 text-[12.5px] leading-[1.5] text-ink-2">
      {eqs.length > 0 && <div><h3 className={h}>Equations</h3><dl className="rounded-[5px] bg-shell px-2.5 py-1.5 font-mono text-[11.5px] leading-[1.5]">{eqs.map(([q, v]) => <div key={q} className="border-t border-rule py-1 first:border-t-0"><dt className="text-ink-2">{q}</dt><dd className="text-ink">{v ?? "—"}</dd></div>)}</dl></div>}
      {n.sweeps.length > 0 && <div><h3 className={h}>Changes</h3><ul className="flex flex-col">{n.sweeps.map((s) => <li key={s.change} className="flex items-start gap-3 border-t border-rule py-1.5"><p className="min-w-0 flex-1 text-ink">{s.change}</p><Button size="sm" aria-pressed={active === s.change} onClick={() => go(active === s.change ? null : s)}>{active === s.change ? "Revert" : "Apply"}</Button></li>)}</ul></div>}
    </section>
  );
}

/** A change of a page's list that is in the chip file, and what the page's drawing showed before it. */
type Applied = { id: string; change: Sweep; opts: Opt };

/** The pages behind the workbench, in order. */
export const PAGES = VIEWS.map((v) => ({ id: v.id, title: v.title, group: GROUPS[v.id] }));

/** The design a page is about, when the workbench opens it: its chip file and that of what it is compared with. */
export interface Design {
  page: string; spec: string; baseSpec: string;
  /** The design and its work in words. */
  about: string;
  /** What the page was opened from, and the options that show just that; null while it waits for the run. */
  from: string; focus: (run: PointResult | null) => Opt | null;
  /** The kind of operation the row is about, for the time before the run says which one takes longest. */
  kind: string | null;
  /** Takes the changes that are settings of the design and gives back whether it took them all. null takes a setting back. */
  take: (changes: Array<[path: string, value: unknown]>) => boolean;
  /** Whether the design has these values now. */
  has: (changes: Array<[path: string, value: unknown]>) => boolean;
}

/** While the pages' data are read. It counts, so that a slow start does not look like a stopped one. */
function Opening() {
  const [s, setS] = useState(0);
  useEffect(() => { const from = Date.now(), t = setInterval(() => setS(Math.round((Date.now() - from) / 1000)), 1000); return () => clearInterval(t); }, []);
  return <div role="status" className="grid flex-1 place-content-center gap-1 p-6 text-center text-[12px] text-ink-2"><p>Reading circuit tables, layouts and link budgets, {s} s</p><p className="text-ink-3">About 20 s the first time after the server starts</p></div>;
}

/** The walk from a wire to a token. Every step reads one chip file and one engine run. */
export default function StackTab({ workload, dark, design }: { workload: Ctx["workload"]; dark: boolean; design?: Design }) {
  const [fixed, setFixed] = useState<{ spec: string; steps: Record<string, any>; corrected: Record<string, Record<string, string>> } | null>(null);
  const [failed, setFailed] = useState<string | null>(null), [tries, setTries] = useState(0), page = useRef<HTMLDivElement>(null);
  const [text, setText] = useState("");
  const [bad, setBad] = useState<string | null>(null);
  const [own, setId] = useState(() => VIEWS.find((v) => `#stack-${v.id}` === location.hash)?.id ?? VIEWS[0].id);
  const [opts, setOpts] = useState<Record<string, Opt>>(() => Object.fromEntries(VIEWS.map((v) => [v.id, { ...v.options }])));
  const [run, setRun] = useState<PointResult | null>(null);
  const [ours, setOurs] = useState<Record<string, PointResult>>({});        // the chip file as it came, one run for each workload
  const [refused, setRefused] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [, setNonce] = useState(0);
  const [applied, setApplied] = useState<Applied[]>([]), [waited, setWaited] = useState(0);
  const shown = useRef(""), viewer = useRef(Math.random().toString(36).slice(2));
  const doc = useRef<Document | null>(null), base = useRef("");
  const id = design && VIEWS.some((v) => v.id === design.page) ? design.page : own, view = VIEWS.find((v) => v.id === id) ?? VIEWS[0];
  const given = useRef(design); given.current = design;

  useEffect(() => { let on = true; fetch("/api/stack").then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status} ${r.statusText}`)))).then((d) => { if (!on) return; const g = given.current, now = g?.spec ?? d.spec; doc.current = parseDocument(now); setText(now); setFixed({ ...d, spec: g?.baseSpec ?? d.spec }); }, (e) => on && setFailed(e.message)); return () => { on = false; }; }, [tries]);

  const write = useCallback((t: string, applied: Applied[] = []) => {
    setApplied(applied); setText(t); const d = parseDocument(t);
    if (d.errors.length || typeof d.toJS() !== "object" || d.toJS() === null) { setBad((d.errors[0]?.message ?? "This is not a chip file").split("\n")[0]); return; }
    doc.current = d; setBad(null);
  }, []);
  // The workbench changed the design: this page is about the new one, and what was edited here alone is gone.
  useEffect(() => { if (!design || !fixed) return; if (fixed.spec !== design.baseSpec) { setFixed({ ...fixed, spec: design.baseSpec }); setOurs({}); } setRefused(null); write(design.spec); }, [design?.spec, design?.baseSpec, !fixed]);
  const ctx: Ctx | null = useMemo(() => {
    if (!fixed || !doc.current) return null;
    const spec = stated((doc.current.toJS() ?? {}) as Record<string, unknown>, fixed.corrected);
    const get = <V,>(path: string, otherwise: V): V => { let x: any = spec; for (const k of path.split(".")) x = x?.[k]; return x === undefined || x === null || (typeof x === "object" && typeof otherwise !== "object") ? otherwise : (x as V); };
    return {
      spec, get, run, data: fixed.steps[id], all: fixed.steps, workload, dark, redraw: () => setNonce((n) => n + 1),
      edit: (changes) => { if (given.current?.take(changes)) return; const d = parseDocument(doc.current!.toString()); for (const [p, v] of changes) setPath(d, p, v); write(d.toString({ lineWidth: 0 })); },
      rack: (q) => fetch("/api/stack/rack", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...workload, ...q, viewer: viewer.current }) }).then((r) => r.json()),
      circuit: (q) => fetch("/api/stack/circuit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...workload, ...q, viewer: viewer.current }) }).then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." })),
      follow: (q) => fetch("/api/stack/follow", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), model: workload.model, context: workload.context, ...q, viewer: viewer.current }) }).then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." })),
      price: (q) => fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...q, viewer: `${viewer.current}-ops` }) }).then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." })),
    };
  }, [fixed, text, bad, run, id, workload, dark, write]);

  // One run for the chip and workload on screen. A newer edit stops an older run on the server.
  useEffect(() => {
    if (!fixed || bad) return; let on = true; setBusy(true);
    const wait = setTimeout(() => {
      fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...workload, viewer: viewer.current }) })
        .then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." }))
        .then((x: PointResult) => { if (!on || x.superseded) return; setBusy(false); if (x.ok) { setRefused(null); setRun(x); } else setRefused(x.reason ?? "The engine gave no reason."); });
    }, 600);
    return () => { on = false; clearTimeout(wait); };
  }, [fixed, text, bad, workload.model, workload.phase, workload.batch, workload.context]);

  // The same workload on the chip file as it came, to compare with. The server keeps it, so it is run once.
  const same = !!fixed && text === fixed.spec, load = JSON.stringify([workload.model, workload.phase, workload.batch, workload.context]);
  const now = run?.request && JSON.stringify([run.request.model, run.request.phase, run.request.batch, run.request.context]) === load;
  useEffect(() => {
    if (!fixed || same || busy || refused || ours[load]) return; let on = true;
    fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: fixed.spec, ...workload, viewer: `${viewer.current}-ours` }) })
      .then((r) => (r.ok ? r.json() : null), () => null).then((x: PointResult | null) => { if (on && x?.ok) setOurs((all) => ({ ...all, [load]: x })); });
    return () => { on = false; };
  }, [fixed, same, busy, refused, load, ours]);
  useEffect(() => { if (!busy) { setWaited(0); return; } const from = Date.now(), t = setInterval(() => setWaited(Math.round((Date.now() - from) / 1000)), 1000); return () => clearInterval(t); }, [busy, load, text]);

  // Opened from a row: that row's operation, layer or number of chips first. Once for each opening, so that a choice made on the page stays.
  const opened = useRef("");
  useEffect(() => {
    if (!design) return; const key = `${design.page} ${design.from}`; if (opened.current === key) return;
    const to = design.focus(run); if (!to) return;
    opened.current = key; setOpts((all) => ({ ...all, [design.page]: { ...all[design.page], ...to } }));
  }, [design?.page, design?.from, run]);
  useEffect(() => { (window as any).stack = { go: (to: string) => { if (VIEWS.some((v) => v.id === to)) setId(to); } }; }, []);
  const o = useMemo(() => (design?.kind && opened.current !== `${design.page} ${design.from}` ? { ...opts[id], kind: design.kind } : opts[id]), [opts, id, design?.kind, design?.page, design?.from]);
  const setO = useCallback((patch: Opt) => setOpts((all) => ({ ...all, [id]: { ...all[id], ...patch } })), [id]);
  useEffect(() => {
    if (!ctx || shown.current === id) return; shown.current = id; if (!design) history.replaceState(null, "", `#stack-${id}`);
  }, [ctx, id, design]);
  // An address typed or a link followed while the page is open.
  useEffect(() => { const go = () => { const to = VIEWS.find((v) => `#stack-${v.id}` === location.hash); if (to) setId(to.id); }; window.addEventListener("hashchange", go); return () => window.removeEventListener("hashchange", go); }, []);

  // The chip file is the one that came plus the changes in force, in order. One page has one change in force at a time. An edit by hand
  // keeps what the changes did and ends their Revert buttons: from there "Back to the first chip" is the way back.
  const attempt = (t: Sweep | null) => {
    if (!fixed || !ctx) return;
    // A change that is a setting of the design goes there, and so to every other page.
    const was0 = NOTES[id]?.sweeps.find((s) => s.edit && design?.has(s.edit)), changes = t?.edit ?? (!t && was0 ? was0.edit!.map(([p]): [string, unknown] => [p, null]) : null);
    if (design && changes && design.take(changes)) { if (t?.set) setO(t.set); return; }
    const mine = applied.find((a) => a.id === id), rest = applied.filter((a) => a.id !== id), was = mine?.opts ?? opts[id];
    const next = t ? [...rest, { id, change: t, opts: was }] : rest;
    setOpts((all) => ({ ...all, [id]: { ...was, ...(t?.set ?? {}) } }));
    if (!t?.edit && !mine?.change.edit) { setApplied(next); return; }
    const from = applied.some((a) => a.change.edit) ? base.current : text; base.current = from;
    const d = parseDocument(from); for (const a of next) for (const [p, v] of a.change.edit ?? []) setPath(d, p, v);
    write(next.some((a) => a.change.edit) ? d.toString({ lineWidth: 0 }) : from, next);
  };
  const back = () => { setOpts((all) => ({ ...all, ...Object.fromEntries(applied.map((a) => [a.id, a.opts])) })); write(fixed!.spec); };

  if (failed) return <div role="alert" className="grid flex-1 place-content-center justify-items-center gap-3 p-6 text-[12px] text-ink-2"><p>This page could not load: {failed}</p><Button size="sm" onClick={() => { setFailed(null); setTries((n) => n + 1); }}>Try again</Button></div>;
  if (!ctx) return <Opening />;
  const facts = view.facts?.(ctx, o), controls = view.controls?.(ctx, o, setO) ?? [];
  // The picture is of another workload than the one chosen: say so, and do not draw it at full strength.
  const q = run?.request, old = busy && !!q && (q.model !== workload.model || q.phase !== workload.phase || q.batch !== workload.batch || q.context !== workload.context);
  const before = !same && now && !busy ? ours[load] : null, edits = applied.filter((a) => a.change.edit);
  const d = (a: number, b?: number | null) => (b && Math.abs(a / b - 1) > 5e-4 ? `${a > b ? "+" : "−"}${Math.abs(100 * (a / b - 1)).toFixed(1)}%` : "");
  return (
    <div className="@container flex min-h-0 min-w-0 flex-1">
      {/* A narrow pane has room for one column: the step's menu, its drawing, then its note. */}
      <div className="flex min-h-0 min-w-0 flex-1 @max-[820px]:flex-col @max-[820px]:overflow-y-auto">
      <div className={cn("hidden shrink-0 border-b border-rule bg-bg px-3 py-2", !design && "@max-[820px]:block")}>
        <MenuSelect ariaLabel="Step" className="w-full" value={id} onChange={setId} options={VIEWS.map((v, i) => ({ value: v.id, label: `${i + 1}. ${v.title}` }))} />
      </div>
      <nav aria-label="Circuits, from the model to the wire" className={cn("w-40 shrink-0 flex-col overflow-y-auto border-r border-rule bg-shell py-2 @max-[820px]:hidden @max-[900px]:w-32", design ? "hidden" : "flex")}>
        {VIEWS.map((v, i) => <div key={v.id} className="contents">{GROUPS[v.id] !== GROUPS[VIEWS[i - 1]?.id] && <h3 className="px-3 pt-3 pb-1 text-[11px] font-semibold text-ink first:pt-1">{GROUPS[v.id]}</h3>}<button type="button" aria-current={v.id === id ? "step" : undefined} onClick={() => setId(v.id)} className={cn("flex items-center gap-2 px-3 py-1.5 text-left text-[12px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent/40", v.id === id ? "bg-bg font-medium text-ink" : "text-ink-2 hover:bg-hover hover:text-ink")}><span className="num w-4 shrink-0 text-[11px] text-ink-3">{i + 1}</span>{v.title}</button></div>)}
      </nav>
      <div className="stack-stage relative min-w-0 flex-1 overflow-hidden @max-[820px]:flex-none @max-[820px]:overflow-visible">
        <div className="@container absolute inset-0 overflow-auto bg-shell @max-[820px]:static @max-[820px]:overflow-x-auto"><div className="flex items-center justify-between gap-3 border-b border-rule bg-bg px-3 py-2"><h2 className="min-w-0 truncate text-[13px] font-semibold text-ink" title={view.about}>{view.title}</h2><Downloads page={page} name={() => `${ctx.get("chip", "chip")}_${view.title}`} data={{ label: "All numbers of this page", sub: "JSON: chip file, workload, engine run", save: () => downloadText(`${ctx.get("chip", "chip")}_${view.id}.json`, JSON.stringify({ page: view.title, workload, chip_file: text, options: opts[id], run, page_data: fixed?.steps[id] }, null, 1), "application/json") }} /></div>
          {design && <p data-testid="about" className="border-b border-rule bg-bg px-3 py-1.5 text-[12px] leading-[1.45] text-ink-2">{design.about}</p>}
          {old && <p role="status" className="border-b border-rule bg-bg px-3 py-2 text-[12px] text-ink-2">{`Running ${workload.phase === "prefill" ? "prefill" : "this workload"}, ${waited} s. ${workload.phase === "prefill" ? "A prompt on a changed chip takes from half a minute on a fast laptop to several minutes on four cores. " : ""}The page shows the last run until then.`}</p>}
          <div ref={page} className={cn("transition-opacity", old && "opacity-45")}>{view.sheet(ctx, o, setO)}</div></div>
      </div>
      <aside className="flex w-[396px] shrink-0 flex-col overflow-y-auto border-l border-rule bg-bg @max-[1100px]:w-[300px] @max-[820px]:w-full @max-[820px]:overflow-visible @max-[820px]:border-t @max-[820px]:border-l-0">
        <Section title="This chip" right={<span aria-live="polite" className="text-[11px] text-ink-3">{busy ? (waited > 2 ? `Running, ${waited} s` : "Running…") : refused ? "" : "Up to date"}</span>}>
          {refused && (/fits in no\s+memory level|does not fit|each chip needs/.test(refused) ? <div className="mb-2 text-[12.5px] leading-[1.45] text-ink-2"><p>Does not fit in one chip's memory</p><details className="mt-1 text-[11.5px] text-ink-3"><summary className="cursor-pointer">The engine's message</summary>{refused}</details></div> : <p className="mb-2 text-[12px] leading-[1.45] text-danger">{refused}</p>)}
          {run && !(refused && run.request?.model !== workload.model) ? <div className={cn("grid grid-cols-3 gap-2 transition-opacity", (busy || refused) && "opacity-45")}>{([["Speed", run.summary.tokens_per_s, "tok/s", before?.summary.tokens_per_s, 0], ["Energy", run.summary.j_per_token * 1000, "mJ/tok", before ? before.summary.j_per_token * 1000 : null, 0], ["Power", run.summary.power_w, "W", before?.summary.power_w, 0]] as const).map(([k, v, u, b]) => <div key={k}><div className="text-[11px] text-ink-3">{k}</div><div className="num text-[16px] font-medium text-ink">{v >= 10 ? Math.round(v).toLocaleString() : v.toFixed(2)} <span className="text-[11px] font-normal text-ink-3">{u}</span></div><div className="num h-4 text-[11px] text-ink-3">{d(v, b)}</div></div>)}</div> : null}
          {!same && <div className="mt-2 flex items-start gap-3 border-t border-rule pt-2 text-[12px] leading-[1.45] text-ink-2"><p className="min-w-0 flex-1">{design && text !== design.spec ? "This page has a change that is not a setting of your design. The table above does not have it." : design ? "Percentages are against the design it is compared with." : edits.length ? `Changed: ${edits.map((a) => a.change.change).join("; ")}.` : "The chip file is edited."}{!design && before ? " The percentages compare it with the first chip." : ""}</p>{design ? text !== design.spec && <Button size="sm" onClick={() => write(design.spec)}>Back to your design</Button> : <Button size="sm" onClick={back}>Back to the first chip</Button>}</div>}
          {run?.warning && <p className="mt-2 text-[12px] leading-[1.45] text-warn">{run.warning}</p>}
        </Section>
        {WORTH[id] && <Section title="This part">
          <KV rows={[...(WORTH[id].part ? [[`Energy of a token, ${WORTH[id].part.toLowerCase().replace("hbm", "HBM").replace("sram", "SRAM")}`, shareOf(run, WORTH[id].part) ?? "waiting for the run"] as [string, string]] : [])]} />
          <p className={cn("text-[12px] leading-[1.45] text-ink-2", WORTH[id].part && "mt-1.5")}>{WORTH[id].checked}</p>
        </Section>}
        {NOTES[id] && <NoteBox n={NOTES[id]} ctx={ctx} o={o} active={applied.find((a) => a.id === id)?.change.change ?? (design && NOTES[id].sweeps.find((s) => s.edit && design.has(s.edit))?.change) ?? null} go={attempt} />}
        {facts?.warning && <p className="border-b border-rule px-4 py-3 text-[12.5px] leading-[1.45] text-warn">{facts.warning}</p>}
        {controls.length > 0 && <Section title="Parameters"><div className="flex flex-col gap-2.5">{controls.map((c) => <ControlRow key={c.label} c={c} />)}</div></Section>}
        {facts && <details className="border-b border-rule px-4 py-3"><summary className="cursor-pointer text-[12px] font-semibold text-ink">Numbers, equations and sources</summary><div className="mt-3"><FactsBox f={facts} /></div></details>}
        {!design && <section className="flex min-h-[260px] flex-1 flex-col px-4 py-3"><div className="mb-2 flex items-center gap-2"><h3 className="flex-1 text-[12px] font-semibold text-ink">Chip file</h3><Button size="sm" onClick={() => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "text/yaml" })); a.download = `${ctx.get("chip", "chip")}.yaml`; a.click(); }}>Download</Button></div>{bad && <p className="mb-2 text-[12px] text-danger">{bad}</p>}<textarea aria-label="Chip file" spellCheck={false} value={text} onChange={(e) => write(e.target.value)} className="min-h-[220px] flex-1 resize-none rounded-[5px] border border-rule bg-shell p-2.5 font-mono text-[11px] leading-5 whitespace-pre text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40" /></section>}
      </aside>
      </div>
    </div>
  );
}
