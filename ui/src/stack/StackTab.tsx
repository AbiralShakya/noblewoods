import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Document, parseDocument } from "yaml";
import { Button, MenuSelect, Segmented, cn } from "../components/ui/primitives";
import { useElementSize } from "../util";
import { Stage } from "./stage";
import type { Camera, Control, Ctx, Facts, Opt, PointResult, Scene, StackView } from "./types";
import { LESSONS, type Lesson, type Try } from "./lessons";

const VIEWS = Object.values(import.meta.glob<{ view: StackView }>("./views/*.ts", { eager: true })).map((m) => m.view).sort((a, b) => a.order - b.order);

type Info = { title: string; rows?: Array<[string, string]>; go?: string };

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

function ToolRow({ c }: { c: Control }) {
  if (c.type === "select") return <span className="flex items-center gap-2 text-[12px] text-ink-2">{c.label}<Segmented ariaLabel={c.label} value={String(c.value)} onChange={c.set} options={c.options.map(([value, label]) => ({ value: String(value), label }))} /></span>;
  if (c.type === "slider") return <label className="flex items-center gap-2 text-[12px] text-ink-2">{c.label}<input type="range" className="w-28 accent-accent" min={c.min} max={c.max} step={c.step} value={c.value} onChange={(e) => c.set(Number(e.target.value))} /></label>;
  return <ControlRow c={c} />;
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

/** The question a step answers, the idea in plain words, and things to try. */
function LessonBox({ l, ctx, active, go }: { l: Lesson; ctx: Ctx; active: string | null; go: (t: Try | null) => void }) {
  const token = l.token?.(ctx);
  return (
    <section className="border-b border-rule px-4 py-4">
      <h2 className="mb-2 text-[15px] leading-[1.35] font-semibold text-ink">{l.question}</h2>
      {l.idea.map((p) => <p key={p.slice(0, 24)} className="mb-2 text-[13px] leading-[1.5] text-ink-2">{p}</p>)}
      {token && <p className="mb-3 border-l-2 border-accent pl-2.5 text-[13px] leading-[1.45] font-medium text-ink">{token}</p>}
      <h3 className="mb-1 text-[12px] font-semibold text-ink">Try it</h3>
      <ul className="flex flex-col">{l.tries.map((t) => <li key={t.ask} className="border-t border-rule py-2 first:border-t-0"><div className="flex items-start gap-3"><span className="flex-1 text-[12.5px] leading-[1.4] text-ink">{t.ask}</span><Button size="sm" onClick={() => go(active === t.ask ? null : t)}>{active === t.ask ? "Put back" : "Show"}</Button></div>{active === t.ask && <p className="mt-1.5 text-[12.5px] leading-[1.45] text-ink-2">{t.see}</p>}</li>)}</ul>
    </section>
  );
}

const Section = ({ title, right, children }: { title: string; right?: React.ReactNode; children: React.ReactNode }) => <section className="border-b border-rule px-4 py-3"><div className="mb-2 flex items-center justify-between gap-2"><h3 className="text-[12px] font-semibold text-ink">{title}</h3>{right}</div>{children}</section>;

/** The corrections of docs/results/engine_fixes.md together ("everything on, skewed loader"): one slow corner for the whole die, SRAM on the array clock, a loader
 *  and a bus that fit, experts streamed and not held, HBM4 from Ramulator, glitches, and solved package wires. */
const CORRECTIONS: Array<[path: string, value: unknown]> = [["accuracy", { corner: "slow", sram_clock: "array", weight_load: "skewed", expert_weights: "streamed", array_drain: "by_format", array_glitches: "spice", hbm_controller_energy: "by_activation", bus_repeaters: "coupled", bus_cross_section: "m8_m10", package_wires: "solved" }], ["memory.hbm.timing", "ramulator"], ["compute.arrays.weight_load.rows_per_cycle", 8], ["compute.arrays.bus_bytes_per_cycle", 16384]];

/** The walk from a wire to a token. Every step reads one chip file and one engine run. */
export default function StackTab({ workload, dark }: { workload: Ctx["workload"]; dark: boolean }) {
  const [fixed, setFixed] = useState<{ spec: string; steps: Record<string, any> } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [bad, setBad] = useState<string | null>(null);
  const [id, setId] = useState(() => VIEWS.find((v) => `#stack-${v.id}` === location.hash)?.id ?? VIEWS[0].id);
  const [opts, setOpts] = useState<Record<string, Opt>>(() => Object.fromEntries(VIEWS.map((v) => [v.id, { ...v.options }])));
  const [run, setRun] = useState<PointResult | null>(null);
  const [before, setBefore] = useState<PointResult | null>(null);
  const [refused, setRefused] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState<Info | null>(null);
  const [nonce, setNonce] = useState(0);
  const [tried, setTried] = useState<{ id: string; ask: string; opts: Opt; text: string } | null>(null);
  const [, setNonceDraw] = useState(0);
  const box = useRef<HTMLDivElement>(null), stage = useRef<any>(null), scene = useRef<Scene | null>(null), plot = useRef<HTMLCanvasElement>(null), shown = useRef(""), viewer = useRef(Math.random().toString(36).slice(2));
  const doc = useRef<Document | null>(null);
  const [measured, stageSize] = useElementSize<HTMLDivElement>({ width: 900, height: 600 });
  const boxRef = useCallback((e: HTMLDivElement | null) => { (box as { current: HTMLDivElement | null }).current = e; measured(e); }, [measured]);
  const view = VIEWS.find((v) => v.id === id) ?? VIEWS[0];

  useEffect(() => { let on = true; fetch("/api/stack").then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status} ${r.statusText}`)))).then((d) => { if (on) { doc.current = parseDocument(d.spec); setText(d.spec); setFixed(d); } }, (e) => on && setFailed(e.message)); return () => { on = false; }; }, []);

  const write = useCallback((t: string) => {
    setText(t); const d = parseDocument(t);
    if (d.errors.length || typeof d.toJS() !== "object" || d.toJS() === null) { setBad((d.errors[0]?.message ?? "This is not a chip file").split("\n")[0]); return; }
    doc.current = d; setBad(null);
  }, []);
  const ctx: Ctx | null = useMemo(() => {
    if (!fixed || !doc.current) return null;
    const spec = (doc.current.toJS() ?? {}) as Record<string, unknown>;
    const get = <V,>(path: string, otherwise: V): V => { let x: any = spec; for (const k of path.split(".")) x = x?.[k]; return x === undefined || x === null || (typeof x === "object" && typeof otherwise !== "object") ? otherwise : (x as V); };
    return {
      spec, get, run, data: fixed.steps[id], all: fixed.steps, workload, dark, redraw: () => setNonce((n) => n + 1),
      edit: (changes) => { const d = parseDocument(doc.current!.toString()); for (const [p, v] of changes) { const k = p.split("."); if (v === undefined) d.deleteIn(k); else d.setIn(k, typeof v === "object" ? d.createNode(v, { flow: true }) : v); } write(d.toString({ lineWidth: 0 })); },
      rack: (q) => fetch("/api/stack/rack", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...workload, ...q, viewer: viewer.current }) }).then((r) => r.json()),
      price: (q) => fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...q, viewer: `${viewer.current}-ops` }) }).then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." })),
    };
  }, [fixed, text, bad, run, id, workload, dark, write]);

  // One run for the chip and workload on screen. A newer edit stops an older run on the server.
  useEffect(() => {
    if (!fixed || bad) return; let on = true; setBusy(true);
    const wait = setTimeout(() => {
      fetch("/api/stack/point", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: doc.current!.toString(), ...workload, viewer: viewer.current }) })
        .then(async (r) => (r.ok ? r.json() : { ok: false, reason: (await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}` }), () => ({ ok: false, reason: "The VLSR server can't be reached." }))
        .then((x: PointResult) => { if (!on || x.superseded) return; setBusy(false); if (x.ok) { setRefused(null); setRun((old) => { setBefore(old); return x; }); } else setRefused(x.reason ?? "The engine gave no reason."); });
    }, 600);
    return () => { on = false; clearTimeout(wait); };
  }, [fixed, text, bad, workload.model, workload.phase, workload.batch, workload.context]);

  useEffect(() => { if (box.current && !stage.current && fixed) { stage.current = new Stage(box.current); stage.current.onpick = (i: Info | null) => setInfo(i); (window as any).stack = { stage: stage.current, go: (to: string) => { if (VIEWS.some((v) => v.id === to)) setId(to); } }; } return () => undefined; }, [fixed]);
  useLayoutEffect(() => { stage.current?.size(); }, [stageSize.width, stageSize.height]);
  useEffect(() => () => { stage.current?.dispose?.(); stage.current = null; }, []);
  // The plot covers the lower right corner, so the drawing is centred in what is left.
  useEffect(() => { stage.current?.setInset?.(view.plot ? 0.1 : 0, view.plot ? 0.03 : 0); }, [id, fixed]);
  const o = opts[id];
  const setO = useCallback((patch: Opt) => setOpts((all) => ({ ...all, [id]: { ...all[id], ...patch } })), [id]);
  useEffect(() => { if (stage.current) stage.current.setTheme?.(dark); }, [dark, fixed]);
  useEffect(() => {
    if (!ctx || !stage.current) return; const keep = shown.current === id; if (!keep && tried && tried.id !== id) attempt(null); shown.current = id; let s: Scene;
    if (!view.build) { scene.current = null; setInfo(null); if (!keep) history.replaceState(null, "", `#stack-${id}`); return; }
    try { s = view.build(ctx, o); } catch (e) { console.error(e); return; }
    scene.current = s; stage.current.show(s.group, s.view, s.labels, s.tick, keep); setInfo(null); if (!keep) { history.replaceState(null, "", `#stack-${id}`); } setNonceDraw((n) => n + 1);
  }, [ctx, o, id, nonce]);
  useEffect(() => {
    const cv = plot.current; if (!cv || !view.plot || !ctx) return; const w = 416, h = view.plot.height, q = Math.min(2, devicePixelRatio); cv.width = w * q; cv.height = h * q; const c = cv.getContext("2d")!; c.scale(q, q); const st = getComputedStyle(cv); c.font = "11px Inter, sans-serif"; view.plot.draw(c, w, h, ctx, o, scene.current, (n) => st.getPropertyValue(n).trim());
  });

  // An experiment changes the drawing or the chip file, and "Put back" returns both to what they were.
  const attempt = (t: Try | null) => {
    const from = tried ?? { id, ask: "", opts: opts[id], text };
    if (tried && (!t || tried.id === id)) { setOpts((all) => ({ ...all, [tried.id]: tried.opts })); if (tried.text !== text) write(tried.text); }
    if (!t || !ctx) { setTried(null); return; }
    const kept = tried?.id === id ? from : { id, ask: "", opts: opts[id], text };
    setOpts((all) => ({ ...all, [id]: { ...kept.opts, ...t.set } }));
    if (t.edit) { const d = parseDocument(kept.text); for (const [p, v] of t.edit) { const k = p.split("."); d.setIn(k, typeof v === "object" ? d.createNode(v, { flow: true }) : v); } write(d.toString({ lineWidth: 0 })); }
    setTried({ ...kept, ask: t.ask });
  };

  const corrected = !!ctx && Object.keys(ctx.get<Record<string, unknown>>("accuracy", {})).length > 0, process45 = !!ctx && ctx.get<string | number>("process.node", "nangate45") === "nangate45", rows = useRef<unknown>(32);
  const correct = (on: boolean) => { if (!ctx) return; if (on) { rows.current = ctx.get("compute.arrays.weight_load.rows_per_cycle", 32); ctx.edit(CORRECTIONS); } else ctx.edit([["accuracy", undefined], ["memory.hbm.timing", undefined], ["compute.arrays.weight_load.rows_per_cycle", rows.current], ["compute.arrays.bus_bytes_per_cycle", undefined]]); };

  if (failed) return <div role="alert" className="grid flex-1 place-items-center text-[12px] text-ink-2">This view could not load: {failed}</div>;
  if (!ctx) return <div className="grid flex-1 place-items-center text-[12px] text-ink-3">Loading…</div>;
  const facts = view.facts?.(ctx, o, scene.current), controls = view.controls?.(ctx, o, setO) ?? [], tools = view.tools?.(ctx, o, setO, (v: Camera) => stage.current?.look(v), scene.current) ?? [];
  const d = (a: number, b?: number | null) => (b && Math.abs(a / b - 1) > 5e-4 ? `${a > b ? "+" : "−"}${Math.abs(100 * (a / b - 1)).toFixed(1)}%` : "");
  return (
    <div className="@container flex min-h-0 flex-1">
      <nav aria-label="Steps from circuit to token" className="flex w-40 shrink-0 flex-col overflow-y-auto border-r border-rule bg-shell py-2 @max-[900px]:w-32">
        {VIEWS.map((v, i) => <div key={v.id} className="contents">{LESSONS[v.id]?.group !== LESSONS[VIEWS[i - 1]?.id]?.group && <h3 className="px-3 pt-3 pb-1 text-[11px] font-semibold text-ink first:pt-1">{LESSONS[v.id]?.group}</h3>}<button type="button" aria-current={v.id === id ? "step" : undefined} onClick={() => setId(v.id)} className={cn("flex items-center gap-2 px-3 py-1.5 text-left text-[12px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent/40", v.id === id ? "bg-bg font-medium text-ink" : "text-ink-2 hover:bg-hover hover:text-ink")}><span className="num w-4 shrink-0 text-[11px] text-ink-3">{i + 1}</span>{v.title}</button></div>)}
      </nav>
      <div ref={boxRef} className="stack-stage relative min-w-0 flex-1 overflow-hidden">
        <canvas id="gl" className="absolute inset-0 h-full w-full touch-none" /><svg id="leads" className="pointer-events-none absolute inset-0 h-full w-full overflow-hidden" /><div id="labels" className="pointer-events-none absolute inset-0 overflow-hidden" />
        {view.sheet && <div className="@container absolute inset-0 z-10 overflow-auto bg-shell"><div className="border-b border-rule bg-bg px-3 py-2"><h2 className="text-[13px] font-semibold text-ink">{view.title}</h2><p className="text-[12px] text-ink-2">{view.about}</p></div>{view.sheet(ctx, o, setO)}</div>}
        <div className="absolute top-3 left-3 max-w-[min(380px,60%)] rounded-[6px] border border-rule bg-bg/95 px-3 py-2"><h2 className="text-[13px] font-semibold text-ink">{view.title}</h2><p className="text-[12px] text-ink-2">{view.about}</p></div>
        {info && <div className="absolute top-3 right-3 w-60 rounded-[6px] border border-rule bg-bg px-3 py-2"><h3 className="mb-1 text-[12px] font-semibold text-ink">{info.title}</h3><KV rows={info.rows ?? []} />{info.go && info.go !== id && VIEWS.some((v) => v.id === info.go) && <Button size="sm" className="mt-2" onClick={() => setId(info.go!)}>Open {VIEWS.find((v) => v.id === info.go)!.title.toLowerCase()}</Button>}</div>}
        {!view.sheet && tools.length > 0 && <div className="absolute bottom-3 left-3 flex flex-wrap items-center gap-x-4 gap-y-2 rounded-[6px] border border-rule bg-bg/95 px-3 py-2" style={{ maxWidth: view.plot ? "max(180px, calc(100% - 476px))" : "calc(100% - 24px)" }}>{tools.map((c) => <ToolRow key={c.label} c={c} />)}</div>}
        {!view.sheet && view.plot && <figure className="absolute right-3 bottom-3 w-[min(440px,calc(100%-24px))] rounded-[6px] border border-rule bg-bg p-3"><h3 className="mb-1 text-[12px] font-medium text-ink">{view.plot.title(ctx, o)}</h3><canvas ref={plot} className="block w-full" />{view.plot.note && <figcaption className="mt-1 text-[11px] text-ink-3">{view.plot.note(ctx, o)}</figcaption>}</figure>}
      </div>
      <aside className="flex w-[396px] shrink-0 flex-col overflow-y-auto border-l border-rule bg-bg @max-[1100px]:w-[300px]">
        <Section title="This chip" right={<span aria-live="polite" className="text-[11px] text-ink-3">{busy ? "Running…" : refused ? "" : "Up to date"}</span>}>
          {refused && (/fits in no\s+memory level|does not fit|each chip needs/.test(refused) ? <div className="mb-2 text-[12.5px] leading-[1.45] text-ink-2"><p>This model does not fit in the memory of one of these chips, so there is no speed for it here. Its structure is still shown.</p><details className="mt-1 text-[11.5px] text-ink-3"><summary className="cursor-pointer">The engine's message</summary>{refused}</details></div> : <p className="mb-2 text-[12px] leading-[1.45] text-danger">{refused}</p>)}
          {run && !(refused && run.request?.model !== workload.model) ? <div className={cn("grid grid-cols-3 gap-2 transition-opacity", (busy || refused) && "opacity-45")}>{([["Speed", run.summary.tokens_per_s, "tok/s", before?.summary.tokens_per_s, 0], ["Energy", run.summary.j_per_token * 1000, "mJ/tok", before ? before.summary.j_per_token * 1000 : null, 0], ["Power", run.summary.power_w, "W", before?.summary.power_w, 0]] as const).map(([k, v, u, b]) => <div key={k}><div className="text-[11px] text-ink-3">{k}</div><div className="num text-[16px] font-medium text-ink">{v >= 10 ? Math.round(v).toLocaleString() : v.toFixed(2)} <span className="text-[11px] font-normal text-ink-3">{u}</span></div><div className="num h-4 text-[11px] text-ink-3">{d(v, b)}</div></div>)}</div> : !refused && <p className="text-[12px] text-ink-3">The first run takes about 15 seconds.</p>}
          {process45 && <div className="mt-3 border-t border-rule pt-2.5"><label className="flex items-start gap-2 text-[12.5px] leading-[1.4] text-ink"><input type="checkbox" className="mt-0.5 accent-accent" checked={corrected} onChange={(e) => correct(e.target.checked)} />Use the corrected engine</label><p className="mt-1 pl-5 text-[12px] leading-[1.45] text-ink-3">{corrected ? "The whole chip runs at its slowest manufacturing corner, weights load at a rate that can be built, HBM4 follows Ramulator, and the bus fits the die." : "These speeds are too high, by two to three times. They assume typical transistors, and a weight loader and wires that do not fit. Turn this on for the better estimate."}</p></div>}
        </Section>
        {LESSONS[id] && <LessonBox l={LESSONS[id]} ctx={ctx} active={tried?.id === id ? tried.ask : null} go={attempt} />}
        {facts?.warning && <p className="border-b border-rule px-4 py-3 text-[12.5px] leading-[1.45] text-warn">{facts.warning}</p>}
        {controls.length > 0 && <Section title="Change it yourself"><div className="flex flex-col gap-2.5">{controls.map((c) => <ControlRow key={c.label} c={c} />)}</div></Section>}
        {facts && <details className="border-b border-rule px-4 py-3"><summary className="cursor-pointer text-[12px] font-semibold text-ink">Numbers, equations and sources</summary><div className="mt-3"><FactsBox f={facts} /></div></details>}
        <section className="flex min-h-[260px] flex-1 flex-col px-4 py-3"><div className="mb-2 flex items-center gap-2"><h3 className="flex-1 text-[12px] font-semibold text-ink">Chip file</h3><Button size="sm" onClick={() => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "text/yaml" })); a.download = `${ctx.get("chip", "chip")}.yaml`; a.click(); }}>Download</Button></div>{bad && <p className="mb-2 text-[12px] text-danger">{bad}</p>}<textarea aria-label="Chip file" spellCheck={false} value={text} onChange={(e) => write(e.target.value)} className="min-h-[220px] flex-1 resize-none rounded-[5px] border border-rule bg-shell p-2.5 font-mono text-[11px] leading-5 whitespace-pre text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40" /></section>
      </aside>
    </div>
  );
}
