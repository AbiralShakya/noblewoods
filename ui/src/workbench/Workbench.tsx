import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, MenuSelect, UiDialog, cn } from "../components/ui/primitives";
import StackTab, { PAGES, type Design } from "../stack/StackTab";
import { shortHubId } from "../hub";
import { EXAMPLE, FIRST, goTo, redo, setThread, undo, useHash, useHeld, type Thread } from "../thread";
import { copyText, downloadText } from "../util";
import { baselineOf, chipFile, useAnswer, useKnobs, useModels, type Fix, type Knob, type Row } from "./data";
import { DesignPanel } from "./DesignPanel";
import { LevelsTable, Terms } from "./LevelsTable";
import { fromPaths, labelOf, putAll, sameValue, strangers, valueOf } from "./knobs";
import { focusOf, kindOfRow, takeRow } from "./focus";
import { workOf } from "./words";
import { Own } from "./Own";
import { lower } from "./format";
import { ThreadLine, formatName } from "./ThreadLine";

/** The page that explains a row, where the server names none. */
const PAGE: Array<[RegExp, string]> = [[/^circuit\.(mac|cell)/, "mac"], [/^circuit\.(bus|wire)/, "wire"], [/^circuit\.sram/, "cells"], [/^circuit/, "clock"], [/^(tile|array)/, "array"], [/^layer/, "model"], [/^chip\.mm2/, "die"], [/^chip/, "token"], [/^step/, "token"], [/^scale/, "parallel"]];
/** A kind of layer has a page of its own operations; the server names the page of the whole step for it. */
const pageOf = (r: Row) => (r.id.startsWith("layer.") ? "model" : r.page && PAGES.some((p) => p.id === r.page) ? r.page : PAGE.find(([is]) => is.test(r.id))?.[1] ?? "token");
const pageGroups = [...new Set(PAGES.map((p) => p.group))].map((label) => ({ label, options: PAGES.filter((p) => p.group === label).map((p) => ({ value: p.id, label: p.title })) }));

const SEEN = "vlsr.workbench.example";
const seenExample = () => { try { return localStorage.getItem(SEEN) !== null; } catch { return false; } }, sawExample = () => { try { localStorage.setItem(SEEN, "1"); } catch { /* shown again next time */ } };
/** The example is one only where the chip has it not already. */
const exampleOf = (t: Thread, all: Knob[]) => t.chip === FIRST.chip && all.some((k) => k.id in EXAMPLE);

/** The chip files of the design and of what it is compared with. */
function useFiles(state: string, wanted: boolean) {
  const [got, setGot] = useState<{ of: string; spec: string; base: string } | null>(null), [failed, setFailed] = useState<string | null>(null);
  useEffect(() => {
    if (!wanted) return; let on = true; setFailed(null); const t = JSON.parse(state);
    Promise.all([chipFile(t), chipFile(baselineOf(t))]).then(([spec, base]) => on && setGot({ of: state, spec, base }), (e: Error) => on && setFailed(e.message));
    return () => { on = false; };
  }, [state, wanted]);
  return { got, failed };
}

function Files({ open, close, knobs, can, chip, spec, failed, cli, name }: { open: boolean; close: () => void; knobs: Knob[]; can: string[]; chip: string; spec: string | null; failed: string | null; cli?: string; name: string }) {
  const [said, setSaid] = useState("");
  const copy = async (what: string, text: string) => setSaid((await copyText(text)) ? `${what} copied` : "Could not copy");
  return (
    <UiDialog open={open} onOpenChange={(v) => !v && close()} title="Files and your own" description="Bring a block or a model of your own; take the design away as a chip file and a command" width="w-[min(92vw,720px)]">
      <div className="flex max-h-[76vh] flex-col gap-3 overflow-y-auto text-[12px]">
        <Own knobs={knobs} can={can} chip={chip} done={close} />
        <h3 className="font-semibold text-ink">This design as files</h3>
        {cli && <div className="flex items-start gap-2"><code className="min-w-0 flex-1 overflow-x-auto rounded-[5px] bg-shell px-2 py-1.5 font-mono text-[11px] whitespace-pre-wrap text-ink">{cli}</code><Button size="sm" onClick={() => void copy("Command", cli)}>Copy command</Button></div>}
        {failed ? <p role="alert" className="text-danger">{failed}</p> : spec === null ? <p role="status" className="text-ink-3">Writing the chip file…</p> : <>
          <pre className="max-h-[30vh] min-h-[120px] shrink-0 overflow-auto rounded-[5px] border border-rule bg-shell p-2.5 font-mono text-[11px] leading-5 text-ink">{spec}</pre>
          <div className="flex items-center gap-2"><Button size="sm" onClick={() => downloadText(`${name}.yaml`, spec, "text/yaml")}>Download chip file</Button><Button size="sm" onClick={() => void copy("Chip file", spec)}>Copy chip file</Button><span aria-live="polite" className="text-ink-3">{said}</span></div></>}
      </div>
    </UiDialog>
  );
}

export default function Workbench({ dark }: { dark: boolean }) {
  const { thread: t, refused, depth, top, fresh, example } = useHeld(), models = useModels(), hash = useHash(), state = JSON.stringify(t);
  const shown = useAnswer(t), { answer, refusal, running, waited, old } = shown;
  const { knobs } = useKnobs(t.chip, t.model), all = useMemo(() => (knobs?.levels ?? []).flatMap((l) => l.knobs), [knobs]);
  const page = PAGES.find((p) => `#stack-${p.id}` === hash)?.id ?? null, [row, setRow] = useState<string | null>(null), [files, setFiles] = useState(false), [linked, setLinked] = useState("");
  useEffect(() => { const go = () => { const id = takeRow(); if (id) setRow(id); }; go(); window.addEventListener("vlsr-row", go); return () => window.removeEventListener("vlsr-row", go); }, []);
  const { got, failed } = useFiles(state, page !== null || files), detail = useRef<HTMLDivElement>(null);
  const uncompared = !!knobs && !knobs.can.includes("compare") && (t.compare !== null || t.base !== t.chip);
  // The first visit shows what the page does, on the chip and the model of the Overview. Never over something a person chose.
  useEffect(() => { if (fresh && !seenExample()) setThread({ set: EXAMPLE }, "example"); }, [fresh]);
  useEffect(() => { if (example) sawExample(); }, [example]);
  const unknown = knobs ? strangers(t, knobs) : [];
  const changes = [...Object.entries(t.set), ...Object.entries(t.format).map(([k, v]): [string, string] => [`format.${k}`, v!])].map(([id, v]) => { const k = all.find((x) => x.id === id); return k ? `${lower(k.name)} ${labelOf(k, k.value)} → ${labelOf(k, v)}` : `${id} ${v}`; });

  const chipName = knobs?.chips.find((c) => c.value === t.chip)?.label ?? t.chip, modelName = models.find((m) => m.value === t.model)?.label ?? shortHubId(t.model);
  // The row that was clicked; for an address alone, the row of that page that changed most.
  const about = page ? answer?.rows.filter((r) => pageOf(r) === page) ?? [] : [], moved = (r: Row) => Math.abs(Math.log(r.ratio || 1));
  const on = about.find((r) => r.id === row || r.name === row) ?? [...about].sort((a, b) => moved(b) - moved(a))[0] ?? null, from = on?.id ?? "";
  const known = useCallback((id: string) => all.find((k) => k.id === id), [all]);
  const design: Design | null = useMemo(() => got && page ? {
    page, about: `${chipName}${changes.length ? ` with ${changes.join("; ")}` : ", unchanged"}. ${workOf(t, modelName)}`, spec: got.spec, baseSpec: got.base,
    from, kind: kindOfRow(from), focus: (run) => focusOf(from, page, t.split, run),
    take: (edits) => {
      const to = fromPaths(edits);
      if (!to || !Object.keys(to).every(known)) return false;
      setThread((x) => putAll(x, Object.fromEntries(Object.entries(to).map(([id, v]) => [id, sameValue(v, known(id)!.value) ? null : v]))));
      return true;
    },
    has: (edits) => { const to = fromPaths(edits); return !!to && Object.entries(to).every(([id, v]) => { const k = known(id); return !!k && sameValue(valueOf(t, k), v); }) && Object.keys(to).some((id) => !sameValue(valueOf(t, known(id)!), known(id)!.value)); },
  } : null, [got, page, known, t, chipName, modelName, from]);

  /** A value that is the chip's own is no change. */
  const ownAsNone = (set: Fix["set"]): Fix["set"] => Object.fromEntries(Object.entries(set).map(([id, v]) => { const k = all.find((x) => x.id === id); return [id, k && sameValue(v, k.value) ? null : v]; }));

  /** A way out the server gave: settings, and fields of the design beside them. */
  const take = (f: Fix) => setThread((x) => { const { label: _, set, ...fields } = f; return { ...putAll(x, ownAsNone(set ?? {})), ...fields }; });

  const openRow = (r: Row) => { if (page && row === r.id) { setRow(null); goTo("#circuits"); return; } setRow(r.id); goTo(`#stack-${pageOf(r)}`); };
  useEffect(() => { if (page) detail.current?.scrollIntoView({ block: "start", behavior: "auto" }); }, [page, row]);
  // The pages read circuit tables and layouts, 20 s the first time. Once the numbers are in, the server reads them ahead of the first click.
  useEffect(() => { if (!running) void fetch("/api/stack").catch(() => undefined); }, [running]);
  useEffect(() => { if (!linked) return; const w = setTimeout(() => setLinked(""), 2000); return () => clearTimeout(w); }, [linked]);
  const phase = { decode: "decode", prefill: "prefill", forward: "train_fwd", backward: "train_bwd", training: "train_bwd" }[t.phase], workload = useMemo(() => ({ model: t.model, phase, batch: t.users, context: t.context }), [t.model, phase, t.users, t.context]);
  const status = refusal ? (running ? "Checking with the engine…" : answer ? "Not possible. The numbers below are of the last design that was" : "Not possible") : running ? (shown.earlier && !old ? `Run of ${shown.earlier}. Checking with the engine, ${waited} s` : shown.without ? `${shown.without}. Simulating, ${waited} s` : answer && !old ? `Estimate. Simulating, ${waited} s` : `Estimating, ${waited} s`) : "Simulated";

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <ThreadLine />
      <div className="@container flex min-h-0 min-w-0 flex-1">
        <div className="flex min-h-0 min-w-0 flex-1 @max-[760px]:flex-col @max-[760px]:overflow-y-auto">
          <DesignPanel t={t} answer={answer} refusal={refusal} old={old} />
          <div className="flex min-h-0 min-w-0 flex-1 flex-col">
            {/* What was changed, and why it cannot be, stay in sight while the table scrolls. */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-rule px-3 py-2">
              <h2 className="text-[13px] font-semibold text-ink"><span className="num mr-1.5 text-ink-3">2</span>See what it does at every level</h2>
              <span role="status" data-testid="status" data-running={running || undefined} className="text-[11.5px] text-ink-3">{status}</span>
              <span className="ml-auto flex items-center gap-1">
                <Button variant="ghost" size="sm" disabled={!depth} onClick={undo}>Undo</Button><Button variant="ghost" size="sm" disabled={depth >= top} onClick={redo}>Redo</Button>
                <Button variant="ghost" size="sm" onClick={() => void copyText(window.location.href).then((ok) => setLinked(ok ? "Link copied" : "Could not copy"))}>{linked || "Copy link"}</Button>
                <Button size="sm" onClick={() => setFiles(true)}>Files and your own</Button>
              </span>
              <p className="w-full text-[12px] leading-[1.45] text-ink-2">{changes.length ? <>{example ? <strong className="font-medium text-accent">Example change</strong> : "Changed"}{`: ${changes.join("; ")}.`}{example && <> <button type="button" className="text-accent hover:underline" onClick={() => setThread({ set: {} })}>Clear it</button></>}</> : <>Nothing is changed yet. Change a setting at the left{exampleOf(t, all) ? <>, or <button type="button" className="text-accent hover:underline" onClick={() => setThread({ set: EXAMPLE }, "example")}>see an example</button></> : null}.</>}</p>
            </div>
            {(refused.length > 0 || unknown.length > 0) && <div role="alert" className="flex items-start gap-3 border-b border-rule bg-warn-soft px-3 py-2 text-[12px] text-ink"><p className="min-w-0 flex-1">{refused.length ? `The link has ${refused.join(", ")}, which cannot be read. It is not in this design.` : `This chip has no setting called ${unknown.join(", ")}.`}</p>
              <Button size="sm" onClick={() => setThread((x) => ({ set: Object.fromEntries(Object.entries(x.set).filter(([id]) => !unknown.includes(id))) }))}>Remove {refused.length + unknown.length > 1 ? "them" : "it"}</Button></div>}
            {uncompared && <div role="alert" className="flex items-start gap-3 border-b border-rule bg-warn-soft px-3 py-2 text-[12px] text-ink"><p className="min-w-0 flex-1">The link names another design to compare with. This server compares with the chip unchanged.</p><Button size="sm" onClick={() => setThread((x) => ({ base: x.chip, compare: null }))}>Compare with the chip unchanged</Button></div>}
            {shown.large && !refusal && <div role="alert" data-testid="large" className="flex flex-wrap items-start gap-2 border-b border-rule bg-warn-soft px-3 py-2 text-[12px] text-ink"><p className="min-w-[240px] flex-1 leading-[1.45]">One chip cannot hold this. {shown.large.reason}. The rows of one chip are for a chip with memory enough: what a split over many chips starts from.</p>
              {(shown.large.fix ?? []).map((f: Fix) => <Button key={f.label} size="sm" onClick={() => take(f)}>{f.label}</Button>)}</div>}
            {refusal && <div role="alert" data-testid="refusal" className="flex flex-wrap items-start gap-2 border-b border-rule bg-danger-soft px-3 py-2 text-[12px] text-ink"><p className="min-w-[240px] flex-1 leading-[1.45]">{refusal.reason}</p>
              {(refusal.fix ?? []).map((f: Fix) => <Button key={f.label} size="sm" onClick={() => take(f)}>{f.label}</Button>)}{depth > 0 && <Button size="sm" onClick={undo}>Undo</Button>}</div>}
            <div className="flex min-h-0 flex-1 flex-col overflow-y-auto @max-[760px]:overflow-visible">
            {answer ? <LevelsTable onSplit={(split) => setThread({ split })} changed={[...Object.keys(t.set), ...Object.keys(t.format)]} answer={answer} estimate={shown.estimate} old={old || !!refusal} open={on?.id ?? null} onOpen={openRow} /> : !refusal && <p role="status" className="px-3 py-4 text-[12px] text-ink-3">Working out the estimate…</p>}
            <div ref={detail} className={cn("flex shrink-0 flex-col border-t border-rule-strong", page && "min-h-[620px]")}>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-2">
                <h2 className="text-[13px] font-semibold text-ink"><span className="num mr-1.5 text-ink-3">3</span>Open a level for the detail</h2>
                <MenuSelect ariaLabel="Page" className="w-[190px]" searchable value={page ?? ""} placeholder="Choose a page" onChange={(id) => { setRow(null); goTo(`#stack-${id}`); }} groups={pageGroups} />
                {page ? <Button variant="ghost" size="sm" onClick={() => { setRow(null); goTo("#circuits"); }}>Close</Button> : <span className="text-[12px] text-ink-3">Or click a row of the table</span>}
                {on && <Terms r={on} />}
                {page && (Object.keys(t.format).length > 0 || t.phase === "training") && <p className="w-full text-[12px] text-warn">{[Object.keys(t.format).length > 0 && `The pages price the chip's own INT8 weights, not ${formatName(t.format)}`, t.phase === "training" && "of a training step they show the backward pass"].filter(Boolean).join("; ")}. The table above has the whole.</p>}
              </div>
              {page && (failed ? <p role="alert" className="px-3 pb-3 text-[12px] text-danger">{failed}</p> : design ? <div className="flex h-[760px] min-h-0 border-t border-rule @max-[1130px]:h-auto"><StackTab workload={workload} dark={dark} design={design} /></div> : <p role="status" className="px-3 pb-3 text-[12px] text-ink-3">Writing the chip file…</p>)}
            </div>
            </div>
          </div>
        </div>
      </div>
      <Files open={files} close={() => setFiles(false)} knobs={all} can={knobs?.can ?? []} chip={t.chip} spec={got?.of === state ? got.spec : null} failed={failed} cli={answer?.cli} name={t.chip} />
    </div>
  );
}
