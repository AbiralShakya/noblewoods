import { useEffect, useRef, useState } from "react";
import { Button, Input, MenuSelect } from "../components/ui/primitives";
import { setThread } from "../thread";
import { put } from "./knobs";

const CELLS = {
  "mac:int8": "y = c + a × w. a and w are signed 8 bits, c and y signed 32 bits, wrapping",
  "mac:bf16": "y = c + a × w, rounded once to nearest, ties to even. a and w are BF16, c and y FP32, as IEEE bits",
} as const;
type Cell = keyof typeof CELLS;
interface Job { ok: boolean; job?: string; done?: boolean; lines?: string[]; reason?: string; set?: Record<string, number>; measured?: Record<string, unknown> }
/** A layout outlives the dialog: closed and opened again, it is still there. */
let current: { job: string; cell: Cell; from: number } | null = null;

async function ask(url: string, body?: unknown): Promise<Job> {
  try {
    const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined), j = await r.json().catch(() => null);
    return r.ok && j ? j : { ok: false, done: true, reason: j?.detail ?? j?.error ?? j?.reason ?? `${r.status} ${r.statusText}` };
  } catch { return { ok: false, done: true, reason: "The VLSR server can't be reached." }; }
}
const WORDS: Array<[string, string]> = [["period", "shortest clock"], ["energy", "energy"], ["area", "area"], ["idle", "clock energy without work"], ["leakage", "leakage"]];
const against = (v: number) => (Math.abs(v - 1) < 5e-3 ? "as ours" : `${v < 1 ? "−" : "+"}${Math.abs(100 * (v - 1)).toFixed(v < 2 ? 1 : 0)}%`);

/** Somebody's own multiply-add cell: checked, laid out in 45 nm and measured as ours was, then put in as settings of the design. */
export function Verilog({ chip, own, done }: { chip: string; /** Without the values that are the chip's own. */ own: (set: Record<string, number>) => Record<string, number | null>; done: () => void }) {
  const [cell, setCell] = useState<Cell>(current?.cell ?? "mac:int8"), [files, setFiles] = useState<Record<string, string>>({}), [text, setText] = useState(""), [top, setTop] = useState(""), [ports, setPorts] = useState("");
  const [job, setJob] = useState<Job | null>(null), [busy, setBusy] = useState(false), [s, setS] = useState(0), alive = useRef(true), pick = useRef<HTMLInputElement>(null);
  const look = async () => {
    while (alive.current && current) {
      setS(Math.round((Date.now() - current.from) / 1000));
      const j = await ask(`/api/workbench/verilog?job=${encodeURIComponent(current.job)}`); if (!alive.current) return;
      setJob(j); if (j.done || !j.ok) { current = j.ok ? current : null; setBusy(false); return; }
      await new Promise((ok) => setTimeout(ok, 1000));
    }
  };
  useEffect(() => { alive.current = true; if (current) { setBusy(true); void look(); } return () => { alive.current = false; }; }, []);
  const start = async () => {
    const all = text.trim() ? { ...files, "pasted.v": text } : files; setBusy(true); setJob(null); setS(0);
    const j = await ask("/api/workbench/verilog", { block: cell, files: all, chip, ...(top.trim() ? { top: top.trim() } : {}), ...(ports.trim() ? { ports: ports.trim() } : {}) }); if (!alive.current) return;
    setJob(j); if (!j.ok || !j.job) { setBusy(false); return; }
    current = { job: j.job, cell, from: Date.now() }; void look();
  };
  const take = () => { setThread((t) => Object.entries(own(job!.set!)).reduce((x, [id, v]) => ({ ...x, ...put(x, id, v === null ? null : Number(v.toPrecision(5))) }), t)); done(); };
  const names = Object.keys(files), ready = names.length > 0 || text.trim() !== "";
  return (
    <section className="flex flex-col gap-2 border-b border-rule pb-3">
      <h3 className="text-[12px] font-semibold text-ink">Your own Verilog</h3>
      <div className="flex flex-wrap items-end gap-2 text-ink-2">
        <div className="flex flex-col gap-1"><span>Cell</span><MenuSelect ariaLabel="Cell" className="h-7 w-[180px]" value={cell} disabled={busy} onChange={(v) => setCell(v as Cell)} options={[{ value: "mac:int8", label: "INT8 multiply-add" }, { value: "mac:bf16", label: "BF16 multiply-add" }]} /></div>
        <input ref={pick} type="file" aria-label="Verilog files" multiple accept=".v,.sv,.vh,.svh" className="sr-only" tabIndex={-1} onChange={(e) => { const list = [...(e.target.files ?? [])]; void Promise.all(list.map(async (f) => [f.name.replace(/[^\w.-]/g, "_"), await f.text()] as const)).then((x) => setFiles(Object.fromEntries(x))); }} />
        <Button disabled={busy} onClick={() => pick.current?.click()}>{names.length ? names.join(", ") : "Choose files"}</Button>
        <label className="flex flex-col gap-1">Top module, if not the only one<Input className="num w-[170px]" disabled={busy} value={top} onChange={(e) => setTop(e.target.value)} /></label>
        <label className="flex flex-col gap-1">Port names, if others<Input className="num w-[180px]" disabled={busy} placeholder="a=op_a,y=result" value={ports} onChange={(e) => setPorts(e.target.value)} /></label>
      </div>
      <p className="text-ink-3">{CELLS[cell]}. Ports a, w, c, y, and clk if it has registers.</p>
      <textarea aria-label="Verilog text" rows={3} spellCheck={false} disabled={busy} placeholder="Or paste it here" value={text} onChange={(e) => setText(e.target.value)} className="num w-full resize-y rounded-[5px] border border-rule-strong bg-bg p-2 text-[11px] leading-5 text-ink outline-none focus:border-accent" />
      <div className="flex flex-wrap items-center gap-3">
        <Button disabled={busy || !ready} onClick={() => void start()}>{busy ? "Laying it out…" : "Lay it out and measure it"}</Button>
        {busy && <span role="status" className="text-ink-2">{s} s of about {cell === "mac:int8" ? "3" : "5"} minutes. {job?.lines?.[job.lines.length - 1] ?? "Starting"}</span>}
        {!busy && !job && <span className="text-ink-3">Synthesis, layout in 45 nm and simulation, as our own cell went through. Minutes, on this computer.</span>}
      </div>
      {job && !job.ok && <p role="alert" className="leading-[1.45] text-danger">{job.reason}</p>}
      {job?.ok && job.done && job.set && <div className="flex flex-wrap items-center gap-3 rounded-[5px] bg-shell px-2.5 py-2"><p data-testid="measured" className="min-w-[220px] flex-1 text-ink">Laid out. Against ours: {WORDS.flatMap(([k, w]) => { const v = Object.entries(job.set!).find(([id]) => id.endsWith(`.${k}`))?.[1]; return v == null ? [] : [`${w} ${against(v)}`]; }).join(", ")}.</p><Button variant="primary" onClick={take}>Put it in</Button></div>}
    </section>
  );
}
