import { useId, useMemo, useState, type ReactNode } from "react";
import { Verilog } from "./Verilog";
import { Button, Input, MenuSelect } from "../components/ui/primitives";
import { setThread, splitFor } from "../thread";
import { bringModel, type Knob } from "./data";
import { put, sameValue } from "./knobs";

const GAINS = [["period", "Faster by", (p: number) => 1 / (1 + p / 100)], ["energy", "Less energy by", (p: number) => 1 - p / 100], ["area", "Smaller by", (p: number) => 1 - p / 100]] as const;

/** The blocks a circuit can be given for, with the settings each has: "mac_bf16.period" is the clock of block "mac_bf16". */
export function blocksOf(knobs: Knob[]): Array<{ id: string; name: string; has: string[] }> {
  const out = new Map<string, { id: string; name: string; has: string[] }>();
  for (const k of knobs.filter((x) => x.kind === "factor" && !x.assumed)) {
    const [id, what] = k.id.split("."), row = out.get(id) ?? { id, name: k.name.split(",")[0], has: [] };
    row.has.push(what); out.set(id, row);
  }
  return [...out.values()];
}
/** Percentages in the words of somebody with a better circuit, as the factors the settings take. What is wrong is said by name. */
export function factorsOf(block: string, given: Record<string, string>): { set: Record<string, number> } | { wrong: string } {
  const set: Record<string, number> = {};
  for (const [what, said, to] of GAINS) {
    const text = (given[what] ?? "").replace("%", "").trim(); if (!text) continue;
    const p = Number(text), v = to(p);
    if (!Number.isFinite(p)) return { wrong: `${said}: give a percentage, such as 20` };
    if (!(v >= 0.1 && v <= 3)) return { wrong: what === "period" ? `${said} ${p}%: from -66 to 900` : `${said} ${p}%: from -200 to 90` };
    set[`${block}.${what}`] = Number(v.toPrecision(5));
  }
  return Object.keys(set).length ? { set } : { wrong: "Give at least one percentage" };
}

/** Parts of the model and the network, for which only a gain in speed can be assumed: "faster.attention". */
export const partsOf = (knobs: Knob[]) => knobs.filter((k) => k.assumed && k.id.startsWith("faster.")).map((k) => ({ id: k.id, name: k.id.slice(7).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()) }));

const Part = ({ title, children }: { title: string; children: ReactNode }) => <section className="flex flex-col gap-2 border-b border-rule pb-3"><h3 className="text-[12px] font-semibold text-ink">{title}</h3>{children}</section>;

export function Own({ knobs, can, chip, done }: { knobs: Knob[]; can: string[]; chip: string; done: () => void }) {
  const blocks = useMemo(() => blocksOf(knobs), [knobs]), [block, setBlock] = useState("mac_bf16"), [given, setGiven] = useState<Record<string, string>>({}), [wrong, setWrong] = useState<string | null>(null);
  const [source, setSource] = useState(""), [busy, setBusy] = useState(false), [no, setNo] = useState<string | null>(null), id = useId();
  const parts = useMemo(() => partsOf(knobs), [knobs]), part = parts.find((p) => p.id === block), now = part ? { ...part, has: ["period"] } : blocks.find((b) => b.id === block) ?? blocks[0];
  const apply = () => {
    if (part) {
      const p = Number((given.period ?? "").replace("%", "")); if (!(p > 0 && p <= 99900)) { setWrong("Faster by: give a percentage above 0, such as 20"); return; }
      setThread((t) => put(t, part.id, Number((1 + p / 100).toPrecision(6)))); done(); return;
    }
    const f = factorsOf(now.id, Object.fromEntries(Object.entries(given).filter(([k]) => now.has.includes(k))));
    if ("wrong" in f) { setWrong(f.wrong); return; }
    setThread((t) => Object.entries(f.set).reduce((x, [k, v]) => ({ ...x, ...put(x, k, v) }), t)); done();
  };
  const bring = async () => {
    setBusy(true); setNo(null);
    try { const model = await bringModel(source.trim()); setThread((t) => ({ model, split: splitFor("", t.split) })); done(); } catch (e) { setNo((e as Error).message); } finally { setBusy(false); }
  };
  return <>
    {now && <Part title="A gain you state">
      <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); apply(); }}>
        <div className="flex flex-col gap-1 text-ink-2"><span>Block</span><MenuSelect ariaLabel="Block" className="h-7 w-[180px]" value={now.id} onChange={(v) => { setBlock(v); setWrong(null); }} groups={[{ label: "Circuits", options: blocks.map((b) => ({ value: b.id, label: b.name })) }, { label: "A part of the step, assumed faster", options: parts.map((b) => ({ value: b.id, label: b.name })) }]} /></div>
        {GAINS.filter(([what]) => now.has.includes(what)).map(([what, said]) => <label key={what} className="flex flex-col gap-1 text-ink-2">{said}<span className="flex items-center gap-1"><Input inputMode="decimal" aria-label={`${said}, percent`} className="num w-[72px] text-right" value={given[what] ?? ""} onChange={(e) => { setGiven({ ...given, [what]: e.target.value }); setWrong(null); }} />%</span></label>)}
        <Button type="submit" variant="primary">Put it in</Button>
      </form>
      {wrong ? <p role="alert" className="text-danger">{wrong}</p> : <p className="text-ink-3">{part ? "Assumed: what such a gain would be worth, not how to get it." : <>Against ours, from a measurement or a layout of yours. An empty field stays ours. A slower or larger block is a negative percentage.</>}</p>}
    </Part>}
    {can.includes("verilog") && <Verilog chip={chip} own={(set) => Object.fromEntries(Object.entries(set).map(([id, v]) => [id, sameValue(v, knobs.find((k) => k.id === id)?.value ?? null) ? null : v]))} done={done} />}
    <Part title="Your own model">
      <form className="flex items-end gap-2" onSubmit={(e) => { e.preventDefault(); if (source.trim()) void bring(); }}>
        <label htmlFor={id} className="flex min-w-0 flex-1 flex-col gap-1 text-ink-2">Hugging Face name or link, or the path of a config.json on this computer<Input id={id} className="num" placeholder="org/model" value={source} onChange={(e) => setSource(e.target.value)} /></label>
        <Button type="submit" disabled={busy || !source.trim()}>{busy ? "Reading…" : "Use this model"}</Button>
      </form>
      {no && <p role="alert" className="text-danger">{no}</p>}
    </Part>
  </>;
}
