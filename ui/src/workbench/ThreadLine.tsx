import { MenuSelect, type MenuOption } from "../components/ui/primitives";
import { PHASES, SPLITS, setThread, splitFor, useThread, type Formats, type Phase, type Split } from "../thread";
import { hubLookup, shortHubId } from "../hub";
import { bringModel, FIRST_CHIPS, useKnobs, useModels } from "./data";

const numbers = (all: number[], now: number, unit: (n: number) => string): MenuOption[] =>
  [...new Set([...all, now])].sort((a, b) => a - b).map((n) => ({ value: String(n), label: unit(n) }));
/** Weights, activations and products; keys and values stay BF16. No entry: the chip file's own. */
const FORMATS: Record<string, Formats> = {
  INT8: {}, BF16: { weights: "bf16", activations: "bf16", products: "bf16" }, "INT4 weights": { weights: "int4" },
  MXFP8: { weights: "mxfp8", activations: "mxfp8", products: "mxfp8" }, NVFP4: { weights: "nvfp4", activations: "nvfp4", products: "nvfp4" },
};
export const formatName = (f: Formats) => {
  const said = JSON.stringify(Object.entries(f).sort());
  return Object.entries(FORMATS).find(([, g]) => JSON.stringify(Object.entries(g).sort()) === said)?.[0] ?? Object.entries(f).map(([k, v]) => `${v} ${k}`).join(", ");
};
const n0 = (n: number) => n.toLocaleString("en-US");

/** The design and its workload in words, each a menu. */
export function ThreadLine() {
  const [t] = useThread(), { knobs } = useKnobs(t.chip, t.model);
  const chips = knobs?.chips ?? FIRST_CHIPS, models = useModels();
  const list = (all: MenuOption[], now: string) => (all.some((o) => o.value === now) ? all : [...all, { value: now, label: shortHubId(now) }]);
  const changed = Object.keys(t.set).length + Object.keys(t.format).length;
  const pick = "border-transparent bg-transparent font-medium hover:bg-hover";
  return (
    <div role="group" aria-label="Design and workload" className="flex min-h-9 flex-wrap items-center gap-x-1 gap-y-1 border-b border-rule bg-bg px-3 py-1 text-[12px] text-ink-2">
      <MenuSelect ariaLabel="Chip" className={pick} value={t.chip} onChange={(chip) => setThread((x) => ({ chip, set: {}, base: knobs?.can.includes("compare") ? x.base : chip }))} options={list(chips, t.chip)} />
      <span>{changed ? `with ${changed} ${changed === 1 ? "change" : "changes"}, runs` : "runs"}</span>
      <MenuSelect ariaLabel="Model" className={pick} value={t.model} onChange={(model) => setThread((x) => ({ model, split: splitFor(models.find((m) => m.value === model)?.label ?? "", x.split) }))} options={list(models, t.model)} lookup={hubLookup(bringModel)} />
      <span>for</span>
      <MenuSelect ariaLabel="Users" className={pick} value={String(t.users)} onChange={(v) => setThread({ users: Number(v) })} options={numbers([1, 2, 4, 8, 16, 32, 64, 128], t.users, (n) => `${n} ${t.phase === "decode" ? "user" : "sequence"}${n === 1 ? "" : "s"}`)} />
      <span>at</span>
      <MenuSelect ariaLabel="Context" className={pick} value={String(t.context)} onChange={(v) => setThread({ context: Number(v) })} options={numbers([1024, 2048, 4096, 8192, 16384, 32768], t.context, (n) => `${n0(n)} tokens`)} />
      <MenuSelect ariaLabel="Step" className={pick} value={t.phase} onChange={(v) => setThread({ phase: v as Phase })} options={Object.entries(PHASES).map(([value, label]) => ({ value, label }))} />
      <span>in</span>
      <MenuSelect ariaLabel="Number format" className={pick} value={formatName(t.format)} onChange={(v) => setThread({ format: FORMATS[v] ?? {} })} options={[...new Set([...Object.keys(FORMATS), formatName(t.format)])].map((v) => ({ value: v, label: v }))} />
      <span>up to</span>
      <MenuSelect ariaLabel="Chips" className={pick} value={String(t.chips)} onChange={(v) => setThread({ chips: Number(v) })} options={numbers([8, 16, 32, 64], t.chips, (n) => `${n} chips`)} />
      <MenuSelect ariaLabel="Split" className={pick} value={t.split} onChange={(v) => setThread({ split: v as Split })} options={Object.entries(SPLITS).map(([value, label]) => ({ value, label }))} />
    </div>
  );
}
