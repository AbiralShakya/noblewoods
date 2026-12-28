import type { Opt, PointResult } from "../stack/types";
import type { Split } from "../thread";

/** Which operations a row of the table counts: the same patterns, in the same order, as KINDS in vlsr/workbench.py. */
const KINDS: Array<[string, RegExp]> = [
  ["experts", /^experts\.(gate_up|down)/], ["attention", /^attention|indexer_scores|^(qk|pv)$|^attn_softmax|^softmax/], ["recurrent", /^state_fused|conv|^ssm|mamba|kv_mem/],
  ["streams", /_hc\.(mix_down|mix_up|inject_w)/], ["dense", /proj|lm_head|mlp\.|router|shared|down|gate_up/], ["rest", /./],
];
export const kindOf = (name: string) => KINDS.find(([, is]) => is.test(name))![0];
/** Names as the array page and the model page have them: the parts of one product are one there. */
const own = (name: string) => name.replace(/\.gemm_epilogue$/, "").replace(/\.rest$/, ""), part = (name: string) => name.replace(/\.rest$/, "");

export const kindOfRow = (row: string) => row === "tile.dense" ? "dense" : row === "tile.expert" ? "experts" : row.startsWith("layer.") ? row.slice(6) : null;

/** What a page shows first when it was opened from a row: the row's own operation, layer, chips and split. Null while the run it needs is not there. */
export function focusOf(row: string, page: string, split: Split, run: PointResult | null): Opt | null {
  if (page === "parallel") { const n = Number(row.split(".")[1]); return Number.isFinite(n) ? { n, mode: split } : {}; }
  const kind = kindOfRow(row);
  if (!kind || !["array", "model"].includes(page)) return {};
  if (!run) return null;
  if (page === "array") { const most = run.operations.by_name.filter((r) => kindOf(r.name) === kind).sort((a, b) => b.time_s - a.time_s)[0]; return most ? { op: own(most.name) } : {}; }
  let best: { layer: number; op: string; us: number } | null = null, whole = 0;
  for (const l of run.operations.layers) {
    if (l.layer < 0 || l.layer >= 10_000) continue;
    const mine = l.ops.filter(([name]) => kindOf(name) === kind), sum = mine.reduce((a, [, us]) => a + us, 0);
    if (sum > whole * 1.001) { const long = [...mine].sort((a, b) => b[1] - a[1])[0]; whole = sum; best = { layer: l.layer, op: long[0], us: long[1] }; }
  }
  return best ? { show: "layers", layer: best.layer, op: part(best.op) } : {};
}

/** The name of the Overview's row a page was opened from; both tables call it the same. Circuits may not be there yet, so it is kept until it is taken. */
let asked: string | null = null;
export const askRow = (id: string) => { asked = id; if (typeof window !== "undefined") window.dispatchEvent(new Event("vlsr-row")); };
export const takeRow = () => { const id = asked; asked = null; return id; };
