import type { FrontierPoint, HardwarePreset, ModelEntry } from "./types";
import { fmtNum } from "./config";
import type { StageTab } from "./components/PrimaryStage";

export type MetricId = string;

export interface MetricDef {
  id: MetricId;
  label: string;
  shortLabel: string;
  unit: string;
  higherIsBetter: boolean;
  drillTab: StageTab;
  formula?: string;
  extract: (pt: FrontierPoint, phase: string) => number | null;
  format: (v: number) => string;
}

export const METRIC_CATALOG: MetricDef[] = [
  {
    id: "tok_s_per_w",
    label: "Efficiency (tok/s/W)",
    shortLabel: "tok/s/W",
    unit: "tok/s/W",
    higherIsBetter: true,
    drillTab: "energy",
    extract: (pt) => pt.tok_s_per_w ?? null,
    format: (v) => `${fmtNum(v, 2)} /W`,
  },
  {
    id: "throughput_tps",
    label: "Throughput (tok/s)",
    shortLabel: "tok/s",
    unit: "tok/s",
    higherIsBetter: true,
    drillTab: "sweep",
    extract: (pt) => pt.throughput_tps ?? null,
    format: (v) => `${fmtNum(v, v >= 100 ? 0 : 1)} t/s`,
  },
  {
    id: "tok_s_per_mm2",
    label: "Area Density (tok/s/mm²)",
    shortLabel: "tok/s/mm²",
    unit: "tok/s/mm²",
    higherIsBetter: true,
    drillTab: "floorplan",
    extract: (pt) => pt.tok_s_per_mm2 ?? null,
    format: (v) => (v > 0 && v < 0.001 ? "<0.001 /mm²" : `${fmtNum(v, 3)} /mm²`),
  },
  {
    id: "itl_ms",
    label: "Inter-Token Latency (ms/tok)",
    shortLabel: "ITL",
    unit: "ms/tok",
    higherIsBetter: false,
    drillTab: "bottleneck",
    extract: (pt) => (pt.interactivity_tps && pt.interactivity_tps > 0 ? 1000 / pt.interactivity_tps : null),
    format: (v) => `${fmtNum(v, v >= 100 ? 0 : 1)} ms`,
  },
  {
    id: "ttft_ms",
    label: "Time to First Token (ms)",
    shortLabel: "TTFT",
    unit: "ms",
    higherIsBetter: false,
    drillTab: "bottleneck",
    extract: (pt) => pt.step_time_ms ?? (pt.interactivity_tps && pt.interactivity_tps > 0 ? 1000 / pt.interactivity_tps : null),
    format: (v) => `${fmtNum(v, v >= 100 ? 0 : 1)} ms`,
  },
  {
    id: "ttft_per_j",
    label: "Step Time per Joule (ms/J)",
    shortLabel: "ms/J",
    unit: "ms/J",
    higherIsBetter: false,
    drillTab: "energy",
    extract: (pt) => {
      const ms = pt.step_time_ms;
      const pw = pt.power_w;
      if (ms == null || pw == null || pw <= 0 || ms <= 0) return null;
      const stepJ = pw * (ms / 1000);
      return stepJ > 0 ? ms / stepJ : null;
    },
    format: (v) => `${fmtNum(v, 1)} ms/J`,
  },
  {
    id: "energy_mem_pct",
    label: "Memory Share of Energy (%)",
    shortLabel: "Mem Energy",
    unit: "%",
    higherIsBetter: false,
    drillTab: "energy",
    extract: (pt) => pt.energy_mem_pct ?? null,
    format: (v) => `${fmtNum(v, 1)}%`,
  },
  {
    id: "energy_compute_pct",
    label: "Compute Share of Energy (%)",
    shortLabel: "Compute Energy",
    unit: "%",
    higherIsBetter: true,
    drillTab: "energy",
    extract: (pt) => pt.energy_compute_pct ?? null,
    format: (v) => `${fmtNum(v, 1)}%`,
  },
  {
    id: "energy_static_pct",
    label: "Clock & Static Energy (%)",
    shortLabel: "Clock/Static",
    unit: "%",
    higherIsBetter: false,
    drillTab: "energy",
    extract: (pt) => pt.energy_static_pct ?? null,
    format: (v) => `${fmtNum(v, 1)}%`,
  },
  {
    id: "energy_j_per_token",
    label: "Energy per Token (J/tok)",
    shortLabel: "J/tok",
    unit: "J/tok",
    higherIsBetter: false,
    drillTab: "energy",
    extract: (pt) => pt.energy_j_per_token ?? null,
    format: (v) => `${fmtNum(v, 2)} J`,
  },
  {
    id: "cost_per_m_tok",
    label: "Cost per 1M Tokens ($)",
    shortLabel: "$/1M tok",
    unit: "$/1M",
    higherIsBetter: false,
    drillTab: "sweep",
    extract: (pt) => pt.cost_per_m_tok ?? null,
    format: (v) => `$${fmtNum(v, 2)}`,
  },
  {
    id: "power_w",
    label: "Package Power (W)",
    shortLabel: "Power",
    unit: "W",
    higherIsBetter: false,
    drillTab: "thermal",
    extract: (pt) => pt.power_w ?? null,
    format: (v) => `${fmtNum(v, 1)} W`,
  },
  {
    id: "power_density_w_mm2",
    label: "Power Density (W/mm²)",
    shortLabel: "W/mm²",
    unit: "W/mm²",
    higherIsBetter: false,
    drillTab: "thermal",
    extract: (pt) => pt.power_density_w_mm2 ?? null,
    format: (v) => `${v.toFixed(3)} W/mm²`,
  },
  {
    id: "memory_bw_gb_s",
    label: "Memory Bandwidth (GB/s)",
    shortLabel: "Mem BW",
    unit: "GB/s",
    higherIsBetter: true,
    drillTab: "memory",
    extract: (pt) => pt.memory_bw_gb_s ?? null,
    format: (v) => `${fmtNum(v, 0)} GB/s`,
  },
  {
    id: "freq_mhz",
    label: "Clock Frequency (MHz)",
    shortLabel: "Clock",
    unit: "MHz",
    higherIsBetter: true,
    drillTab: "bottleneck",
    extract: (pt) => (pt.freq_ghz != null ? pt.freq_ghz * 1000 : null),
    format: (v) => (v >= 1000 ? `${(v / 1000).toFixed(2)} GHz` : `${Math.round(v)} MHz`),
  },
];

export const PRIMITIVE_VARS: Array<{ name: string; desc: string }> = [
  { name: "throughput", desc: "tok/s" },
  { name: "interactivity", desc: "tok/s/user" },
  { name: "power", desc: "W" },
  { name: "area", desc: "mm²" },
  { name: "energy", desc: "J/tok" },
  { name: "step_ms", desc: "ms" },
  { name: "itl", desc: "ms/tok" },
  { name: "mem_bw", desc: "GB/s" },
  { name: "mem_cap", desc: "GB" },
  { name: "clock", desc: "GHz" },
  { name: "cost", desc: "$/1M tok" },
  { name: "mem_energy_pct", desc: "%" },
  { name: "compute_energy_pct", desc: "%" },
  { name: "batch", desc: "seqs" },
];

function pointPrimitives(pt: FrontierPoint): Record<string, number | null> {
  const itl = pt.interactivity_tps && pt.interactivity_tps > 0 ? 1000 / pt.interactivity_tps : null;
  const stepMs = pt.step_time_ms ?? itl;
  const stepJ = pt.power_w != null && stepMs != null ? pt.power_w * (stepMs / 1000) : null;
  return {
    throughput: pt.throughput_tps ?? null,
    tps: pt.throughput_tps ?? null,
    interactivity: pt.interactivity_tps ?? null,
    tps_user: pt.interactivity_tps ?? null,
    power: pt.power_w ?? null,
    w: pt.power_w ?? null,
    on_die_power: pt.power_on_die_w ?? null,
    area: pt.die_area_mm2 ?? null,
    die_area: pt.die_area_mm2 ?? null,
    mm2: pt.die_area_mm2 ?? null,
    energy: pt.energy_j_per_token ?? null,
    j_tok: pt.energy_j_per_token ?? null,
    step_ms: stepMs,
    ttft: stepMs,
    step_j: stepJ,
    joules: stepJ,
    itl,
    mem_bw: pt.memory_bw_gb_s ?? null,
    bw: pt.memory_bw_gb_s ?? null,
    mem_cap: pt.memory_cap_gb ?? null,
    cap: pt.memory_cap_gb ?? null,
    clock: pt.freq_ghz ?? null,
    freq: pt.freq_ghz ?? null,
    ghz: pt.freq_ghz ?? null,
    mhz: pt.freq_ghz != null ? pt.freq_ghz * 1000 : null,
    cost: pt.cost_per_m_tok ?? null,
    mem_energy_pct: pt.energy_mem_pct ?? null,
    compute_energy_pct: pt.energy_compute_pct ?? null,
    static_energy_pct: pt.energy_static_pct ?? null,
    power_density: pt.power_density_w_mm2 ?? null,
    batch: pt.batch ?? null,
    chips: pt.chips ?? null,
    compute_mm2: pt.area_breakdown?.compute_mm2 ?? null,
    sram_mm2: pt.area_breakdown?.sram_mm2 ?? null,
  };
}

/** Safe recursive-descent arithmetic evaluator (no eval/Function). Supports +, -, *, /, ^, (), numbers, and primitives. */
export function evalFormula(expr: string, vars: Record<string, number | null>): number | null {
  const tokens = expr.match(/[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:e[+-]?\d+)?|[+\-*/^()]/gi);
  if (!tokens || tokens.length === 0) return null;
  // Ensure no unrecognized garbage tokens were skipped
  if (tokens.join("") !== expr.replace(/\s+/g, "")) return null;

  let pos = 0;
  const peek = () => tokens[pos];
  const consume = () => tokens[pos++];

  const parseExpr = (): number | null => {
    let left = parseTerm();
    if (left === null) return null;
    while (peek() === "+" || peek() === "-") {
      const op = consume();
      const right = parseTerm();
      if (right === null) return null;
      left = op === "+" ? left + right : left - right;
    }
    return left;
  };

  const parseTerm = (): number | null => {
    let left = parsePow();
    if (left === null) return null;
    while (peek() === "*" || peek() === "/") {
      const op = consume();
      const right = parsePow();
      if (right === null) return null;
      if (op === "/") {
        if (Math.abs(right) < 1e-12) return null;
        left = left / right;
      } else {
        left = left * right;
      }
    }
    return left;
  };

  const parsePow = (): number | null => {
    let base = parseUnary();
    if (base === null) return null;
    if (peek() === "^") {
      consume();
      const exp = parsePow();
      if (exp === null) return null;
      base = Math.pow(base, exp);
    }
    return base;
  };

  const parseUnary = (): number | null => {
    if (peek() === "-") {
      consume();
      const v = parseUnary();
      return v === null ? null : -v;
    }
    if (peek() === "+") {
      consume();
      return parseUnary();
    }
    if (peek() === "(") {
      consume();
      const v = parseExpr();
      if (peek() !== ")") return null;
      consume();
      return v;
    }
    const tok = consume();
    if (!tok) return null;
    if (/^\d/.test(tok)) {
      const n = Number(tok);
      return Number.isFinite(n) ? n : null;
    }
    const key = tok.toLowerCase();
    if (!(key in vars)) return null;
    return vars[key];
  };

  const res = parseExpr();
  if (pos !== tokens.length || res === null || !Number.isFinite(res)) return null;
  return res;
}

export function makeFormulaMetric(expr: string, label?: string): MetricDef | null {
  const clean = expr.trim();
  if (!clean) return null;
  // Dry-run syntax + identifier validation with dummy positive values
  const dummy: Record<string, number | null> = {};
  for (const k of Object.keys(pointPrimitives({ chip_id: "", chip_name: "", chip_short: "", batch: 1, feasible: true, config_yaml: "" }))) {
    dummy[k] = 2;
  }
  if (evalFormula(clean, dummy) === null) return null;
  const short = (label || clean).trim();
  return {
    id: `formula:${clean}`,
    label: short,
    shortLabel: short.length > 18 ? `${short.slice(0, 16)}…` : short,
    unit: short,
    higherIsBetter: true,
    drillTab: "bottleneck",
    formula: clean,
    extract: (pt) => evalFormula(clean, pointPrimitives(pt)),
    format: (v) => {
      if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
      if (Math.abs(v) >= 1000) return fmtNum(v, 0);
      if (Math.abs(v) >= 10) return fmtNum(v, 1);
      return fmtNum(v, 3);
    },
  };
}

export function metricById(id: MetricId, customMetrics: MetricDef[] = []): MetricDef {
  const found = METRIC_CATALOG.find((m) => m.id === id) ?? customMetrics.find((m) => m.id === id);
  if (found) return found;
  if (id.startsWith("formula:")) {
    const built = makeFormulaMetric(id.slice("formula:".length));
    if (built) return built;
  }
  return METRIC_CATALOG[0];
}

export interface CanvasIntent {
  handled: boolean;
  resetCanvas?: boolean;
  addChips?: string[];
  removeChips?: string[];
  onlyChips?: string[];
  setModel?: string;
  setPhase?: "decode" | "prefill";
  setContext?: number;
  pinMetrics?: MetricId[];
  customFormula?: MetricDef;
  setYAxis?: MetricId;
  setLens?: "performance" | "area" | "power_thermal" | "memory";
  summary?: string;
}

const CHIP_ALIASES: Array<[RegExp, string]> = [
  [/\bmi300x?\b|\bamd\b/i, "amd_mi300x"],
  [/\ba100\b/i, "nvidia_a100_sxm4_80gb"],
  [/\bb200\b|\bblackwell\b/i, "nvidia_b200"],
  [/\bcerebras\b|\bwse[- ]?3?\b/i, "cerebras_wse3"],
  [/\bgaudi[- ]?3?\b|\bintel\b/i, "intel_gaudi3"],
  [/\bblackhole\b/i, "tenstorrent_blackhole_p150"],
  [/\bwormhole\b/i, "tenstorrent_wormhole_n150"],
  [/\bgroq\b/i, "groq_tsp"],
  [/\bdirect[- ]?bonded\b|\bdirect[- ]?dram\b/i, "fabric_direct_dram"],
  [/\bhybrid[- ]?cache\b/i, "fabric_hbm_hybrid_cache"],
  [/\bin[- ]?package\b/i, "fabric_hbm_in_package"],
  [/\bwafer[- ]?(?:scale)?\b/i, "fabric_wafer_sram"],
  [/\bedge\b|\blpddr\b/i, "fabric_edge"],
  [/\bsram[- ]?mesh\b/i, "fabric_sram_mesh"],
  [/\bspeculative\b/i, "fabric_speculative"],
  [/\bhbm3?\b/i, "fabric_hbm"],
];

const METRIC_ALIASES: Array<[RegExp, MetricId]> = [
  [/\bttft\s*(?:per|\/)\s*(?:j|joule)\b|\bms\s*\/\s*j\b/i, "ttft_per_j"],
  [/\bttft\b|\btime\s+to\s+first\s+token\b/i, "ttft_ms"],
  [/\bitl\b|\binter[- ]?token\b|\blatency\b/i, "itl_ms"],
  [/\bmem(?:ory)?\b.*(?:%|\bpercent\b|\bshare\b).*\benergy\b|\benergy\b.*\bmem(?:ory)?\b.*(?:%|\bpercent\b|\bshare\b)/i, "energy_mem_pct"],
  [/\bcompute\b.*(?:%|\bpercent\b|\bshare\b).*\benergy\b/i, "energy_compute_pct"],
  [/\b(?:clock|static|leakage)\b.*(?:%|\bpercent\b|\bshare\b).*\benergy\b/i, "energy_static_pct"],
  [/\bcost\b|\b\$\s*\/\s*(?:1?m|million)\b|\bdollars?\b/i, "cost_per_m_tok"],
  [/\bpower\s+density\b|\bw\s*\/\s*mm2?\b/i, "power_density_w_mm2"],
  [/\b(?:j|joules?)\s*(?:per|\/)\s*tok/i, "energy_j_per_token"],
  [/\bmem(?:ory)?\s*(?:bw|bandwidth)\b/i, "memory_bw_gb_s"],
  [/\bclock\b|\bfreq(?:uency)?\b/i, "freq_mhz"],
  [/\btok\/s\/mm/i, "tok_s_per_mm2"],
  [/\btok\/s\/w\b|\befficiency\b/i, "tok_s_per_w"],
  [/\bthroughput\b|\btok\/s\b/i, "throughput_tps"],
];

/**
 * Interprets incremental, chain-of-thought engineering prompts against the live canvas:
 * adding/removing accelerators, switching workload parameters, or pinning/plotting derived metrics.
 */
export function parseCanvasIntent(
  prompt: string,
  presets: HardwarePreset[],
  models: ModelEntry[],
): CanvasIntent {
  const q = prompt.trim();
  if (!q) return { handled: false };

  const readySet = new Set(presets.filter((p) => p.llm_ready !== false).map((p) => p.id));
  const matchedChips: string[] = [];
  for (const [re, id] of CHIP_ALIASES) {
    if (re.test(q) && (readySet.size === 0 || readySet.has(id)) && !matchedChips.includes(id)) {
      matchedChips.push(id);
    }
  }

  const intent: CanvasIntent = { handled: false };
  const notes: string[] = [];

  if (/^(?:reset|clear|fresh|start over)(?:\s+(?:canvas|all|comparison|designs))?$/i.test(q)) {
    return { handled: true, resetCanvas: true, summary: "Reset canvas to default architectures" };
  }

  // Check for explicit formula expression (e.g. "plot throughput / (power * area)" or "metric: mem_bw / power" or bare "throughput / power")
  const formulaPrefix = q.match(/^(?:plot|metric|formula|show|add metric)\s*:?\s*(.+)$/i);
  const candidateExpr = (formulaPrefix ? formulaPrefix[1] : q).trim();
  if (/[+\-*/^]/.test(candidateExpr)) {
    const fm = makeFormulaMetric(candidateExpr);
    if (fm) {
      intent.customFormula = fm;
      intent.pinMetrics = [fm.id];
      intent.setYAxis = fm.id;
      intent.handled = true;
      notes.push(`Formula: ${fm.shortLabel}`);
      intent.summary = notes.join(" · ");
      return intent;
    }
  }

  const isRemove = /\b(remove|drop|hide|without|exclude)\b/i.test(q);
  const isOnly = /\b(only|just)\b/i.test(q) && matchedChips.length >= 1;
  const isAdd = /\b(add|throw in|include|also|compare|vs\.?|versus|against|plus|with)\b/i.test(q);

  if (matchedChips.length > 0) {
    if (isRemove) {
      intent.removeChips = matchedChips;
      intent.handled = true;
      notes.push(`Removed ${matchedChips.length} design${matchedChips.length > 1 ? "s" : ""}`);
    } else if (isOnly) {
      intent.onlyChips = matchedChips;
      intent.handled = true;
      notes.push(`Focused on ${matchedChips.length} design${matchedChips.length > 1 ? "s" : ""}`);
    } else if (isAdd) {
      intent.addChips = matchedChips;
      intent.handled = true;
      notes.push(`Added ${matchedChips.length} design${matchedChips.length > 1 ? "s" : ""}`);
    }
  }

  // Workload mutations
  if (/\bprefill\b|\bttft\b|\btime\s+to\s+first\s+token\b/i.test(q)) {
    intent.setPhase = "prefill";
    intent.handled = true;
    notes.push("Switched to prefill");
  } else if (/\bdecode\b/i.test(q)) {
    intent.setPhase = "decode";
    intent.handled = true;
    notes.push("Switched to decode");
  }

  const ctxMatch = q.match(/\b(2|4|8|16|32)\s*k\b|\b(2048|4096|8192|16384|32768)\b/i);
  if (ctxMatch) {
    const val = ctxMatch[1] ? Number(ctxMatch[1]) * 1024 : Number(ctxMatch[2]);
    if ([2048, 4096, 8192, 16384, 32768].includes(val)) {
      intent.setContext = val;
      intent.handled = true;
      notes.push(`Context ${val / 1024}k`);
    }
  }

  for (const m of models) {
    const mRe =
      m.id === "qwen4_35b_a3b" ? /\bqwen\s*4\b|\b35b\b|\bmoe\b/i :
      m.id === "llama3_2_1b" ? /\bllama\b|\b1b\b/i :
      m.id === "qwen3_8b" ? /\bqwen\s*3\b|\b8b\b/i : null;
    if (mRe && mRe.test(q)) {
      intent.setModel = m.id;
      intent.handled = true;
      notes.push(`Model ${m.name}`);
      break;
    }
  }

  // Metric focus / derived readouts
  const matchedMetrics: MetricId[] = [];
  for (const [re, mid] of METRIC_ALIASES) {
    if (re.test(q) && !matchedMetrics.includes(mid)) matchedMetrics.push(mid);
  }
  if (matchedMetrics.length > 0) {
    intent.pinMetrics = matchedMetrics;
    intent.setYAxis = matchedMetrics[0];
    intent.handled = true;
    notes.push(`Pinned ${matchedMetrics.map((id) => metricById(id).shortLabel).join(", ")}`);
  }

  // Lens hints
  if (/\bfloorplan\b|\bdie area\b|\bsilicon area\b/i.test(q)) {
    intent.setLens = "area";
    intent.handled = true;
  } else if (/\bthermal\b|\bcooling\b|\btemperature\b/i.test(q)) {
    intent.setLens = "power_thermal";
    intent.handled = true;
  } else if (/\bmemory hierarchy\b|\bmemory lens\b/i.test(q)) {
    intent.setLens = "memory";
    intent.handled = true;
  }

  // If the prompt specifies low-level fabric knobs or a sweep, let backend compiler handle it instead
  if (/\bsweep\b|\bpipelined\b|\bbroadcast\b|\bprefetch\b|\barray_count\b|\b\d+\s*arrays?\b/i.test(q)) {
    return { handled: false };
  }

  intent.summary = notes.join(" · ");
  return intent;
}
