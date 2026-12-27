import type { FrontierPoint, HardwarePreset, ModelEntry } from "./types";
import { fmtNum } from "./config";
import { findHubRef } from "./hub";
import { describeSettings, modelLabel, namedModels, parseWorkload, resolveModel, unknownModelMessage } from "./ask";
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
  /** The only phase this metric exists in. */
  phase?: "prefill" | "decode";
  format: (v: number) => string;
}

const itlMs = (pt: FrontierPoint) => (pt.interactivity_tps && pt.interactivity_tps > 0 ? 1000 / pt.interactivity_tps : null);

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
    label: "Area Density (tok/s per mm²)",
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
    phase: "decode",
    extract: (pt, phase) => (phase === "prefill" ? null : itlMs(pt)),
    format: (v) => `${fmtNum(v, v >= 100 ? 0 : 1)} ms`,
  },
  {
    id: "ttft_ms",
    label: "Time to First Token (ms)",
    shortLabel: "TTFT",
    unit: "ms",
    higherIsBetter: false,
    drillTab: "bottleneck",
    phase: "prefill",
    // The prompt pass is what produces the first token; a decode step is not it.
    extract: (pt, phase) => (phase === "prefill" ? pt.step_time_ms ?? null : null),
    format: (v) => `${fmtNum(v, v >= 100 ? 0 : 1)} ms`,
  },
  {
    id: "energy_delay",
    label: "Energy–Delay Product (J/tok × step ms)",
    shortLabel: "Energy × delay",
    unit: "J·ms/tok",
    higherIsBetter: false,
    drillTab: "energy",
    extract: (pt) => (pt.energy_j_per_token != null && pt.step_time_ms != null ? pt.energy_j_per_token * pt.step_time_ms : null),
    format: (v) => `${fmtNum(v, 2)} J·ms`,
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
    label: "Power (W)",
    shortLabel: "Power",
    unit: "W",
    higherIsBetter: false,
    drillTab: "thermal",
    extract: (pt) => pt.system_power_w ?? null,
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
  { name: "power", desc: "W, installed system" },
  { name: "area", desc: "mm² of silicon of the chips that run the model" },
  { name: "die_area", desc: "mm², one chip" },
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

function pointPrimitives(pt: FrontierPoint, phase = "decode"): Record<string, number | null> {
  const itl = phase === "prefill" ? null : itlMs(pt);
  const stepMs = pt.step_time_ms ?? itl;
  // Same scope as power and energy, so throughput / (power * area) describes one system.
  const area = pt.system_area_mm2 ?? null;
  const stepJ = pt.system_power_w != null && stepMs != null ? pt.system_power_w * (stepMs / 1000) : null;
  return {
    throughput: pt.throughput_tps ?? null,
    tps: pt.throughput_tps ?? null,
    interactivity: pt.interactivity_tps ?? null,
    tps_user: pt.interactivity_tps ?? null,
    power: pt.system_power_w ?? null,
    w: pt.system_power_w ?? null,
    on_die_power: pt.power_on_die_w ?? null,
    area,
    die_area: pt.die_area_mm2 ?? null,
    mm2: area,
    energy: pt.energy_j_per_token ?? null,
    j_tok: pt.energy_j_per_token ?? null,
    step_ms: stepMs,
    ttft: phase === "prefill" ? pt.step_time_ms ?? null : null,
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

/** The names a formula uses that no metric has. Empty for text that is not a formula over at least one metric. */
function unknownVariables(expr: string): string[] {
  const known = pointPrimitives({ chip_id: "", chip_name: "", chip_short: "", batch: 1, feasible: true, config_yaml: "" });
  const names = [...new Set((expr.match(/[A-Za-z_]\w*/g) ?? []).map((n) => n.toLowerCase()))];
  const missing = names.filter((n) => !(n in known));
  if (missing.length === names.length || evalFormula(expr, Object.fromEntries(names.map((n) => [n, 2]))) === null) return [];
  return missing;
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
    extract: (pt, phase) => evalFormula(clean, pointPrimitives(pt, phase)),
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
  setBatch?: number;
  /** Rank counts exist only on a design, never on the comparison. */
  setTp?: number;
  setPp?: number;
  /** The prompt cannot be carried out as written. Nothing else is set. */
  error?: string;
  /** Only workload settings, so it can apply to one design. */
  workloadOnly?: boolean;
  /** Designs the prompt runs on ("llama 70b on b200") without asking to compare, add, keep or remove them. */
  runsOn?: string[];
  pinMetrics?: MetricId[];
  customFormula?: MetricDef;
  setYAxis?: MetricId;
  setLens?: "performance" | "area" | "power_thermal" | "memory";
  summary?: string;
  /** Chips the prompt asked to add that are not on the canvas yet (only set when the current canvas is known). */
  netAddChips?: string[];
  /** Chips the prompt referenced that are already on the canvas. */
  alreadyOnCanvas?: string[];
  /** Architecture concepts mentioned in the prompt that no known design matched. */
  unmatched?: string[];
  /** True when the current canvas is known and applying this intent would change nothing. */
  noop?: boolean;
}

/** Current canvas state, used to describe what a prompt actually changes. */
export interface CanvasState {
  chips: string[];
  /** The design on screen, when the prompt is read for one design: naming it says nothing new. */
  design?: string;
  model?: string;
  phase?: string;
  context?: number;
  batch?: number | null;
  lens?: string;
  yMetric?: MetricId;
  pinnedMetrics?: MetricId[];
}

const SRAM_CHIPS = ["fabric_sram_mesh", "fabric_wafer_sram", "groq_tsp", "cerebras_wse3"];

const CHIP_ALIASES: Array<[RegExp, string]> = [
  [/\bmi300x?\b/i, "amd_mi300x"],
  [/\ba100\b/i, "nvidia_a100_sxm4_80gb"],
  [/\bh100\b|\bhopper\b/i, "nvidia_h100_sxm"],
  [/\b(?:tpu[- ]?)?v6e?\b|\btrillium\b/i, "google_tpu_v6e"],
  [/\b(?:tpu[- ]?)?v5p\b/i, "google_tpu_v5p"],
  [/\btpu[- ]?v?4\b/i, "google_tpu_v4"],
  [/\btpu(?:[- ]?v?5e?)?\b(?![- ]?v?\d)|\bv5e\b/i, "google_tpu_v5e"],
  [/\btrainium[- ]?2?\b/i, "aws_trainium2"],
  [/\b(?:our|vlsr'?s?|your)\s+(?:own\s+)?(?:45\s*nm\s+)?chip\b|\b45\s*nm\b/i, "chip:nw45_vlsr_realistic"],
  [/\b7\s*nm\b|\basap[- ]?7\b/i, "chip:nw7_vlsr_realistic"],
  [/\b5\s*nm\b|\basap[- ]?5\b/i, "chip:nw5_vlsr_realistic"],
  [/\bb200\b|\bblackwell\b/i, "nvidia_b200"],
  [/\bcerebras\b|\bwse[- ]?3?\b/i, "cerebras_wse3"],
  [/\bgaudi[- ]?3?\b/i, "intel_gaudi3"],
  [/\bblackhole\b/i, "tenstorrent_blackhole_p150"],
  [/\bwormhole\b/i, "tenstorrent_wormhole_n150"],
  [/\bgroq\b/i, "groq_tsp"],
  [/\bdirect[- ]?bonded\b|\bdirect[- ]?dram\b/i, "fabric_direct_dram"],
  [/\bhybrid[- ]?cache\b/i, "fabric_hbm_hybrid_cache"],
  [/\bin[- ]?package\b/i, "fabric_hbm_in_package"],
  [/\bwafer[- ]?(?:scale)?\b/i, "fabric_wafer_sram"],
  [/\bedge (?:fabric|chip|design|lpddr)\b|\bfabric_edge\b|\blpddr\b/i, "fabric_edge"],
  [
    /\bsram[- ]?(?:mesh|rich|heavy|only|centric|based|first|resident)\b|\ball[- ]?sram\b|\bon[- ]?(?:chip|die)[- ]?sram\b|\bmulti[- ]?chip[- ]?sram\b/i,
    "fabric_sram_mesh",
  ],
  [/\bspeculative\b/i, "fabric_speculative"],
  [/\bhbm(?:2e?|3e?)?\b/i, "fabric_hbm"],
];

/**
 * Architecture concepts a user may name in a prompt, with the designs that cover them.
 * Used to report concepts that no design on offer matched, instead of silently dropping them.
 */
const CONCEPT_TERMS: Array<{ re: RegExp; label: string; covers: string[] }> = [
  { re: /\bsram\b/i, label: "SRAM", covers: SRAM_CHIPS },
  {
    re: /\bhbm\w*\b/i,
    label: "HBM",
    covers: ["fabric_hbm", "fabric_hbm_hybrid_cache", "fabric_hbm_in_package", "amd_mi300x", "nvidia_a100_sxm4_80gb", "nvidia_h100_sxm", "nvidia_b200", "intel_gaudi3", "google_tpu_v5e"],
  },
  { re: /\bgddr\d*\b/i, label: "GDDR", covers: ["tenstorrent_blackhole_p150", "tenstorrent_wormhole_n150"] },
  { re: /\bchiplets?\b/i, label: "chiplet", covers: ["amd_mi300x", "nvidia_b200"] },
  { re: /\bphotonic\b|\boptical\b|\bco[- ]?packaged\b/i, label: "photonics", covers: [] },
  { re: /\b3d[- ]?stack(?:ed)?\b|\bhybrid[- ]?bond(?:ed|ing)?\b/i, label: "3D-stacked DRAM", covers: ["fabric_direct_dram"] },
];

function chipName(id: string, presets: HardwarePreset[]): string {
  return presets.find((p) => p.id === id)?.name || id;
}

const referenceOnly = (p: HardwarePreset) =>
  `${p.aliases?.[0] ?? p.name} is reference-only: ${p.compatibility_note ?? "not characterized"}`;

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

const METRIC_ALIASES: Array<[RegExp, MetricId]> = [
  [/\bttft\s*(?:per|\/)\s*(?:j|joule)\b|\bms\s*\/\s*j\b/i, "energy_delay"],
  [/\benergy[- –]?delay\b|\bedp\b/i, "energy_delay"],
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
  [/\barea\s+(?:density|efficiency)\b/i, "tok_s_per_mm2"],
  [/\btok\/s\/mm/i, "tok_s_per_mm2"],
  [/\btok\/s\/w\b|(?<!\barea\s+)\befficiency\b/i, "tok_s_per_w"],
  [/\bthroughput\b|\btok\/s\b/i, "throughput_tps"],
];

/** Both phases, or several models, side by side. ``vlsr/ui_compiler.py`` turns the same wordings into a sweep. */
const BESIDE = "\\s*(?:vs?\\.?|versus|and|or|against|&|/)\\s*";
const OR_WITH = `(?:${BESIDE}|\\s+with\\s+)`;
const BOTH_PHASES = new RegExp(`\\bdecode${OR_WITH}prefill\\b|\\bprefill${OR_WITH}decode\\b|\\bboth phases\\b|\\b(?:sweep|vary|across|compare)\\s+(?:the\\s+)?(?:two\\s+)?phases?\\b`, "i");
const WHICH = "(?:(?:the|all|across|over|different|featured|bundled)\\s+)*";
const SEVERAL_MODELS = new RegExp(`\\b(?:sweep|vary|scan|across)\\s+${WHICH}models?\\b|\\bcompare\\s+${WHICH}models\\b`, "i");
const BETWEEN_MODELS = new RegExp(`^\\s*(?:,|;|${BESIDE}|,\\s*(?:and|or)\\b)\\s*$`, "i");

const PLOT_VERB = /^(?:plot|chart|graph)\b/i;

/**
 * Metrics asked for by a word too common to mean one elsewhere ("a low power chip"), so read only after "plot". Each
 * gives way to a metric that already claimed the word: "plot power density" is not also a plot of power.
 */
const PLOTTED_ALIASES: Array<[RegExp, MetricId, RegExp]> = [
  [/\benergy\b/i, "energy_j_per_token", /^energy_/],
  [/\bpower\b|\bwatts?\b/i, "power_w", /^(?:power_|tok_s_per_w$)/],
];

/**
 * Interprets incremental, chain-of-thought engineering prompts against the live canvas:
 * adding/removing accelerators, switching workload parameters, or pinning/plotting derived metrics.
 */
export function parseCanvasIntent(
  prompt: string,
  presets: HardwarePreset[],
  models: ModelEntry[],
  current?: CanvasState,
): CanvasIntent {
  // The words of a repository name are not designs, metrics or arithmetic.
  const hub = findHubRef(prompt);
  const q = (hub ? prompt.slice(0, hub.start) + " " + prompt.slice(hub.end) : prompt).trim();
  if (!q && !hub) return { handled: false };

  const readySet = new Set(presets.filter((p) => p.llm_ready !== false).map((p) => p.id));
  const isReady = (id: string) => readySet.size === 0 || readySet.has(id);
  const unavailable = presets.filter((p) => p.llm_ready === false && CHIP_ALIASES.some(([re, id]) => id === p.id && re.test(q)));
  // Reference chips by their spec name ("nw45_vlsr"), as the server lists them.
  const matchedChips: string[] = presets
    .filter((p) => p.kind === "chip" && isReady(p.id) && new RegExp(`\\b${p.id.replace(/^chip:/, "")}\\b`, "i").test(q))
    .map((p) => p.id);
  for (const [re, id] of CHIP_ALIASES) {
    if (re.test(q) && isReady(id) && !matchedChips.includes(id)) {
      matchedChips.push(id);
    }
  }
  // A bare "SRAM" design request (e.g. "an SRAM design") falls back to the multi-chip SRAM mesh
  // when no more specific SRAM architecture (wafer-scale, Groq, Cerebras) was named.
  if (/\bsram\b/i.test(q) && !matchedChips.some((c) => SRAM_CHIPS.includes(c)) && isReady("fabric_sram_mesh")) {
    matchedChips.push("fabric_sram_mesh");
  }

  const unmatched = CONCEPT_TERMS
    .filter((t) => t.re.test(q) && !matchedChips.some((c) => t.covers.includes(c)))
    .map((t) => t.label);

  const intent: CanvasIntent = { handled: false };
  if (unmatched.length) intent.unmatched = unmatched;
  const notes: string[] = [];
  const names = (ids: string[]) => ids.map((id) => chipName(id, presets)).join(", ");

  if (/^(?:reset|clear|fresh|start over)(?:\s+(?:canvas|all|comparison|designs))?$/i.test(q)) {
    return { handled: true, resetCanvas: true, summary: "Reset canvas to default architectures" };
  }

  // Check for explicit formula expression (e.g. "plot throughput / (power * area)" or "metric: mem_bw / power" or bare "throughput / power")
  const formulaPrefix = q.match(/^(?:plot|metric|formula|show|add metric)\s*:?\s*(.+)$/i);
  const candidateExpr = (formulaPrefix ? formulaPrefix[1] : q).trim();
  // "energy/token" and "energy-delay" are names, not arithmetic on a variable.
  if (/[+\-*/^]/.test(candidateExpr) && !/^energy\s*(?:\/\s*tok(?:en)?|[-–]\s*delay(?:\s+product)?)$/i.test(candidateExpr)) {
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
    const missing = unknownVariables(candidateExpr);
    if (missing.length) {
      return { handled: true, error: `Unknown in formula: ${missing.join(", ")}. Use ${PRIMITIVE_VARS.slice(0, 8).map((v) => v.name).join(", ")}…` };
    }
  }

  // Several models or both phases on one design are a sweep of it. The comparison shows one of each.
  const named = namedModels(prompt, models);
  const beside = named.some((m, i) => i > 0 && BETWEEN_MODELS.test(prompt.slice(named[i - 1].end, m.start)));
  const wrong = beside ? named.find((m) => m.unknown)?.unknown : undefined;
  if (wrong) return { handled: true, error: unknownModelMessage(wrong, models) };
  if (BOTH_PHASES.test(q) || SEVERAL_MODELS.test(q) || (new Set(named.map((m) => m.id)).size > 1 && (beside || /\bcompar/i.test(q)))) {
    return { handled: false };
  }
  // A sweep is the compiler's to answer. So are the fabric's own knobs.
  const workload = parseWorkload(resolveModel(q, models).rest);
  if (workload.range || /\bsweep\b|\bpipelined\b|\bbroadcast\b|\bprefetch\b|\barray_count\b|\b\d+\s*arrays?\b/i.test(q)) {
    return { handled: false };
  }
  const model = resolveModel(hub ? hub.text : q, models);
  if (model.unknown) return { handled: true, error: unknownModelMessage(model.unknown, models) };
  if (workload.errors.length) return { handled: true, error: `Nothing changed: ${workload.errors.join("; ")}.` };

  const isRemove = /\b(remove|drop|hide|without|exclude)\b/i.test(q);
  // "A100 vs H100" is a comparison of those two. "Add", "also" and "with" keep what is there.
  const isOnly = (/\b(only|just)\b/i.test(q) && matchedChips.length >= 1)
    || (matchedChips.length >= 2 && /\b(?:vs\.?|versus|against|compare)\b/i.test(q) && !/\b(?:add|throw in|include|also|plus|with)\b/i.test(q));
  const asksToAdd = /\b(add|throw in|include|also|compare|vs\.?|versus|against|plus)\b/i.test(q) || (/^(?:make|show|try|use|give|open|i want|let's see)\b/i.test(q) && matchedChips.every((c) => c.startsWith("chip:")) && matchedChips.length > 0);
  const isAdd = asksToAdd || /\bwith\b/i.test(q);
  const runsOn = matchedChips.length > 0 && !isRemove && !isOnly && !asksToAdd;
  if (runsOn) {
    // Number formats are the compiler's: the comparison has none to set.
    if (/\b(?:int|fp|bf)\d+\b|\bquanti[sz]/i.test(q)) return { handled: false, runsOn: matchedChips };
    if (matchedChips.every((c) => c === current?.design)) matchedChips.length = 0;
    else intent.runsOn = [...matchedChips];
  }
  if (unavailable.length && !matchedChips.length && !runsOn && !isRemove && !asksToAdd) {
    return { handled: true, error: `Nothing changed: ${unavailable.map(referenceOnly).join("; ")}.` };
  }

  // Track whether anything would actually change on a known canvas.
  let changes = 0;
  const onCanvas = (id: string) => current?.chips.includes(id) ?? false;

  if (matchedChips.length > 0) {
    if (isRemove) {
      intent.removeChips = matchedChips;
      intent.handled = true;
      const present = current ? matchedChips.filter(onCanvas) : matchedChips;
      // App never empties the canvas: removing every chip on it is a no-op.
      const wouldEmpty = current ? current.chips.every((c) => matchedChips.includes(c)) : false;
      if (present.length && !wouldEmpty) {
        changes++;
        notes.push(`Removed ${plural(present.length, "design")}`);
      } else if (current) {
        notes.push(present.length ? "Kept canvas (can't remove every design)" : `Not on canvas: ${names(matchedChips)}`);
      }
    } else if (isOnly) {
      intent.onlyChips = matchedChips;
      intent.handled = true;
      if (!current || current.chips.join(",") !== matchedChips.join(",")) changes++;
      notes.push(`Focused on ${plural(matchedChips.length, "design")}`);
    } else {
      // A design named without a verb joins the comparison next to whatever else the prompt sets. Alone, it is left
      // to the compiler (see the end).
      intent.addChips = matchedChips;
      if (isAdd) intent.handled = true;
      if (current) {
        const netAdd = matchedChips.filter((c) => !onCanvas(c));
        const already = matchedChips.filter(onCanvas);
        intent.netAddChips = netAdd;
        intent.alreadyOnCanvas = already;
        if (netAdd.length) {
          changes++;
          notes.push(`Added ${plural(netAdd.length, "design")} (${names(netAdd)})`);
        }
        if (already.length) notes.push(`Already on canvas: ${names(already)}`);
      } else {
        changes++;
        notes.push(`Added ${plural(matchedChips.length, "design")}`);
      }
    }
  }

  // Workload mutations
  const phase: "prefill" | "decode" | null =
    /\bprefill\b|\bttft\b|\btime\s+to\s+first\s+token\b/i.test(q) ? "prefill" : /\bdecode\b/i.test(q) ? "decode" : null;
  if (phase) {
    intent.setPhase = phase;
    intent.handled = true;
    if (!current || current.phase !== phase) {
      changes++;
      notes.push(`Switched to ${phase}`);
    }
  }

  const { batch, context, tp, pp } = workload.set;
  if (context !== undefined) {
    intent.setContext = context;
    if (!current || current.context !== context) { changes++; notes.push(...describeSettings({ context })); }
  }
  if (batch !== undefined) {
    intent.setBatch = batch;
    if (!current || current.batch !== batch) { changes++; notes.push(...describeSettings({ batch })); }
  }
  if (tp !== undefined) intent.setTp = tp;
  if (pp !== undefined) intent.setPp = pp;
  if (tp !== undefined || pp !== undefined) { changes++; notes.push(...describeSettings({ tp, pp })); }
  if (batch !== undefined || context !== undefined || tp !== undefined || pp !== undefined) intent.handled = true;

  if (model.id) {
    intent.setModel = model.id;
    intent.handled = true;
    if (!current || current.model !== model.id) {
      changes++;
      notes.push(`Model ${modelLabel(models.find((m) => m.id === model.id)!)}`);
    }
  }

  // Metric focus / derived readouts
  const matchedMetrics: MetricId[] = [];
  for (const [re, mid] of METRIC_ALIASES) {
    if (re.test(q) && !matchedMetrics.includes(mid)) matchedMetrics.push(mid);
  }
  if (PLOT_VERB.test(q)) {
    for (const [re, mid, claimed] of PLOTTED_ALIASES) {
      if (re.test(q) && !matchedMetrics.some((m) => claimed.test(m))) matchedMetrics.push(mid);
    }
  }
  if (matchedMetrics.length > 0) {
    intent.pinMetrics = matchedMetrics;
    intent.setYAxis = matchedMetrics[0];
    intent.handled = true;
    const newPins = matchedMetrics.filter((m) => !(current?.pinnedMetrics ?? []).includes(m));
    if (!current || newPins.length || current.yMetric !== matchedMetrics[0] || (current.lens && current.lens !== "performance")) {
      changes++;
    }
    notes.push(`Pinned ${matchedMetrics.map((id) => metricById(id).shortLabel).join(", ")}`);
  }

  // Lens hints
  const lens: CanvasIntent["setLens"] =
    /\bfloorplan\b|\bdie area\b|\bsilicon area\b/i.test(q) ? "area" :
    /\bthermal\b|\bcooling\b|\btemperature\b/i.test(q) ? "power_thermal" :
    /\bmemory hierarchy\b|\bmemory lens\b/i.test(q) ? "memory" :
    // Area and memory have no curve to plot: they are lenses of their own.
    PLOT_VERB.test(q) && !matchedMetrics.length ? (/\barea\b/i.test(q) ? "area" : /\bmemory\b/i.test(q) ? "memory" : undefined) : undefined;
  if (lens) {
    intent.setLens = lens;
    intent.handled = true;
    if (!current || current.lens !== lens) changes++;
  }

  // Named chips that cannot be evaluated are said, not dropped.
  if (unavailable.length && !isRemove) {
    notes.push(...unavailable.map(referenceOnly));
    intent.handled = true;
  }
  if (!intent.handled) return { handled: false, ...(unmatched.length ? { unmatched } : {}), ...(intent.runsOn ? { runsOn: intent.runsOn } : {}) };
  const wide = matchedChips.length || unavailable.length || matchedMetrics.length || lens;
  intent.workloadOnly = intent.handled && !wide;

  if (current && intent.handled && changes === 0) {
    intent.noop = true;
    if (!notes.length) notes.push("Canvas already matches this request");
    else notes.push("nothing changed");
  }
  if (unmatched.length) notes.push(`No design matched: ${unmatched.join(", ")}`);

  intent.summary = notes.join(" · ");
  return intent;
}
