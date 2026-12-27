// Shapes follow the workbench API contract. Every field the UI reads is
// optional-tolerant so a partial backend response degrades instead of crashing.

export type Origin = "inferred" | "explicit" | "preset" | "clicked" | "asserted";

export interface Health {
  ok: boolean;
  version?: string;
  hosted?: boolean;
  backends?: Record<string, boolean>;
  llm_configured?: boolean;
  /** Whether the server can read PDF attachments. */
  pdf_extraction?: boolean;
}

export interface HardwarePreset {
  id: string;
  name: string;
  short?: string;
  category?: string;
  summary?: string;
  /** Sold or used by its maker; a design of ours that was never built; or a template to edit, which nothing was compared with. */
  status?: "built" | "design" | "template";
  /** Process, memory and peak rate in one line, read from the preset. */
  facts?: string | null;
  /** For each phase, how far past answers for it were from measurements. */
  record?: Record<string, string>;
  /** Set for a proposed design: the condition its results hold under. */
  proposal?: string | null;
  /** Standard errors, as factors, that a comparison gives this chip alone: one where it was measured, several where nothing was. */
  side_errors?: number[];
  installed_chips?: number;
  default_tp?: number;
  default_pp?: number;
  supported_formats?: string[];
  llm_ready?: boolean;
  /** "chip" for a reference chip spec (chip:nw45_vlsr), which runs as the one chip it states. */
  kind?: string;
  compatibility_note?: string | null;
  /** What people call it; the first is the one completions insert. */
  aliases?: string[];
}

export interface LocalPreset {
  id: string;
  name: string;
  kind: "hardware" | "kernel" | string;
  yaml: string;
}

export interface ModelEntry {
  id: string;
  name: string;
  path?: string;
  params_b?: number;
  is_moe?: boolean;
  /** Architecture in a few words, e.g. "MoE · hybrid GDN". */
  kind?: string;
  featured?: boolean;
  aliases?: string[];
  lab?: string;
  /** Parameters one token uses, in billions; below params_b when experts are routed. */
  active_params_b?: number;
  hf_repo?: string;
  revision?: string;
  /** Brought in from Hugging Face or a file since the server started. */
  imported?: boolean;
  /** Configuration keys the parser did not recognize, so their effect is not modeled. */
  unmodeled_fields?: string[];
}

export interface StarterScene {
  id: string;
  title: string;
  prompt: string;
  description?: string;
  config_yaml: string;
  sweep_param?: string | null;
  sweep_values?: SweepValue[] | null;
}

/** A number format our designs can be shown in, and what is known of a model's quality in it. The first one is the chip files' own. */
export interface ChipFormat {
  id: string;
  label: string;
  quality: { status: "measured" | "reference" | "unverified"; text: string; /** The model the text is about. */ model: string };
}

/** A past engine run kept in the repository, shown until the app's own run is done. */
export interface KnownResult {
  chip: string; model: string; phase: string; context: number; batch: number;
  tokens_per_s: number; j_per_token: number; power_w: number; die_area_mm2: number | null; formats: string;
}

export interface PresetsResponse {
  known_results?: KnownResult[];
  chip_formats?: ChipFormat[];
  hardware_presets: HardwarePreset[];
  /** Designs the comparison opens with on this engine. */
  default_compare_chips?: string[];
  local_presets: LocalPreset[];
  models: ModelEntry[];
  starter_scenes: StarterScene[];
}

export interface Headline {
  tokens_per_s?: number | null;
  energy_j_per_token?: number | null;
  energy_mj_per_token?: number | null;
  /** One active chip. */
  power_w?: number | null;
  /** The chips that run the model: the scope of energy per token (energy × throughput). */
  system_power_w?: number | null;
  /** The same with the idle chips of the server a preset describes. Null when every installed chip runs. */
  installed_power_w?: number | null;
  installed_j_per_token?: number | null;
  /** How many run the model, and how many the preset installs. */
  chips?: number | null;
  installed_chips?: number | null;
  peak_temp_c?: number | null;
  thermal_status?: string | null;
  thermal_label?: string | null;
  cost_per_million_tokens_usd?: number | null;
  die_area_mm2?: number | null;
}

export type InfeasibleCategory =
  | "memory" | "thermal" | "power" | "geometry" | "topology" | "timing" | "precision" | "configuration" | "unavailable" | "other" | string;

/** Why a design has no numbers. The server says it; nothing here is worked out from the wording. */
export interface Refusal {
  /** The evaluator's full text. */
  refusal_reason?: string | null;
  /** The same in one sentence. */
  infeasible_reason?: string | null;
  infeasible_category?: InfeasibleCategory | null;
}

export type Category = "memory" | "compute" | "interconnect" | "dispatch" | "thermal" | "other" | string;

export interface BindingSegment {
  id: string;
  label: string;
  detail?: string;
  share_pct: number;
  time_ms?: number;
  category?: Category;
  related_knobs?: string[];
}

export interface EnergyRow {
  label: string;
  mj_per_token: number;
  share_pct?: number;
  kind?: "compute" | "memory" | "link" | "network" | "static" | "idle" | "other" | string;
  /** Bytes the active chips move for one token, where the evaluator counts them. */
  bytes_per_token?: number;
}

export type PrecisionRole = "weights" | "activations" | "kv_cache" | "compute";
export type PrecisionValues = Record<PrecisionRole, string>;

export interface PrecisionCard {
  /** In a few words: "BF16", or "INT8, BF16 cache". */
  text?: string;
  /** Formats in effect. */
  values: PrecisionValues;
  /** The design states its own formats and refuses others. */
  fixed: boolean;
  /** Formats this hardware supports in each role. */
  options: Partial<Record<PrecisionRole, string[]>>;
  presets: Array<{ label: string; values: PrecisionValues }>;
  labels: Record<string, string>;
}

export interface Assumption {
  path: string;
  label: string;
  value: unknown;
  origin?: Origin | string;
  provenance?: string;
  impact_pct?: number | null;
  impact_label?: string | null;
  /** Where the design stops running one step further: what stops it. */
  impact_category?: InfeasibleCategory | null;
  kind?: "enum" | "number" | "bool" | "text" | string;
  options?: Array<number | string | boolean> | null;
  sweepable?: boolean;
  category?: string;
  min?: number;
  max?: number;
  unit?: string;
}

export interface ProvenanceRow {
  path: string;
  label: string;
  value: unknown;
  status?: string;
  source?: string;
  overridable_as_asserted?: boolean;
}

export interface MemoryRow {
  tier: string;
  capacity_gb?: number | null;
  bandwidth_gb_s?: number | null;
  energy_pj_per_bit?: number | null;
  /** Placement from the evaluator: on_die, stacked_3d, package_25d, off_package, … */
  location?: string | null;
  class?: string | null;
  [k: string]: unknown;
}

export interface FeasibilityFix {
  label: string;
  patch?: Record<string, unknown>;
  description?: string;
}

export interface EvaluateResponse extends Refusal {
  ok: boolean;
  error?: string;
  cache_key?: string;
  elapsed_ms?: number;
  feasible?: boolean;
  feasibility_fixes?: Array<FeasibilityFix | string>;
  headline?: Headline;
  binding_chain?: BindingSegment[];
  energy_breakdown?: EnergyRow[];
  precision?: PrecisionCard;
  assumptions_card?: Assumption[];
  provenance?: ProvenanceRow[];
  floorplan_svg?: string | null;
  thermal_svg?: string | null;
  memory_table?: MemoryRow[];
  resolved_yaml?: string;
  diff_lines?: string[];
  cli_command?: string;
  raw_summary?: Record<string, unknown>;
  roofline?: RooflineData | null;
}

export interface RooflineData {
  peak_flops?: number;
  bandwidth_bytes_per_s?: number;
  points?: Array<{ label: string; intensity: number; flops: number }>;
}

export type SweepValue = number | string | boolean;

export interface SweepPoint extends Refusal {
  value: SweepValue;
  feasible?: boolean;
  /** Asked for and not answered yet. Set here, never by the server. */
  pending?: boolean;
  tokens_per_s?: number | null;
  /** One decode step, or the whole prompt in prefill. */
  step_time_ms?: number | null;
  energy_mj_per_token?: number | null;
  /** One active chip. */
  power_w?: number | null;
  /** Every installed chip, the scope of energy per token. */
  system_power_w?: number | null;
  error?: string | null;
  binding_label?: string | null;
  binding_category?: Category | null;
}

export interface SweepResponse {
  ok: boolean;
  error?: string;
  param: string;
  param_label?: string;
  points: SweepPoint[];
  compare_points?: SweepPoint[] | null;
  crossover?: { at_value: SweepValue; from: string; to: string } | null;
}

export interface BranchAlt {
  label: string;
  id: string;
  active?: boolean;
  patch?: Record<string, unknown>;
}

export interface UnmodeledConstraint {
  label?: string;
  message?: string;
  text?: string;
  reason?: string;
  fixes?: Array<{ label: string; patch?: Record<string, unknown>; prompt?: string }>;
}

export interface CompileResponse {
  ok: boolean;
  error?: string;
  config_yaml: string;
  yaml_diff?: string[];
  field_origins?: Record<string, Origin | string>;
  inferred_fields?: string[];
  branch_alternatives?: BranchAlt[];
  unmodeled_constraints?: Array<UnmodeledConstraint | string>;
  view_intent?: "evaluate" | "sweep" | "compare" | string;
  hero_widget?: string;
  active_widgets?: string[];
  sweep_spec?: { param: string; values: SweepValue[] } | null;
  explanation?: string;
  validation?: Refusal & { checked?: boolean; feasible?: boolean };
  used_llm?: boolean;
  provider?: string | null;
}

export interface Extraction {
  field: string;
  label?: string;
  value: unknown;
  status?: string;
  citation?: string;
  formula?: string;
}

export interface Gap {
  field: string;
  label?: string;
  default_value?: unknown;
  impact_label?: string;
  reason?: string;
}

export interface OpGraphNode {
  id?: string;
  op?: string;
  label?: string;
  name?: string;
  status?: string;
  supported?: boolean;
  note?: string;
}

export interface ExtractResponse {
  ok: boolean;
  error?: string;
  detected_kind?: string;
  suggested_name?: string;
  config_yaml?: string;
  extractions?: Extraction[];
  gaps?: Gap[];
  op_graph?: Array<OpGraphNode | string>;
  unmodeled_notes?: string[];
}

export interface VerifyEvent {
  stage: "started" | "progress" | "done" | "unavailable" | "error" | string;
  message?: string;
  progress?: number;
  ok?: boolean;
  result?: EvaluateResponse;
}

export interface Settings {
  provider: string;
  apiKey: string;
  model: string;
  theme: "dark" | "light";
}

export interface AreaBreakdown {
  compute_mm2?: number | null;
  sram_mm2?: number | null;
  other_mm2?: number | null;
  total_die_mm2?: number | null;
  /** Memory beside, above or below the compute die. Not part of total_die_mm2. */
  off_die_memory_mm2?: number | null;
  array_count?: number | null;
  vpu_count?: number | null;
}

export interface FrontierPoint extends Refusal {
  chip_id: string;
  chip_name: string;
  chip_short: string;
  batch: number;
  feasible: boolean;
  /** Part of the model this step kept off the chip because it did not fit: "n-gram table, 41 GB, in host memory". */
  memory_note?: string | null;
  /** Set when the engine's default sampler, not the GPU, sets this step's time. */
  sampler_note?: string | null;
  /** A preset whose speed is known to be far off: a label for the row, and the sentence behind it. */
  caution?: [string, string] | null;
  throughput_tps?: number | null;
  interactivity_tps?: number | null;
  step_time_ms?: number | null;
  tok_s_per_w?: number | null;
  tok_s_per_mm2?: number | null;
  energy_j_per_token?: number | null;
  cost_per_m_tok?: number | null;
  energy_mem_pct?: number | null;
  energy_compute_pct?: number | null;
  energy_static_pct?: number | null;
  /** One active chip. */
  power_w?: number | null;
  /** Die area of the chips that run the model, the scope of tok_s_per_mm2. */
  system_area_mm2?: number | null;
  /** The same with a server's idle chips included, when only some of its chips run the model. */
  installed_power_w?: number | null;
  installed_energy_j_per_token?: number | null;
  /** The number formats the step ran in: "BF16", or "INT8, BF16 cache". */
  formats?: string | null;
  /** The chips that run the model: energy_j_per_token × throughput_tps. */
  system_power_w?: number | null;
  installed_chips?: number | null;
  power_on_die_w?: number | null;
  power_density_w_mm2?: number | null;
  max_w_per_mm2?: number | null;
  cooling_limit_c?: number | null;
  thermal_status?: string | null;
  thermal_label?: string | null;
  throttle_factor?: number | null;
  freq_ghz?: number | null;
  chips?: number | null;
  memory_bw_gb_s?: number | null;
  memory_cap_gb?: number | null;
  memory_tech?: string | null;
  area_breakdown?: AreaBreakdown | null;
  die_area_mm2?: number | null;
  binding_label?: string | null;
  config_yaml: string;
  /** Why it does not run in the format the model was released in. `formats` says what it runs in. */
  format_note?: string | null;
  /** From a past run: the app is running this point again. */
  stored?: boolean;
  /** In another number format than the chip file's: the array area it adds, over the whole chip. */
  format_array_mm2?: number | null;
  /** The same step with a block format's fractional bits rounded down; the point itself has them rounded up. */
  format_other?: { tokens_per_s: number; j_per_token: number } | null;
}

export interface FrontierSeries {
  id: string;
  name: string;
  short: string;
  points: FrontierPoint[];
}

export interface FrontierResponse {
  ok: boolean;
  model: string;
  phase: string;
  context: number;
  tp: number;
  series: FrontierSeries[];
}
