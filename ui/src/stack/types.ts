import type { ReactElement } from "react";

/** One engine run: vlsr/stack/point.py. */
export interface Boundary { name: string; level: string; present: boolean; bytes_per_step: number | null; bandwidth_bytes_per_s: number | null; energy_per_bit_j: number | null; time_floor_s: number | null; actual_time_s: number | null; actual_energy_j: number | null; evidence: string; note?: string }
export interface Unit { unit: string; flops_per_step: number | null; peak_flops_per_s: number | null; energy_per_op_j: number | null; time_floor_s: number | null; actual_time_s: number | null; actual_energy_j: number | null; evidence: string }
export interface OpRow { name: string; kind: string; count: number; time_s: number; energy_j: number; hbm_bytes: number; flops?: number; terms_s?: Record<string, number>; bound_by: string }
export interface LayerRow { layer: number; time_s: number; energy_j: number; hbm_bytes: number; ops: Array<[name: string, us: number, bound: string]> }
export interface DieRow { name: string; role: string; area_mm2: number; count: number; sram_mm2: number | null; controller_mm2: number | null; used_mm2: number | null; tiers: string[] | null; bond_windows: number; sides: Record<string, Array<[number, number] | null>> }
export interface PointResult {
  /** The workload this run was for. */
  request?: { model: string; phase: string; batch: number; context: number };
  /** Something about this installation that changes the numbers. */
  warning?: string;
  ok: boolean; reason?: string; superseded?: boolean; phase: string; tokens_per_step: number;
  summary: Record<string, number | string | null> & { step_time_s: number; tokens_per_s: number; j_per_token: number; power_w: number; step_energy_j: number };
  boundaries: Boundary[]; compute: Unit[]; levels: Array<{ name: string; capacity_bytes: number | null; used_bytes: number | null }>;
  background: { energy_j?: number | null; static_power_w?: number | null } & Record<string, unknown>;
  geometry: { dies: DieRow[]; mxu_mm2: number | null; vpu_mm2: number | null; links: Record<string, Record<string, unknown>> };
  operations: { by_name: OpRow[]; layers: LayerRow[] }; process: unknown;
  rack?: { summary: PointResult["summary"]; rack: Record<string, unknown>; network: Boundary[] };
}

export interface CircuitAnswer {
  ok: boolean; reason?: string; superseded?: boolean;
  steps: Array<{ refused: string | null; speed: number | null; energy: number | null; least_energy: number | null; energy_same_traffic?: number | null; most_speed: number | null; before: { tokens_per_s: number; j_per_token: number }; after: { tokens_per_s: number; j_per_token: number } | null }>;
  clock_before: { ns: number; set_by: string }; clock_after: { ns: number; set_by: string };
}

/** What a step can read, and how it changes the chip file. */
export interface Ctx {
  /** The parsed chip file. `get` reads a dotted path with a default. */
  spec: Record<string, unknown>;
  get<V>(path: string, otherwise: V): V;
  /** Write the chip file. undefined removes the entry. Several edits make one run. */
  edit(changes: Array<[path: string, value: unknown]>): void;
  /** The last run that worked, or null before the first. */
  run: PointResult | null;
  /** This step's own data: vlsr/stack/steps/<id>.py data(). */
  data: any;
  /** Every step's data, by id. */
  all: Record<string, any>;
  workload: { model: string; phase: string; batch: number; context: number };
  /** Ask for the current chip's step over many chips (vlsr.rack). */
  rack(q: { chips: number; strategy: string; topology: string; algorithm: string }): Promise<PointResult>;
  /** Every operation of the model with its own time and energy (docs/design/architecture_view.md). */
  price(q: Record<string, unknown>): Promise<unknown>;
  /** The step on screen with a circuit of yours in one block: vlsr/stack/circuit.py. Times ours. */
  circuit(q: { block: string; energy: number; period?: number }): Promise<CircuitAnswer>;
  /** One change followed to one chip and to many: vlsr/stack/follow.py. */
  follow(q: Record<string, unknown>): Promise<any>;
  /** Redraw this step (for data that arrives later). */
  redraw(): void;
  dark: boolean;
}

export type Opt = Record<string, any>;
export type Control =
  | { type: "select"; label: string; options: Array<[value: string | number, label: string]>; value: string | number; set: (v: string) => void }
  | { type: "slider"; label: string; min: number; max: number; step: number; value: number; unit?: string; format?: (v: number) => string; set: (v: number) => void }
  | { type: "check"; label: string; value: boolean; set: (v: boolean) => void };


export interface Facts {
  /** Label and value. Keep values short, with units. */
  rows?: Array<[label: string, value: string]>;
  bars?: { unit: string; parts: Array<[label: string, value: number]> };
  /** Plain sentences: the equation used, a limit, what is assumed. */
  notes?: string[];
  /** A sentence in the warning colour. */
  warning?: string;
  /** TeX-free equations, one per line, in a monospace block. */
  equations?: string[];
  /** Where the numbers come from: file, paper or tool. */
  sources?: string[];
}

/** One change to the chip or the drawing, to run on the chip on screen. */
export interface Sweep { change: string; set?: Opt; edit?: Array<[path: string, value: unknown]> }
/** A step's equations and changes: notes/<id>.ts. What limits it and what a change gave: docs/design/circuit_to_token.md. */
export interface Note {
  /** The governing equations, evaluated for this chip. null: no run yet. */
  equations: Array<{ eq: string; value: (ctx: Ctx, o?: Opt) => string | null }>;
  sweeps: Sweep[];
}

export interface StackView {
  /** Same as the file name here and in vlsr/stack/steps. */
  id: string;
  /** Position in the walk from circuit to token. */
  order: number;
  title: string;
  /** One sentence under the title: what is drawn. */
  about: string;
  /** Whether the chip file and result belong beside this step. */
  chip?: boolean;
  options: Opt;
  /** The step's engineering drawing. */
  sheet(ctx: Ctx, o: Opt, set: (patch: Opt) => void): ReactElement;
  controls?(ctx: Ctx, o: Opt, set: (patch: Opt) => void): Control[];
  facts?(ctx: Ctx, o: Opt): Facts;
}
