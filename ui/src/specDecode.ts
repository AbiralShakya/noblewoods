export interface SpecDecode {
  /** Tokens the draft model proposes per round. */
  lookahead: number;
  /** Chance that the verifier keeps a proposed token, 0 to 1. */
  acceptance: number;
}

export const SPEC_DECODE_DEFAULT: SpecDecode = { lookahead: 4, acceptance: 0.6 };
export const MAX_LOOKAHEAD = 16;
export const SPEC_STUDY_FILE = "speculative.yaml";
export const SPEC_STUDY_COMMAND = `vlsr design ${SPEC_STUDY_FILE}`;

export function clampSpec(s: SpecDecode): SpecDecode {
  const num = (v: unknown, fallback: number) => (typeof v === "number" && Number.isFinite(v) ? v : fallback);
  return {
    lookahead: Math.min(MAX_LOOKAHEAD, Math.max(1, Math.round(num(s.lookahead, SPEC_DECODE_DEFAULT.lookahead)))),
    acceptance: Math.min(1, Math.max(0, num(s.acceptance, SPEC_DECODE_DEFAULT.acceptance))),
  };
}

/** Output tokens one request gains per round, the verifier's own token included. Same sum as `vlsr/pipeline.py`. */
export function tokensPerRound({ lookahead, acceptance }: SpecDecode): number {
  let sum = 0;
  for (let i = 0; i <= lookahead; i++) sum += acceptance ** i;
  return sum;
}

/** The bundled `examples/serving/speculative.yaml` study with these settings. */
export function specStudyYaml({ lookahead, acceptance }: SpecDecode): string {
  return `pools:
  coupled:
    hardware: fabric_speculative
    parallelism: {tp: 2}
stages:
  - name: propose
    pool: coupled
    workload:
      model: JackFram/llama-68m
      revision: 9de84537b6aa98de634ad0fbb1608e9d6a019355
      context: 512
      precision: {weights: int4, activations: int8, kv_cache: bf16, compute: int8}
    placement:
      - {class: weight, level: sram}
      - {class: embedding_table, level: sram}
      - {class: kv_cache, levels: [sram, hbm]}
  - name: check
    pool: coupled
    workload:
      model: NousResearch/Llama-2-7b-hf
      precision: {weights: int8, activations: int8, kv_cache: bf16, compute: int8}
      revision: 8efe6c9b93655b934e27bd9981e3ec13e55aee9d
      context: 512
    placement:
      - {class: weight, level: hbm}
      - {class: embedding_table, level: hbm}
      - {class: kv_cache, level: hbm}
schedule:
  policy: speculative
  draft: propose
  verifier: check
  lookahead: ${lookahead}
  acceptance: ${acceptance}
`;
}
