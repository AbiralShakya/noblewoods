"""Numerics contract: for each tensor class and arithmetic unit of a design, say whether its format is
  * "verified"            : a measured model-quality run covers it (file, variant, KL / perplexity named),
  * "passes static rules" : a rule in numerics_rules.py passes (which rule, the margin),
  * "fails static rules"  : a rule fails (why),
  * "unverified"          : no run and no rule decides it.
Anything the RTL and simulator leave undefined is reported as "unspecified, assumed X" next to the status, never
silently passed. Static passes for the recurrent state are additionally marked "model quality unverified until the
reference hardware evaluation", because the state rules bound state SNR, not perplexity.

Interface:
  check(tensor_class, fmt, info) -> (ok, why)       the call vlsr/levers_report.py makes
  contract(run_or_design) -> dict                   full contract for a design dict or an evaluated run's dict
  render(contract_dict) -> str                      text rendering
Light: pure Python, no evaluation.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from vlsr import numerics_rules as R

# ---------------------------------------------------------------- measured evidence (B300 run, Dec 2026)
EVIDENCE = {
    'file': 'qwen4_fwd/numerics.json (B300 run record, not distributed)',
    'model': 'Qwen4-35B-A3B, WikiText-2 prefill 4,096 tokens, 32 decode steps, B300',
    'variants': {   # variant: (formats covered, prefill ppl, decode KL to bf16 reference, top-1 agreement)
        'ref': ({'weights': 'bf16', 'activations': 'bf16'}, 14.2341, 0.0, 1.0),
        'w8': ({'weights': 'int8'}, 14.31, 0.011389, 0.9688),
        'w8a8': ({'weights': 'int8', 'activations': 'int8'}, 14.2957, 0.027709, 0.875),
        'mxw': ({'weights': 'mxfp8'}, 14.2742, 0.030113, 0.9062),
        'mxwa': ({'weights': 'mxfp8', 'activations': 'mxfp8'}, 14.3144, 0.036746, 0.875),
    },
}
# measured static facts (numerics/RESULTS.md B1, B3; layer 0 / 3 of the same capture)
MEASURED = {
    'accumulator_peak_bits': 22,         # router, the widest of 13 projections (others 18-21)
    'accumulator_K_max': 4096,
    'layer0_alpha_rms': [0.386771, 0.0, 0.999712, 0.984239, 0.705492, 0.668428, 0.452569, 0.501552, 1.0, 0.0, 0.0,
                         0.999937, 0.971229, 0.999994, 0.749159, 0.740658, 0.99916, 0.0, 0.344844, 0.938526, 0.492333,
                         0.752411, 0.64562, 0.609429, 0.999545, 0.997481, 0.403409, 0.553525, 0.545688, 0.037177,
                         0.807302, 0.090754],
    'layer0_alpha_mean': [0.3409414, 0.0, 0.9997119, 0.9824566, 0.6745829, 0.6354353, 0.4304053, 0.4555599, 0.9999999,
                          0.0, 0.0, 0.9999369, 0.9677131, 0.9999939, 0.7206096, 0.7224778, 0.9991597, 0.0, 0.2459418,
                          0.9348577, 0.4626404, 0.7347556, 0.6141516, 0.5658703, 0.9995445, 0.9974606, 0.3810245,
                          0.5325224, 0.5209017, 0.017375, 0.7969458, 0.0879042],
    'conv_state_reference_is_bf16': True,
}

# ---------------------------------------------------------------- spec gaps: proposed defaults
SPEC_GAPS = {
    'accumulator_overflow': ('saturate', 'Gemmini-style int32 add that saturates at ±(2^31 - 1): a wrap would turn a '
                             'rare overflow into a sign flip, and the data needs <= 22 bits so saturation is never hit'),
    'vector_rounding': ('fp32 round-to-nearest-even, subnormals flushed', 'matches the routed units (cvt, fdiv, '
                        'state tile) and FPnew\'s default; flushing costs nothing measurable on Qwen4 activations'),
    'weight_scale': ('fp32 scale per output row (per channel), symmetric int8 clip ±127', 'the recipe the B300 run '
                     'measured (w8 / w8a8 rows of numerics.json); finer groups would change the verified KL'),
}

# the final design (dossier redesign + GDN tile as routed, bf16 state RTN)
FINAL_DESIGN = {
    'name': 'fabric_hbm redesign + memory-side GDN tile (per-lane gated), as routed',
    'formats': {
        'weights': 'int8', 'activations': 'int8', 'accumulator': 'int32', 'vector_lanes': 'fp32',
        'kv_cache': 'bf16', 'recurrent_state': 'bf16', 'conv_state': 'bf16',
        'state_tile_lane': 'fp32xbf16+fp32', 'state_tile_scalar': 'fp32', 'divider': 'fp32', 'exp': 'fp32',
        'converter': 'cvt modes 0-4',
    },
    'state_rounding': 'rtn',
    'context': 4096,
}

_RTL_VERIFIED = {   # units whose arithmetic emulation is bit-exact against their RTL (numerics/check_emulate.json)
    'state_tile_lane': '30,000 vectors, 0 mismatches vs gdn_fma.v (BW=8)',
    'state_tile_scalar': '30,000 vectors, 0 mismatches vs gdn_fma.v (BW=24)',
    'divider': '240,000 vectors, 0 mismatches vs fdiv.v golden; correctly rounded',
    'exp': '170,011 vectors, 0 mismatches vs exp_unit.v model; <= 1 ulp vs a 120-digit reference',
    'converter': '200,000 vectors, 0 mismatches vs cvt.v golden; RNE, int8 saturating, exact 3 x bf16 split',
    'sfu': '454,364 vectors over its four functions (random words, random normals, specials, table edges, exp2 '
           'over |x| < 130), 0 mismatches vs sfu.v RTL and its routed netlist with SDF at three corners '
           '(physical/openroad/sfu/signoff4); not IEEE-exact: max error rcp 1.37e-4 and rsqrt 6.3e-5 relative, '
           'log2 1.05e-4 absolute, exp2 4.9e-5 relative, exhaustive (accuracy_exhaustive.json, accuracy_log_exp.json); '
           'natural log by log2 with a series near 1 (vector_recipes.SFU_RECIPES): 0 of 4,500 vocabulary-scale '
           'Gumbel-max draws flipped (gumbel_vocab_measured.json)',
}
# The SFU's effect on the ops that use it, measured on Qwen4 decode operands (physical/openroad/sfu/
# numerics_measured.json; configuration l12): summed op NSR over 25 ops of layers 0 and 3, outputs stored bf16.
SFU_OP_EVIDENCE = {'file': 'physical/openroad/sfu/numerics_measured.json', 'config': 'l12', 'summed_nsr': 4.99e-6,
                   'budget_nsr': 2.9e-5, 'worst_op': 'l0.gdn.z_silu, 60.9 dB',
                   'budget_rule': '1 % of the w8 summed op NSR (numerics/RESULTS.md B6)'}


def check(tensor_class: str, fmt: str, info: Mapping[str, Any] | None = None) -> Tuple[bool, str]:
    """(ok, why) for one tensor class in one format. Same contract as numerics_rules.check, with the measured model
    facts filled in when info leaves them out."""
    info = dict(info or {})
    if tensor_class in ('accumulator', 'matrix_accumulator'):
        info.setdefault('K', MEASURED['accumulator_K_max'])
        info.setdefault('measured_peak', 2 ** (MEASURED['accumulator_peak_bits'] - 1) - 1)
    if tensor_class == 'recurrent_state':
        info.setdefault('alphas', MEASURED['layer0_alpha_mean'] if info.get('rounding', 'rtn') == 'rtn'
                        else MEASURED['layer0_alpha_rms'])
    if tensor_class == 'conv_state' and fmt == 'bf16':
        return True, 'the reference model\'s conv windows are exactly bf16 (100 % round-trip): no added error'
    if tensor_class == 'kv_cache' and fmt in ('bf16', 'fp32'):
        return True, 'KV stored as the reference model stores it (bf16)'
    if tensor_class == 'vector_lanes' and fmt == 'fp32':
        return True, 'fp32 vector math as the reference computes it'
    return R.check(tensor_class, fmt, info)


def _status(ok, rule_known=True):
    return ('passes static rules' if ok else 'fails static rules') if rule_known else 'unverified'


def contract(run_or_design: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    """Contract for a design dict ({'formats': {...}, 'state_rounding', 'context', 'per_head_mantissa', 'alphas'}) or an
    evaluated run's result dict (its 'precision' / 'workload.precision' block is read). Defaults to FINAL_DESIGN."""
    d = dict(run_or_design or FINAL_DESIGN)
    fm = dict(d.get('formats') or {})
    prec = d.get('precision') or (d.get('workload') or {}).get('precision') or {}
    for k, v in prec.items():
        fm.setdefault({'kv_cache': 'kv_cache', 'weights': 'weights', 'activations': 'activations'}.get(k, k), v)
    rnd = d.get('state_rounding', 'rtn'); n = d.get('context', 4096)
    out = {'design': d.get('name', 'design'), 'context': n, 'entries': {}}
    E = out['entries']

    # weights / activations: verified if a measured variant covers the pair
    w, a = fm.get('weights'), fm.get('activations')
    cover = [v for v, (f, *_rest) in EVIDENCE['variants'].items()
             if f.get('weights') == w and f.get('activations', 'bf16') == (a if a in ('int8', 'mxfp8') else 'bf16')]
    for cls in ('weights', 'activations'):
        if cls not in fm:
            continue
        if cover:
            v = cover[0]; _, ppl, kl, top1 = EVIDENCE['variants'][v]
            E[cls] = dict(fmt=fm[cls], status='verified', evidence=f"{EVIDENCE['file']} variant {v}: prefill ppl {ppl} "
                          f"(ref 14.2341), decode KL {kl}, top-1 {top1}; {EVIDENCE['model']}")
        else:
            ok, why = check(cls, fm[cls], {})
            E[cls] = dict(fmt=fm[cls], status=_status(ok), evidence=why)
        if cls == 'weights':
            E[cls]['unspecified'] = f"weight scale format/granularity: assumed {SPEC_GAPS['weight_scale'][0]} ({SPEC_GAPS['weight_scale'][1]})"

    if 'accumulator' in fm:
        ok, why = check('accumulator', fm['accumulator'], {})
        E['accumulator'] = dict(fmt=fm['accumulator'], status=_status(ok), evidence=why,
                                unspecified=f"overflow behaviour: assumed {SPEC_GAPS['accumulator_overflow'][0]} "
                                            f"({SPEC_GAPS['accumulator_overflow'][1]})")
    if 'vector_lanes' in fm:
        ok, why = check('vector_lanes', fm['vector_lanes'], {})
        E['vector_lanes'] = dict(fmt=fm['vector_lanes'], status=_status(ok), evidence=why,
                                 unspecified=f"rounding mode and subnormals: assumed {SPEC_GAPS['vector_rounding'][0]} "
                                             f"({SPEC_GAPS['vector_rounding'][1]})")
    for cls in ('kv_cache', 'conv_state'):
        if cls in fm:
            ok, why = check(cls, fm[cls], {})
            E[cls] = dict(fmt=fm[cls], status=_status(ok), evidence=why)

    if 'recurrent_state' in fm:
        info = dict(context=n, rounding='rtn' if rnd == 'rtn' else 'sr')
        if d.get('per_head_mantissa'):
            info['per_head_mantissa'] = d['per_head_mantissa']
        if d.get('alphas'):
            info['alphas'] = d['alphas']
        ok, why = check('recurrent_state', fm['recurrent_state'], info)
        e = dict(fmt=fm['recurrent_state'] + (' per-head widths' if d.get('per_head_mantissa') else '') + f' ({rnd})',
                 status=_status(ok), evidence=why,
                 rule='RTN freeze threshold (Lost in Rounding arXiv 2611.12127 Sec. 2; Forgetting to Forget, ICLR 2027 '
                      'sub.) and SR noise gain sigma^2/(1-a^2) (Khilar arXiv 2609.39185 App. A); alphas: Qwen4 layer 0 capture')
        if ok:
            e['model_quality'] = 'unverified until reference hardware evaluation'
        if rnd in ('sr', 'dither', 'weyl'):
            # Unbiased rounding: the 40 dB state-SNR target is not the criterion that decides quality (the error does
            # not freeze the decay); the published result is about NLL, and Qwen4 has not been measured.
            e['status'] = 'unverified'
            e['evidence'] = f'static SR state SNR: {why}'
            e['rounding_note'] = ('stochastic/dithered rounding is unbiased and published to remove 91.4 % of the RTN '
                                  'excess NLL on Qwen3.5-0.8B (Forgetting to Forget); Weyl dither (Khilar arXiv 2609.39185)')
            e['model_quality'] = 'unverified until reference hardware evaluation'
        E['recurrent_state'] = e

    for unit in ('state_tile_lane', 'state_tile_scalar', 'divider', 'exp', 'converter'):
        if unit in fm:
            E[unit] = dict(fmt=fm[unit], status='verified', evidence='arithmetic bit-exact to RTL: ' + _RTL_VERIFIED[unit] +
                           '; effect on model quality covered only through the formats above')
    if 'sfu' in fm:
        ev = SFU_OP_EVIDENCE
        E['sfu'] = dict(fmt=fm['sfu'], status='verified',
                        evidence=f"arithmetic bit-exact to RTL: {_RTL_VERIFIED['sfu']}; op outputs on Qwen4 decode "
                                 f"operands: summed NSR {ev['summed_nsr']:.3g} against a budget of {ev['budget_nsr']:.3g} "
                                 f"({ev['budget_rule']}), worst op {ev['worst_op']} ({ev['file']})",
                        model_quality='decode KL with the SFU in the loop unverified until reference hardware evaluation')
    for cls, fmt in fm.items():
        if cls not in E:
            E[cls] = dict(fmt=fmt, status='unverified', evidence='no measured run and no static rule for this class')
    out['summary'] = {s: sorted(k for k, v in E.items() if v['status'] == s)
                      for s in ('verified', 'passes static rules', 'fails static rules', 'unverified')}
    return out


def render(c: Mapping[str, Any]) -> str:
    lines = [f"Numerics contract: {c['design']} (context {c['context']})", '']
    for cls, e in c['entries'].items():
        lines.append(f"{cls:18s} {e['fmt']:28s} {e['status'].upper()}")
        lines.append(f"{'':18s}   {e['evidence']}")
        for k in ('unspecified', 'model_quality', 'rounding_note', 'rule'):
            if k in e:
                lines.append(f"{'':18s}   {k.replace('_', ' ')}: {e[k]}")
    lines.append('')
    for s, ks in c['summary'].items():
        lines.append(f"{s}: {', '.join(ks) if ks else '-'}")
    return '\n'.join(lines)


if __name__ == '__main__':
    print(render(contract()))
