"""Bit allocation as an optimization (no LLM in the loop): choose the stored format of each tensor class and each
recurrent-state head to minimize bytes (or energy) moved per decode token, subject to a total noise budget.

Noise model (measured on Qwen4-35B-A3B, numerics/RESULTS.md B4-B6):
  * Per projection class, the noise-to-signal power at the op OUTPUT for each format, from the B300 run's measured op
    SQNR (data/qwen4_fwd/numerics.json): weights-only variants give NSR_w; NSR_a = NSR(w,a) - NSR(w) (independent
    errors add). int6 / int4 have no measurement: their NSR is int8's scaled by 2^(2(8-b)) (the crest-factor law,
    6.02 dB per bit, right within 0.6 dB per tensor) and they are marked "unverified".
  * Accumulator: wide (int32 / fp32) adds nothing (121+ dB); a bf16 accumulator adds the measured B2 noise (22-33 dB).
  * Recurrent state, per head: measured per-head state SNR after 4,096 steps for bf16 RTN and bf16 SR
    (gdn_engine/per_head_rule/per_head.json; dither taken as SR, unverified); fp32 ~ none; INT6 / INT4 with SR from
    the SR noise law with b - 1 mantissa-equivalent bits (unverified). A head contributes 1/H of its layer's readout
    noise.
  * Total noise N = the sum over the 22 measured op instances (layer 0 and layer 3 stand for their layer classes) plus
    the state term. Calibration: decode KL ~ c * N^p fitted on the five measured quantized variants (KL ordering by N
    is exact, r = 0.80 linear). The fit is loose: it rests on 5 points, 32 decode tokens each.

Cost model: bytes per decode token (batch 1) over the full model (40 layers: 30 GDN, 10 attention, 256 experts with 8
active), and energy = bytes x HBM energy per byte for weights/activations plus, for the state, the tile's per-element
energy for each storage scheme (numerics/hw_state_schemes.json, hand estimates from the routed tile).

Method: per item, the lower convex hull of its (noise, cost) options; then a Lagrangian / marginal greedy that takes
the hull segments in order of cost saved per unit of added noise while the budget allows. An exhaustive search over a
small instance checks the greedy (tests/test_bit_allocation.py).
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

# ------------------------------------------------------------------ measured inputs (Dec 17, 2026), embedded
OP_SQNR_DB = {
"w8": {
"l0.gdn.in_proj_qkv": 42.35,
"l0.gdn.in_proj_z": 46.058,
"l0.gdn.in_proj_b": 46.658,
"l0.gdn.in_proj_a": 40.467,
"l0.gdn.out_proj": 34.246,
"l3.attn.q_proj": 46.093,
"l3.attn.k_proj": 37.152,
"l3.attn.v_proj": 34.86,
"l3.attn.o_proj": 32.8,
"l3.attn.indexer_qk_proj": 40.291,
"l0.moe.router": 50.784,
"l0.moe.shared_gate_proj": 41.947,
"l0.moe.shared_up_proj": 41.687,
"l0.moe.shared_down_proj": 41.062,
"l0.moe.routed_gate_up_proj": 40.318,
"l0.moe.routed_down_proj": 41.688,
"l3.moe.router": 51.336,
"l3.moe.shared_gate_proj": 37.542,
"l3.moe.shared_up_proj": 34.81,
"l3.moe.shared_down_proj": 39.519,
"l3.moe.routed_gate_up_proj": 40.666,
"l3.moe.routed_down_proj": 41.591
},
"w8a8": {
"l0.gdn.in_proj_qkv": 38.265,
"l0.gdn.in_proj_z": 41.512,
"l0.gdn.in_proj_b": 43.479,
"l0.gdn.in_proj_a": 37.759,
"l0.gdn.out_proj": 30.271,
"l3.attn.q_proj": 43.259,
"l3.attn.k_proj": 35.144,
"l3.attn.v_proj": 33.466,
"l3.attn.o_proj": 30.736,
"l3.attn.indexer_qk_proj": 37.489,
"l0.moe.router": 50.12,
"l0.moe.shared_gate_proj": 40.888,
"l0.moe.shared_up_proj": 40.905,
"l0.moe.shared_down_proj": 39.818,
"l0.moe.routed_gate_up_proj": 36.425,
"l0.moe.routed_down_proj": 29.095,
"l3.moe.router": 50.86,
"l3.moe.shared_gate_proj": 36.785,
"l3.moe.shared_up_proj": 33.925,
"l3.moe.shared_down_proj": 34.861,
"l3.moe.routed_gate_up_proj": 38.077,
"l3.moe.routed_down_proj": 32.547
},
"mxw": {
"l0.gdn.in_proj_qkv": 34.155,
"l0.gdn.in_proj_z": 36.133,
"l0.gdn.in_proj_b": 34.962,
"l0.gdn.in_proj_a": 35.631,
"l0.gdn.out_proj": 31.706,
"l3.attn.q_proj": 39.606,
"l3.attn.k_proj": 31.95,
"l3.attn.v_proj": 32.048,
"l3.attn.o_proj": 28.287,
"l3.attn.indexer_qk_proj": 33.901,
"l0.moe.router": 43.36,
"l0.moe.shared_gate_proj": 36.953,
"l0.moe.shared_up_proj": 37.914,
"l0.moe.shared_down_proj": 36.227,
"l0.moe.routed_gate_up_proj": 31.424,
"l0.moe.routed_down_proj": 31.096,
"l3.moe.router": 44.889,
"l3.moe.shared_gate_proj": 33.745,
"l3.moe.shared_up_proj": 30.224,
"l3.moe.shared_down_proj": 30.404,
"l3.moe.routed_gate_up_proj": 31.962,
"l3.moe.routed_down_proj": 30.474
},
"mxwa": {
"l0.gdn.in_proj_qkv": 30.036,
"l0.gdn.in_proj_z": 31.566,
"l0.gdn.in_proj_b": 30.623,
"l0.gdn.in_proj_a": 30.33,
"l0.gdn.out_proj": 28.081,
"l3.attn.q_proj": 36.42,
"l3.attn.k_proj": 29.431,
"l3.attn.v_proj": 29.425,
"l3.attn.o_proj": 25.209,
"l3.attn.indexer_qk_proj": 30.85,
"l0.moe.router": 39.255,
"l0.moe.shared_gate_proj": 33.091,
"l0.moe.shared_up_proj": 33.785,
"l0.moe.shared_down_proj": 33.192,
"l0.moe.routed_gate_up_proj": 27.973,
"l0.moe.routed_down_proj": 25.913,
"l3.moe.router": 41.175,
"l3.moe.shared_gate_proj": 30.686,
"l3.moe.shared_up_proj": 27.215,
"l3.moe.shared_down_proj": 27.338,
"l3.moe.routed_gate_up_proj": 28.929,
"l3.moe.routed_down_proj": 26.918
},
"mixed": {
"l0.gdn.in_proj_qkv": 30.036,
"l0.gdn.in_proj_z": 31.566,
"l0.gdn.in_proj_b": 30.623,
"l0.gdn.in_proj_a": 30.33,
"l0.gdn.out_proj": 28.081,
"l3.attn.q_proj": 36.42,
"l3.attn.k_proj": 29.431,
"l3.attn.v_proj": 29.425,
"l3.attn.o_proj": 25.209,
"l3.attn.indexer_qk_proj": 999.0,
"l0.moe.router": 55.704,
"l0.moe.shared_gate_proj": 33.091,
"l0.moe.shared_up_proj": 33.785,
"l0.moe.shared_down_proj": 33.192,
"l0.moe.routed_gate_up_proj": 27.973,
"l0.moe.routed_down_proj": 25.913,
"l3.moe.router": 55.509,
"l3.moe.shared_gate_proj": 30.686,
"l3.moe.shared_up_proj": 27.215,
"l3.moe.shared_down_proj": 27.338,
"l3.moe.routed_gate_up_proj": 28.929,
"l3.moe.routed_down_proj": 26.918
}
}
VARIANT_MEASURED = {
"ref": {
"kl": 0.0,
"ppl": 14.2341,
"top1": 1.0
},
"w8": {
"kl": 0.011389,
"ppl": 14.31,
"top1": 0.9688
},
"w8a8": {
"kl": 0.027709,
"ppl": 14.2957,
"top1": 0.875
},
"mxw": {
"kl": 0.030113,
"ppl": 14.2742,
"top1": 0.9062
},
"mxwa": {
"kl": 0.036746,
"ppl": 14.3144,
"top1": 0.875
},
"mixed": {
"kl": 0.031102,
"ppl": 14.2987,
"top1": 0.8438
}
}
STATE_RTN_DB = [55.26, 55.36, 8.13, 39.66, 52.28, 52.94, 54.53, 53.77, 12.4, 55.58, 55.1, 11.23, 43.73, 17.41, 53.68, 56.05, 12.97, 55.08, 51.52, 46.0, 54.59, 53.28, 54.69, 55.24, 8.09, 20.82, 55.14, 53.35, 54.19, 55.29, 51.43, 55.69]
STATE_SR_DB = [53.46, 52.72, 24.98, 40.32, 49.04, 50.03, 50.52, 50.92, 21.72, 52.56, 52.44, 22.34, 42.11, 25.02, 51.18, 53.37, 25.81, 52.64, 49.58, 44.58, 51.86, 50.4, 52.46, 51.04, 25.65, 31.07, 52.23, 49.94, 50.34, 52.9, 45.98, 52.56]
ALPHA_MEAN = [0.3409414, 0.0, 0.9997119, 0.9824566, 0.6745829, 0.6354353, 0.4304053, 0.4555599, 0.9999999, 0.0, 0.0, 0.9999369, 0.9677131, 0.9999939, 0.7206096, 0.7224778, 0.9991597, 0.0, 0.2459418, 0.9348577, 0.4626404, 0.7347556, 0.6141516, 0.5658703, 0.9995445, 0.9974606, 0.3810245, 0.5325224, 0.5209017, 0.017375, 0.7969458, 0.0879042]

UNVERIFIED_FORMATS = {'int6', 'int4', 'bf16_dither', 'state_int6', 'state_int4'}
BYTES = {'bf16': 2.0, 'int8': 1.0, 'mxfp8': 1.0 + 1.0 / 32, 'int6': 0.75, 'int4': 0.5}
HBM_PJ_PER_BYTE = 33.2          # redesign HBM energy per byte (dossier); state uses the engine's 21.19 inside its per-element cost
ACC_BF16_DB = 27.0              # measured bf16-accumulator op SQNR, 22-33 dB (RESULTS.md B2), midpoint
ACC_BF16_SAVE_PJ_PER_MAC = 0.05 # hand: 32 -> 16-bit accumulator adder and register per MAC

# op instance -> (K, N, layers it stands for, active copies per layer)
SHAPES = {
    'l0.gdn.in_proj_qkv': (2048, 8192, 30, 1), 'l0.gdn.in_proj_z': (2048, 4096, 30, 1), 'l0.gdn.in_proj_a': (2048, 32, 30, 1),
    'l0.gdn.in_proj_b': (2048, 32, 30, 1), 'l0.gdn.out_proj': (4096, 2048, 30, 1),
    'l3.attn.q_proj': (2048, 8192, 10, 1), 'l3.attn.k_proj': (2048, 512, 10, 1), 'l3.attn.v_proj': (2048, 512, 10, 1),
    'l3.attn.o_proj': (4096, 2048, 10, 1), 'l3.attn.indexer_qk_proj': (2048, 640, 10, 1),
}
for L in ('l0', 'l3'):
    SHAPES.update({f'{L}.moe.router': (2048, 256, 20, 1), f'{L}.moe.shared_gate_proj': (2048, 512, 20, 1),
                   f'{L}.moe.shared_up_proj': (2048, 512, 20, 1), f'{L}.moe.shared_down_proj': (512, 2048, 20, 1),
                   f'{L}.moe.routed_gate_up_proj': (2048, 1024, 20, 8), f'{L}.moe.routed_down_proj': (512, 2048, 20, 8)})

STATE = dict(layers=30, heads=32, elements_per_head=128 * 128,
             # per element per token: (bytes read+write, energy pJ incl. tile and HBM) from numerics/hw_state_schemes.json
             fp32=(8.0, 76.7 * 5 / 4 + 0.15 + 8.0 * 21.19), bf16_rtn=(4.0, 161.5), bf16_dither=(4.0, 163.6),
             state_int6=(1.5 + 4 / 128, 118.9 + (1.5 + 4 / 128) * 21.19), state_int4=(1.0 + 4 / 128, 118.9 + (1.0 + 4 / 128) * 21.19))
STATE_CREST_DB = 12.0           # 20 log10(crest ~4) of a state row against its per-row INT scale (hand, unverified)


def _nsr(db):
    return 10.0 ** (-db / 10.0)


def op_noise(op, wfmt, afmt, acc='wide'):
    """Noise-to-signal power at one op's output for (weight format, activation format, accumulator)."""
    s = OP_SQNR_DB
    nw = {'bf16': 0.0, 'int8': _nsr(s['w8'][op]), 'mxfp8': _nsr(s['mxw'][op])}
    nw['int6'] = nw['int8'] * 2 ** 4; nw['int4'] = nw['int8'] * 2 ** 8
    na = {'bf16': 0.0, 'int8': max(_nsr(s['w8a8'][op]) - _nsr(s['w8'][op]), 0.0),
          'mxfp8': max(_nsr(s['mxwa'][op]) - _nsr(s['mxw'][op]), 0.0)}
    return nw[wfmt] + na[afmt] + (_nsr(ACC_BF16_DB) if acc == 'bf16' else 0.0)


def op_cost(op, wfmt, afmt, acc='wide', objective='bytes'):
    K, N, layers, copies = SHAPES[op]
    b = layers * copies * (K * N * BYTES[wfmt] + K * BYTES[afmt])
    if objective == 'bytes':
        return b
    e = b * HBM_PJ_PER_BYTE
    if acc == 'bf16':
        e -= layers * copies * K * N * ACC_BF16_SAVE_PJ_PER_MAC
    return e


def head_noise(h, scheme):
    rtn, sr = STATE_RTN_DB[h], STATE_SR_DB[h]
    db = {'fp32': 120.0, 'bf16_rtn': rtn, 'bf16_dither': sr,
          'state_int6': sr + 6.02 * (5 - 7) - STATE_CREST_DB, 'state_int4': sr + 6.02 * (3 - 7) - STATE_CREST_DB}[scheme]
    return _nsr(db) / STATE['heads']                    # one head's share of its layer's readout


def rtn_freezes(h, m=7):
    """Published rule (Lost in Rounding arXiv 2611.12127 Sec. 2; Forgetting to Forget): RTN halts the decay when
    1 - alpha < 2^-(m+1). The noise sum cannot price a halted decay (the error is a bias that does not decay), so such
    heads are not offered bf16 RTN at all: a hard constraint, not a noise cost."""
    return 1.0 - ALPHA_MEAN[h] < 2.0 ** -(m + 1)


def head_cost(scheme, objective='bytes'):
    by, e = STATE[scheme]
    n = STATE['layers'] * STATE['elements_per_head']
    return n * (by if objective == 'bytes' else e)


WEIGHT_FMTS = ('bf16', 'int8', 'mxfp8', 'int6', 'int4')
ACT_FMTS = ('bf16', 'int8', 'mxfp8')
STATE_SCHEMES = ('fp32', 'bf16_rtn', 'bf16_dither', 'state_int6', 'state_int4')


def items(objective='bytes', allow_unverified=True, ops=None, heads=None, allow_failing=False):
    """Every decision item with its option list [(noise, cost, label)]."""
    out = {}
    for op in (ops or SHAPES):
        opts = []
        # a bf16 accumulator fails the static float-accumulation rule (22-33 dB measured, numerics_rules.float_accum_check
        # at 60 dB), so it is a hard constraint unless allow_failing (kept to show what the noise sum alone would do)
        for w, a, acc in itertools.product(WEIGHT_FMTS, ACT_FMTS, ('wide', 'bf16') if allow_failing else ('wide',)):
            if not allow_unverified and w in UNVERIFIED_FORMATS:
                continue
            opts.append((op_noise(op, w, a, acc), op_cost(op, w, a, acc, objective), f'{w}/{a}/{acc}'))
        out[op] = opts
    for h in (range(STATE['heads']) if heads is None else heads):
        out[f'state.h{h}'] = [(head_noise(h, s), head_cost(s, objective), s) for s in STATE_SCHEMES
                              if (allow_unverified or s not in UNVERIFIED_FORMATS)
                              and (allow_failing or not (s == 'bf16_rtn' and rtn_freezes(h)))]
    return out


def _hull(opts):
    """Lower-left convex hull of (noise, cost): the Pareto options whose marginal savings per noise decrease."""
    pts = sorted(set(opts), key=lambda o: (o[0], o[1]))
    pareto = []
    for p in pts:
        if not pareto or p[1] < pareto[-1][1] - 1e-12:
            pareto.append(p)
    hull = []
    for p in pareto:
        while len(hull) >= 2:
            (n1, c1, _), (n2, c2, _) = hull[-2], hull[-1]
            if (c2 - c1) * (p[0] - n1) >= (p[1] - c1) * (n2 - n1):      # middle point above the chord: drop it
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def allocate(budget, objective='bytes', allow_unverified=True, its=None, allow_failing=False):
    """Marginal greedy on the convex hulls: take hull steps in order of cost saved per unit of added noise while the
    total noise stays within budget. Returns (choice per item, total noise, total cost)."""
    its = its or items(objective, allow_unverified, allow_failing=allow_failing)
    hulls = {k: _hull(v) for k, v in its.items()}
    pos = {k: 0 for k in hulls}
    noise = sum(h[0][0] for h in hulls.values()); cost = sum(h[0][1] for h in hulls.values())
    steps = []
    for k, h in hulls.items():
        for i in range(1, len(h)):
            dn = h[i][0] - h[i - 1][0]; dc = h[i - 1][1] - h[i][1]
            steps.append((dc / max(dn, 1e-300), k, i, dn, dc))
    steps.sort(key=lambda s: -s[0])
    for slope, k, i, dn, dc in steps:
        if pos[k] == i - 1 and noise + dn <= budget:
            pos[k] = i; noise += dn; cost -= dc
    choice = {k: hulls[k][pos[k]][2] for k in hulls}
    return choice, noise, cost


def exhaustive(budget, its):
    best = None
    keys = list(its)
    for combo in itertools.product(*[its[k] for k in keys]):
        n = sum(o[0] for o in combo); c = sum(o[1] for o in combo)
        if n <= budget and (best is None or c < best[2]):
            best = ({k: o[2] for k, o in zip(keys, combo)}, n, c)
    return best


def variant_noise(variant):
    """Total noise of a measured variant under this model (sum of its 22 op NSRs; fp32 state)."""
    return sum(_nsr(v) for v in OP_SQNR_DB[variant].values())


def calibrate():
    """KL = c * N^p, least squares in log-log over the five measured quantized variants."""
    xs, ys = [], []
    for v in ('w8', 'w8a8', 'mxw', 'mxwa', 'mixed'):
        xs.append(math.log10(variant_noise(v))); ys.append(math.log10(VARIANT_MEASURED[v]['kl']))
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    p = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    c = 10 ** (my - p * mx)
    res = [y - (math.log10(c) + p * x) for x, y in zip(xs, ys)]
    sd = math.sqrt(sum(r * r for r in res) / (n - 2))
    return dict(c=c, p=p, log10_residual_sd=sd, factor_1sd=10 ** sd, points=n)


def baseline(objective='bytes'):
    """All-int8 weights and activations, int32 accumulators, fp32 state."""
    noise = sum(op_noise(op, 'int8', 'int8') for op in SHAPES) + sum(head_noise(h, 'fp32') for h in range(STATE['heads']))
    cost = sum(op_cost(op, 'int8', 'int8', 'wide', objective) for op in SHAPES) + STATE['heads'] * head_cost('fp32', objective)
    return noise, cost


def report(budgets=None, objective='bytes'):
    cal = calibrate()
    budgets = budgets or {v: variant_noise(v) for v in ('w8', 'w8a8', 'mxwa')}
    bn, bc = baseline(objective)
    out = dict(calibration=cal, baseline=dict(noise=bn, cost=bc), runs={})
    for name, B in budgets.items():
        ch, n, c = allocate(B, objective)
        out['runs'][name] = dict(budget=B, noise=n, cost=c, saved_vs_baseline=bc - c, saved_pct=100 * (bc - c) / bc,
                                 predicted_kl=cal['c'] * n ** cal['p'], choice=ch,
                                 unverified=sorted(k for k, v in ch.items() if any(u in v for u in UNVERIFIED_FORMATS)))
    return out
