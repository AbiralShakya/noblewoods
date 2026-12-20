"""(Copy of ~/noblewoods-report/numerics/rules.py, Dec 17 2026; the simulator does not depend on the report.)
Static numerics rules for the die's datapath, as plain functions the simulator can call.
Each returns (ok: bool, margin, detail). Margins: bits for widths, dB for SNRs. Derivations and checks: RESULTS.md (B1-B6).

State-precision rules implement PUBLISHED thresholds; our layer-0 measurement is only a check of them:
  * RTN freeze of decay: "RTN freezes decay completely for r <~ u" with r = 1 - alpha, u = 2^-(m+1) (bf16: 2^-9):
    "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", arXiv 2611.12127, Sec. 2;
    proved exactly for fixed-gate pure decay in "Forgetting to Forget: How Rounding Bias Alters Memory in Gated
    DeltaNet" (ICLR 2027 submission, OpenReview); Khilar, "Low-Discrepancy Dither for Quantized Recurrent State
    Caches", arXiv 2609.39185, Sec. 3 Lemma 1.
  * Stochastic-rounding noise gain sigma^2 / (1 - a^2) (stationary variance): Khilar arXiv 2609.39185 App. A; the
    decay suppression of earlier rounding steps: Nazari et al. (LoReS) arXiv 2611.01864 Sec. 4.2 Prop. 2.
  * Decay-ranked mixed precision (slowest half promoted INT4 -> INT6): LoReS Sec. 4.2; decay-aware channel selection
    FP16/INT8 under a budget: DAMP arXiv 2608.27513.
"""
import math


# ---------------- B1. integer accumulators
def int_accum_bits_exact(b_w=8, b_x=8, K=2048):
    """Signed bits for an exact int dot product of length K with symmetric b-bit operands (|q| <= 2^(b-1) - 1)."""
    return (b_w - 1) + (b_x - 1) + math.ceil(math.log2(K)) + 1


def int_accum_check(acc_bits, b_w=8, b_x=8, K=2048, measured_peak=None):
    """ok if the accumulator can never overflow (worst case), or, if measured_peak is given, if the data fits.
    margin: spare bits."""
    need_exact = int_accum_bits_exact(b_w, b_x, K)
    need_data = None if measured_peak is None else math.ceil(math.log2(measured_peak + 1)) + 1
    need = need_exact if measured_peak is None else need_data
    return acc_bits >= need, acc_bits - need, dict(exact_bits=need_exact, data_bits=need_data)


# ---------------- B2. float accumulation
def float_accum_snr_db(K, m_acc, cancellation_db=6.0):
    """Sequential accumulation of K terms in a float with m_acc mantissa bits (bf16 7, fp32 23). Random-walk error
    sqrt(K/3) * 2^-(m+1) relative to the partial-sum scale; cancellation_db for the final sum being smaller than the
    partials (measured: the estimate is ~6 dB pessimistic, so the default adds it back)."""
    rel = math.sqrt(K / 3.0) * 2.0 ** -(m_acc + 1)
    return -20 * math.log10(rel) + cancellation_db


def float_accum_check(K, m_acc, target_db=60.0):
    snr = float_accum_snr_db(K, m_acc)
    return snr >= target_db, snr - target_db, dict(snr_db=snr, worst_case_rel=K * 2.0 ** -(m_acc + 1))


# ---------------- B3. recurrent state word width (published thresholds; see module docstring)
def rtn_freezes(alpha, m):
    """True if round-to-nearest with m mantissa bits halts the decay: 1 - alpha < 2^-(m+1) freezes every value;
    1 - alpha < 2^-m freezes the values in the upper half of each binade."""
    r = 1.0 - alpha
    return dict(all_values=r < 2.0 ** -(m + 1), some_values=r < 2.0 ** -m)


def sr_state_snr_db(m, alpha, n):
    """Stochastic rounding: SNR = 10 log10(12 * 2^(2m) / min(n, 1/(1 - alpha^2)))."""
    L = min(n, 1.0 / max(1.0 - alpha * alpha, 1e-300))
    return 10 * math.log10(12 * 2.0 ** (2 * m) / L)


def state_bits_needed(alpha, n, target_db=40.0, rounding='sr'):
    """Mantissa bits for a target state SNR at context n. 'sr': the SR noise law. 'rtn': SR law and the freeze threshold
    (RTN's error is biased, so the SR law is optimistic for it; the floor is the published freeze threshold)."""
    L = min(n, 1.0 / max(1.0 - alpha * alpha, 1e-300))
    m = math.ceil((target_db * math.log2(10) / 10 + math.log2(L) - math.log2(12)) / 2)
    if rounding == 'rtn' and alpha < 1.0 and (1.0 - alpha) >= 2.0 ** -23:
        # 2^-(m+1) < 1 - alpha  =>  m >= -log2(1 - alpha). Decays at fp32's own resolution (1 - alpha < 2^-23) are
        # frozen in the fp32 reference too, so they set no extra requirement (head 8 of Qwen4 layer 0).
        m = max(m, math.ceil(-math.log2(1.0 - alpha)))
    return m


def state_check(m, alpha, n, target_db=40.0, rounding='sr'):
    need = state_bits_needed(alpha, n, target_db, rounding)
    return m >= need, m - need, dict(bits_needed=need, rtn_freeze=rtn_freezes(alpha, m), sr_snr_db=sr_state_snr_db(m, alpha, n))


def lores_assignment(alphas, hi_bits=6, lo_bits=4):
    """LoReS-style decay-ranked mixed precision (arXiv 2611.01864 Sec. 4.2): the slowest-decaying half of the heads
    gets hi_bits, the rest lo_bits. alphas: per-head average decay. Returns per-head bit widths."""
    order = sorted(range(len(alphas)), key=lambda h: -alphas[h])
    slow = set(order[: len(alphas) // 2])
    return [hi_bits if h in slow else lo_bits for h in range(len(alphas))]


# ---------------- B4 / B5. quantization SQNR
def int_quant_sqnr_db(bits, crest):
    """Symmetric uniform quantizer with step max/(2^(b-1)-1): SQNR = 6.02 b + 4.77 - 20 log10(crest).
    Valid per tensor (measured within 0.6 dB); the op output SQNR must be measured (it differs by -1..+18 dB)."""
    return 6.02 * bits + 4.77 - 20 * math.log10(crest)


def int_quant_check(bits, crest, target_db=30.0):
    s = int_quant_sqnr_db(bits, crest)
    return s >= target_db, s - target_db, dict(sqnr_db=s)


def mx_sqnr_db(elem_mantissa_bits=3, inblock_range_octaves=8.0):
    """MXFP8-style block float: ~6.02 (m+1) + 4.77 + 1.3 dB, minus ~0.5 dB per octave of in-block range beyond 12
    (measured: 0-6 oct 30.2-30.7 dB, 12-16 oct 26-30 dB for E4M3)."""
    base = 6.02 * (elem_mantissa_bits + 1) + 4.77 + 1.3
    return base - max(0.0, inblock_range_octaves - 12.0) * 0.5


# ---------------- B6. propagation
def summed_nsr(op_sqnr_db):
    """Sum of per-op noise-to-signal powers. Orders decode KL across variants (measured r = 0.80, exact rank order);
    does not predict perplexity deltas below ~0.1 on one text. Returns (nsr, as dB, top contributors)."""
    terms = {k: 10 ** (-v / 10) for k, v in op_sqnr_db.items()}
    tot = sum(terms.values())
    top = sorted(terms.items(), key=lambda kv: -kv[1])[:4]
    return tot, -10 * math.log10(tot), top


if __name__ == '__main__':
    print('int32 for K=4096:', int_accum_check(32, K=4096))
    print('bf16 accumulator K=2048:', float_accum_check(2048, 7))
    for a in (0.5, 0.97, 0.998, 0.99994):
        print(f'alpha {a}: SR bits {state_bits_needed(a, 4096)}, RTN bits {state_bits_needed(a, 4096, rounding="rtn")}',
              'bf16 RTN check', state_check(7, a, 4096, rounding='rtn')[:2])


# ---------------- the interface noblewoods/levers_report.py assumes: check(tensor_class, fmt, info) -> (ok, why)
_MANTISSA = {'fp32': 23, 'tf32': 10, 'fp16': 10, 'bf16': 7, 'fp8_e4m3': 3, 'fp8_e5m2': 2, 'mxfp8': 3}
_INT_BITS = {'int32': 32, 'int24': 24, 'int20': 20, 'int16': 16, 'int8': 8, 'int6': 6, 'int4': 4}


def check(tensor_class, fmt, info=None):
    """Static check of one tensor class stored/accumulated in fmt. info may carry: K, measured_peak, alphas (per head),
    context, target_db, rounding ('rtn' | 'sr' | 'dither'), crest. Returns (ok, why)."""
    info = info or {}
    c = tensor_class
    if c in ('accumulator', 'matrix_accumulator'):
        K = info.get('K', 4096)
        if fmt in _INT_BITS:
            ok, margin, d = int_accum_check(_INT_BITS[fmt], 8, 8, K, info.get('measured_peak'))
            return ok, f"int accumulator {fmt} at K={K}: margin {margin} bits ({d})"
        if fmt in _MANTISSA:
            ok, margin, d = float_accum_check(K, _MANTISSA[fmt], info.get('target_db', 60.0))
            return ok, f"{fmt} accumulation of K={K}: {d['snr_db']:.1f} dB vs target {info.get('target_db', 60.0)} dB"
    if c == 'recurrent_state':
        alphas = info.get('alphas'); n = info.get('context', 4096); T = info.get('target_db', 40.0)
        rnd = info.get('rounding', 'rtn')
        if alphas is None:
            return False, 'no per-head decay given: cannot check (unverified)'
        widths = info.get('per_head_mantissa') or [_MANTISSA.get(fmt, 23)] * len(alphas)
        need = [state_bits_needed(a, n, T, 'rtn' if rnd == 'rtn' else 'sr') for a in alphas]
        bad = [h for h, (w, q) in enumerate(zip(widths, need)) if w < q]
        if bad:
            return False, f"{len(bad)} heads need more mantissa bits than {fmt} ({rnd}) at n={n}, {T} dB: " + \
                   ", ".join(f"h{h} needs {need[h]}" for h in bad)
        return True, f"all {len(alphas)} heads within width at n={n}, {T} dB ({rnd}); min margin {min(w - q for w, q in zip(widths, need))} bits"
    if c in ('weights', 'activations') and fmt in _INT_BITS:
        crest = info.get('crest', 8.0); T = info.get('target_db', 30.0)
        ok, margin, d = int_quant_check(_INT_BITS[fmt], crest, T)
        return ok, f"{fmt} with crest {crest}: {d['sqnr_db']:.1f} dB vs {T} dB (per tensor; op SQNR must be measured)"
    if c in ('weights', 'activations') and fmt == 'mxfp8':
        s = mx_sqnr_db(3, info.get('inblock_range_octaves', 8.0)); T = info.get('target_db', 28.0)
        return s >= T, f"mxfp8 ~{s:.1f} dB vs {T} dB"
    return False, f"no static rule for {c} in {fmt}"
