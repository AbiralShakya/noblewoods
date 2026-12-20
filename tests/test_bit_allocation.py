"""Bit allocation: acceptance checks (pure arithmetic on embedded measured numbers, no evaluation)."""
from noblewoods import bit_allocation as B

SLOW = (2, 8, 11, 13, 16, 24, 25)      # Qwen4 layer-0 heads with mean alpha > 0.99


def test_reproduces_measured_variant_ordering():
    vs = ('w8', 'w8a8', 'mxw', 'mixed', 'mxwa')
    by_noise = sorted(vs, key=B.variant_noise)
    by_kl = sorted(vs, key=lambda v: B.VARIANT_MEASURED[v]['kl'])
    assert by_noise == by_kl


def test_w8a8_budget_no_bf16_accumulator_no_rtn_on_slow_heads():
    for obj in ('bytes', 'energy'):
        ch, n, c = B.allocate(B.variant_noise('w8a8'), obj)
        assert n <= B.variant_noise('w8a8') + 1e-12
        assert not any(v.endswith('/bf16') for k, v in ch.items() if not k.startswith('state'))
        assert all(ch[f'state.h{h}'] != 'bf16_rtn' for h in SLOW)


def test_greedy_matches_exhaustive_on_small_case():
    its = B.items('bytes', ops=['l0.gdn.out_proj', 'l3.attn.o_proj'], heads=[2, 12, 25], allow_failing=True)
    # trim op options to keep the exhaustive product small
    its = {k: (v if k.startswith('state') else [o for o in v if o[2].endswith('/wide') and '/mxfp8' not in o[2]]) for k, v in its.items()}
    for budget in (1e-3, 3e-3, 1e-2, 3e-2):
        g = B.allocate(budget, 'bytes', its=its)
        e = B.exhaustive(budget, its)
        # the hull greedy is optimal up to one hull step on this small instance: within 2 % of the exhaustive cost
        assert g[2] <= e[2] * 1.02 + 1e-6
        assert g[1] <= budget + 1e-15


def test_savings_grow_with_budget_and_unverified_are_flagged():
    r = B.report()
    s = [r['runs'][k]['saved_vs_baseline'] for k in ('w8', 'w8a8', 'mxwa')]
    assert s[0] <= s[1] <= s[2]
    for run in r['runs'].values():
        for k in run['unverified']:
            assert any(u in run['choice'][k] for u in B.UNVERIFIED_FORMATS)


def test_verified_only_allocation_uses_no_int4_int6_or_dither():
    ch, n, c = B.allocate(B.variant_noise('w8a8'), 'bytes', allow_unverified=False)
    assert not any(u in v for v in ch.values() for u in ('int4', 'int6', 'dither'))


def test_noise_sum_alone_would_pick_failing_options():
    """Without the hard constraints the noise sum alone takes a bf16 accumulator or RTN on a slow head somewhere:
    the constraints, not the noise budget, are what keep them out (documented in BIT_ALLOCATION.md)."""
    picks = []
    for obj in ('bytes', 'energy'):
        for unv in (True, False):
            ch, n, c = B.allocate(B.variant_noise('mxwa'), obj, allow_unverified=unv, allow_failing=True)
            picks += [v for k, v in ch.items() if v.endswith('/bf16') or (k.startswith('state') and v == 'bf16_rtn'
                                                                          and B.rtn_freezes(int(k[7:])))]
    assert picks
