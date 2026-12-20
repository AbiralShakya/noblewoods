"""The numerics contract on the final design (no evaluation: pure rule checks on embedded measured facts)."""
from noblewoods import numerics_contract as C
from noblewoods import numerics_rules as R


def _design(**kw):
    d = dict(C.FINAL_DESIGN); d['formats'] = dict(C.FINAL_DESIGN['formats']); d.update(kw)
    return d


def test_bf16_state_tile_fails_for_slow_heads_at_4k():
    e = C.contract(_design(context=4096))['entries']['recurrent_state']
    assert e['status'] == 'fails static rules'
    for h in ('h2', 'h11', 'h13', 'h16', 'h24', 'h25'):     # the slow-decay heads of Qwen4 layer 0
        assert h in e['evidence']
    assert 'h0 ' not in e['evidence'] and 'h4 ' not in e['evidence']


def test_per_head_widths_pass_but_quality_unverified():
    widths = [R.state_bits_needed(a, 4096, 40.0, 'rtn') for a in C.MEASURED['layer0_alpha_mean']]
    widths = [max(7, w) for w in widths]
    e = C.contract(_design(per_head_mantissa=widths))['entries']['recurrent_state']
    assert e['status'] == 'passes static rules'
    assert 'unverified until reference hardware evaluation' in e['model_quality']


def test_published_dither_is_unverified_until_eval():
    for rnd in ('sr', 'weyl'):
        e = C.contract(_design(state_rounding=rnd))['entries']['recurrent_state']
        assert e['status'] == 'unverified'
        assert 'unverified until reference hardware evaluation' in e['model_quality']


def test_int8_arrays_int32_accumulator_pass_with_measured_margin():
    e = C.contract()['entries']['accumulator']
    assert e['status'] == 'passes static rules'
    assert 'margin 10 bits' in e['evidence']                  # 32 - 22 measured bits
    assert e['unspecified'].startswith('overflow behaviour: assumed saturate')


def test_bf16_accumulator_fails():
    ok, why = C.check('accumulator', 'bf16', {'K': 2048})
    assert not ok and 'dB' in why


def test_spec_gaps_reported_not_silently_passed():
    E = C.contract()['entries']
    assert 'assumed' in E['weights']['unspecified'] and 'assumed' in E['vector_lanes']['unspecified']


def test_levers_report_interface():
    ok, why = C.check('recurrent_state', 'fp32', {'context': 4096})
    assert ok and isinstance(why, str)
