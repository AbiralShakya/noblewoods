"""Number formats: the exact-sum bound against brute force, the opt-in guarantee, and hand-checkable consequences."""
import itertools
import json
import random
from pathlib import Path

import pytest

import vlsr.number_formats as nf
from vlsr.number_formats import Formats, sum_bits, widths

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "examples/chips/qwen4_35b_a3b_config.json"


def test_bound_is_exact_by_brute_force():
    for k, a, w in itertools.product((1, 2, 3, 4), (1, 3, 7), (1, 2, 7)):
        worst = max(abs(sum(c)) for c in itertools.combinations_with_replacement(
            [x * y for x in (-a, a) for y in (-w, w)], k))
        bits = sum_bits(k, a, w)
        assert worst == k * a * w <= 2 ** (bits - 1) - 1          # it always fits
        assert worst > 2 ** (bits - 2) - 1                        # and one bit fewer would overflow


@pytest.mark.parametrize("fmt,mesh,sram", [("int8", 21, 27), ("int4", 17, 23), ("mxfp4", 14, 32), ("nvfp4", 13, 32),
                                           ("mxfp8", 42, 32), ("fp8_e4m3", 43, 32)])
def test_hand_widths(fmt, mesh, sram):
    assert widths(fmt) == {"mesh": mesh, "sram": sram}


def test_two_kinds_of_register_wrap_only_below_the_bound():
    wrap = lambda x, b: (x + 2 ** (b - 1)) % 2 ** b - 2 ** (b - 1)
    rng = random.Random(0)
    bits = widths("int8")["mesh"]
    for _ in range(200):
        terms = [rng.choice((-127, 127)) * rng.choice((-127, 127)) for _ in range(64)]
        assert wrap(sum(terms), bits) == sum(terms)
    assert wrap(64 * 127 * 127, bits) == 64 * 127 * 127 != wrap(64 * 127 * 127, bits - 1)


def _state():
    import vlsr.logic as lg
    from vlsr import vector as vec
    from vlsr.chipspec import runner
    from vlsr.ir import FORMAT_BITS
    return (runner._design_scope, runner._mutate, lg.logic_profile, dict(FORMAT_BITS), dict(vec._DIRECT_CONVERSION),
            set(vec._FLOAT), vec.word_casts, vec.conversion)


def test_scope_puts_the_engine_back_even_after_an_error():
    before = _state()
    with pytest.raises(RuntimeError):
        with nf.scope(Formats(weights="nvfp4", activations="nvfp4")):
            raise RuntimeError
    assert _state() == before
    with nf.scope(Formats()):
        assert _state() == before                                 # the default touches nothing at all


def test_refusals():
    for bad in (dict(accumulator="int20"), dict(float_accumulator="bf16"), dict(weights="fp32"), dict(unpack="magic")):
        with pytest.raises(ValueError):
            Formats(**bad)


def test_every_choice_states_its_quality():
    assert set(nf.CHOICES) == set(nf.QUALITY)


def _chip():
    from vlsr.chipspec import compile_chip
    from vlsr.spec import load_yaml
    spec = load_yaml(REPO / "examples/chips/nw45_vlsr.yaml")
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    return compile_chip(spec)


def test_default_is_the_shipped_result_and_int4_halves_the_expert_read():
    chip = _chip()
    plain = chip.evaluate(str(MODEL), 1, 4096, keep_ops=True)
    int4 = nf.evaluate(chip, str(MODEL), 1, 4096, Formats(weights="int4"), keep_ops=True)
    default = nf.evaluate(chip, str(MODEL), 1, 4096)
    assert (default["tokens_per_s"], default["energy_j_per_token"]) == (plain["tokens_per_s"], plain["energy_j_per_token"])
    read = lambda r: next(o for o in r["ops"] if o["name"] == "L0.experts.select")["bytes_by_level"]["hbm"]
    assert read(int4) == pytest.approx(read(plain) / 2)


def test_blocks_are_the_routed_ones():
    b = json.loads(nf.BLOCKS.read_text())["blocks"]
    for name, r in b.items():
        assert r["gate_level_mismatches"] == 0 and r["setup_slack_ns"] > -5e-4 and r["hold_slack_ns"] > 0, name
    assert b["g21"]["area_um2"] < b["g27"]["area_um2"] < b["g32"]["area_um2"]


def test_the_command_takes_a_bundled_model_and_chip_by_name(monkeypatch, capsys):
    from pathlib import Path
    from vlsr import number_formats as nf
    seen = []
    monkeypatch.setattr(nf, "row", lambda name, chip, model, *rest: seen.append(model) or {})
    monkeypatch.setattr(nf, "render", lambda rows: "")
    assert nf.main(["qwen3_8b", "nw45_vlsr_realistic", "--choices", "baseline"]) == 0
    assert Path(str(seen[0])).exists()
