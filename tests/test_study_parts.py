"""What vlsr.study rests on: knobs write the chip files the studies were made with, and a part put back where it came from changes nothing."""
import sys

import pytest
import yaml

import vlsr
from vlsr import knobs

sys.path.insert(0, str(vlsr.ROOT / "repro/fixed_area"))
CHIP, MODEL = "nw45_vlsr_realistic", "qwen4_35b_a3b"
# Our own 4 KiB macro as this chip has it, in the form somebody else's is given in.
OURS = {"name": "ours", "capacity": "4KiB", "ports": 1, "area_mm2": 0.04786007325, "read_pj": 16.901760938060452, "write_pj": 18.330392773997954, "access_ns": 1.1103844299632541, "leakage_w": 0.0003615686589075442,
        "source": "vlsr/backends/openram.py", "kind": "simulation"}


@pytest.fixture(scope="module")
def base():
    return vlsr.study(CHIP, MODEL)


@pytest.mark.parametrize("changes, design", [
    ({"local_sram.ports": 512}, dict(ports=512)),
    ({"local_sram.ports": 512, "array.load_rows": 16, "lanes": 2560, "shared_sram.size": "2MiB"}, dict(ports=512, load=16, vector=20, shared=2)),
    ({"arrays": 4, "array.rows": 128, "array.load_rows": 16}, dict(rows=128, arrays=4, load=16)),
    ({"arrays": 11, "shared_sram.size": "2MiB", "local_sram.ports": 512}, dict(arrays=11, shared=2, ports=512, regions=11))])
def test_knobs_write_the_chip_files_of_the_fixed_area_study(base, changes, design):
    import study as fixed_area
    plain = lambda s: {**s, "chip": "", "overrides": {k: knobs.parse_size(v, k) if k.endswith("size") else v for k, v in s.get("overrides", {}).items()}}
    assert plain(base.change(chip=changes).chip) == plain(fixed_area.design(**design))


def test_the_checkpoints_own_layers_are_the_default(base):
    assert knobs._spread(40, 10) == base.model["text_config"]["layer_types"]
    assert base.change(model={"layers.recurrent": 30}).model == base.model


def test_every_knob_reads_back_what_was_set(base):
    for name, value in base.start.items():
        knob = knobs.find(name)
        if knob.where in ("chip", "model"):
            again = base.change(**{knob.where: {name: value}})
            assert again.values()[name] == value, name


def test_our_own_macro_brought_back_changes_nothing(base):
    a, b = base.run(), base.replace("sram", OURS).run()
    assert (b.tokens_per_s, b.watts) == pytest.approx((a.tokens_per_s, a.watts), rel=1e-12) and b.used_mm2 == pytest.approx(a.used_mm2, rel=1e-9)


def test_two_ports_are_twice_the_macros(base):
    two = base.replace("sram", {**OURS, "ports": 2}).run()
    assert two.tokens_per_s == pytest.approx(base.change(chip={"local_sram.ports": 512}).run().tokens_per_s, rel=1e-12)


def test_a_slow_macro_waits_and_one_that_is_too_slow_for_the_clock_halves_the_ports(base):
    waits = base.replace("sram", {**OURS, "access_ns": 4.0, "cycle_ns": 1.0}).run().tokens_per_s       # 7.7 ns at the slow corner: two clocks of 6.0
    halves = base.replace("sram", {**OURS, "access_ns": 4.0}).run().tokens_per_s
    assert halves < waits <= base.run().tokens_per_s


def test_numbers_in_another_unit_are_refused(base):
    with pytest.raises(ValueError, match="another unit"):
        base.replace("sram", {**OURS, "area_mm2": 47860})
    with pytest.raises(ValueError, match="another unit"):
        base.replace("sram", {**OURS, "leakage_w": 361})


def test_an_edited_folder_is_refused_by_name(base, tmp_path):
    folder = base.save(tmp_path / "s")
    text = (folder / "chip.yaml").read_text()
    assert yaml.safe_load(text) == base.chip
    (folder / "chip.yaml").write_text(text.replace("stacks: 2", "stacks: 3"))
    with pytest.raises(vlsr.StudyError, match="chip.yaml"):
        vlsr.open_study(folder)
