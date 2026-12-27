"""The interface of vlsr.study, written before it: what a researcher types, and what must come back. Every number is the engine's own for the same design."""
import json

import pytest

vlsr = pytest.importorskip("vlsr")
CHIP, MODEL = "nw45_vlsr_realistic", "qwen4_35b_a3b"
PORTS = {"local_sram.ports": 512}


@pytest.fixture(scope="module")
def base():
    return vlsr.study(CHIP, MODEL, users=16, context=4096, work="generate")


@pytest.fixture(scope="module")
def ports(base):
    return base.change(chip=PORTS)


def test_a_study_is_a_value(base, ports):
    """change() returns a new study and leaves the old one alone; the same words give the same study."""
    assert base.change(chip=PORTS) == ports and ports != base and base.changes == {}
    assert ports.changes == {"chip": PORTS}


def test_it_is_the_engine(base, ports):
    kept = json.loads((vlsr.ROOT / "bundles" / f"{CHIP}.{MODEL}.b16" / "bundle.json").read_text())
    told = {q["quantity"]: q["value"] for q in kept["quantities"]}
    assert base.run().tokens_per_s == pytest.approx(told["tokens_per_s"], rel=1e-9)
    assert ports.run().tokens_per_s == pytest.approx(365.6, abs=0.05)


def test_every_level_side_by_side(base, ports):
    rows = {r.id: r for r in ports.against(base)}
    assert (rows["tile.dense"].before, rows["tile.dense"].after) == (32, 16) and rows["tile.dense"].limit_before == "sum ports"
    assert rows["tile.expert"].before == rows["tile.expert"].after == 8 and rows["tile.expert"].limit_after == "weight loader"
    assert rows["layer.experts"].ratio == pytest.approx(1, abs=1e-3)
    assert rows["chip.tokens_per_s"].ratio == pytest.approx(1.196, abs=2e-3)
    assert all(r.kind in ("floor", "estimate", "simulation", "RTL", "layout", "measurement") for r in rows.values())
    assert {"scale.8", "scale.64"} <= rows.keys() and rows["scale.64"].kind == "estimate"


def test_a_study_of_many_chips_answers_for_all_of_them(base):
    """Before December 27 it gave the number of one chip and did not say so."""
    one, many = base.run(), base.change(scale={"chips": 64})
    all_ = many.run()
    assert (one.chips, one.split, one.kind) == (1, None, "simulation") and (all_.chips, all_.split, all_.kind) == (64, "ep", "estimate")
    assert all_.tokens_per_s == pytest.approx(12709, abs=1) and all_.watts > 30 * one.watts and all_.j_per_token > one.j_per_token
    rows = many.against(base)
    assert all_.network == "nvl72" and "on the network nvl72" in str(rows) and one.network is None
    assert rows.row("scale.changed").before == one.tokens_per_s and rows.row("scale.changed").after == all_.tokens_per_s
    split = base.change(scale={"split": "tp"}).against(base).row("scale.8")
    assert split.before != split.after and "->" in split.name


def test_a_split_that_cannot_be_made_says_why_and_what_would_do():
    small = vlsr.study("nvidia_h100_sxm", "qwen3_0p6b", users=1, context=512, work="forward")
    rows = small.against(small)
    assert "scale.64" not in [r.id for r in rows] and "No row for 64 chips" in str(rows) and '"split": "dp"' in str(rows)
    with pytest.raises(vlsr.StudyError, match="attention heads") as told:
        small.change(scale={"chips": 64}).run()
    assert told.value.fixes[0].run().tokens_per_s == pytest.approx(64 * small.run().tokens_per_s)


def test_why_names_operations_tensors_and_limits(base, ports):
    why = ports.why(base)
    assert why.moved and why.unmoved and "experts" in " ".join(o.name for o in why.unmoved)
    assert why.limits and all(x.before != x.after for x in why.limits)
    assert why.crossed == []                                            # more ports move no tensor to another memory


def test_a_tensor_that_crosses_is_named():
    """Attention's keys enter the shared SRAM when it grows: the answer says which tensor, how many bytes, and which operations stop reading HBM.
    Written first with 64 MiB, which this die cannot hold (1,409 of 840 mm2), from 16, where all keys of this small model already fit. So from 2 MiB to 16."""
    small = vlsr.study(CHIP, "smollm2_135m", users=1, context=512, work="generate").change(chip={"shared_sram.size": "2MiB"})
    more = small.change(chip={"shared_sram.size": "16MiB"})
    why = more.why(small)
    keys = next(c for c in why.crossed if c.tensor == "kv")
    assert (keys.before, keys.after) == ("hbm", "sram") and keys.bytes == pytest.approx(9.83e6, rel=1e-3) and why.off_chip
    with pytest.raises(vlsr.StudyError, match="1409.1 mm"):
        small.change(chip={"shared_sram.size": "64MiB"}).run()


def test_where_it_turns(base, ports):
    turn = ports.turns_at("users", base, between=(1, 64))
    assert turn.found in (True, False) and (turn.at is None) != turn.found and turn.checked_by == "engine"


def test_your_own_numbers_carry_their_source(base):
    mine = {"name": "two-port macro", "capacity": "4KiB", "ports": 2, "area_mm2": 0.06, "read_pj": 9.0, "write_pj": 10.0, "access_ns": 1.2, "leakage_w": 1e-4, "source": "invented for this test", "kind": "estimate"}
    new = base.replace("sram", mine)
    assert "invented for this test" in str(new.sources) and new.run().tokens_per_s > 0
    with pytest.raises(ValueError, match="access_ns"):
        base.replace("sram", {k: v for k, v in mine.items() if k != "access_ns"})      # asked for by name, never filled in
    with pytest.raises(ValueError, match="unit"):
        base.replace("sram", {**mine, "capacity": "4 furlongs"})


def test_a_model_is_changed_by_name(base):
    big = base.change(model={"recurrent.state": 256})
    assert big.run().tokens_per_s == pytest.approx(207.1, abs=0.1)
    assert base.change(model={"layers.recurrent": 0}).run().tokens_per_s == pytest.approx(266.2, abs=0.1)


def test_a_refusal_says_what_would_work(base):
    with pytest.raises(vlsr.StudyError) as refused:
        base.change(chip={"arrays": 30}).run()
    assert refused.value.fixes and refused.value.fixes[0].run().tokens_per_s > 0


def test_an_unknown_name_is_refused_with_near_ones(base):
    with pytest.raises(vlsr.StudyError, match="local_sram.ports"):
        base.change(chip={"local_sram.port": 512})


def test_saved_and_run_again(tmp_path, ports):
    ports.save(tmp_path / "mine")
    again = vlsr.open_study(tmp_path / "mine")
    assert again == ports and again.run().tokens_per_s == ports.run().tokens_per_s


def test_a_study_can_name_the_network_between_its_chips(base):
    """Every chip gets the same network unless told otherwise."""
    from vlsr.study import _network
    told = base.change(scale={"network": "dgx_h100_nvswitch"})
    assert (_network(base), _network(told)) == ("nvl72", "dgx_h100_nvswitch") and told != base
    with pytest.raises(ValueError, match="network"):
        base.change(scale={"network": "a wire"})
