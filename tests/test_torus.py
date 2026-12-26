"""Torus and mesh scale-up domains (vlsr/torus.py): routes walked link by link, ASTRA-sim, and published measurements."""
import json
import math
import sys
from pathlib import Path

import pytest

from vlsr import rack, torus

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "repro"))


@pytest.mark.parametrize("dims", [(4, 4), (2, 6), (3, 5), (8, 8), (4, 4, 4), (2, 3, 4)])
@pytest.mark.parametrize("wrap", [True, False])
def test_busiest_link_and_hops_against_walked_routes(dims, wrap):
    loads, chips = torus.link_loads(dims, wrap), math.prod(dims)
    assert max(loads.values()) == pytest.approx(torus.busiest_link(dims, wrap))
    assert sum(loads.values()) / (chips * (chips - 1)) == pytest.approx(torus.mean_hops(dims, wrap))
    if wrap:                                                        # a symmetric torus loads each axis evenly, so nothing is hidden by the mean
        for axis in range(len(dims)):
            same = [v for (_, a, _), v in loads.items() if a == axis]
            assert max(same) == pytest.approx(min(same))


def test_rings_against_stored_astrasim_runs():
    """ASTRA-sim sends one way round one axis after another. Told to do the same, ours gives its times: every torus run stored for our links."""
    from vlsr.backends import astrasim
    sweep = json.loads((astrasim.DATA_DIR / "collectives_sweep.json").read_text())
    at, seen = {name: i for i, name in enumerate(sweep["runs"]["columns"])}, 0
    for row in sweep["runs"]["rows"]:
        kind, op = row[at["topology"]], row[at["op"]]
        if not str(kind).startswith("torus") or op == "all_to_all":
            continue
        point = sweep["param_points"][row[at["point"]]]
        ours = torus.collective(op, row[at["bytes"]], row[at["dims"]], point["bandwidth_bytes_per_s"], point["latency_s"], schedule="axes", directions=1)
        assert ours["latency_s"] + ours["bandwidth_s"] == pytest.approx(row[at["astrasim_s"]], rel=1e-4)
        seen += 1
    assert seen > 1500


def test_all_axes_at_once_keeps_every_link_busy():
    for dims in ((8, 8), (4, 4, 4)):
        out, chips = torus.collective("all_gather", 1.0, dims, 1.0, 0.0), math.prod(dims)
        assert out["bandwidth_s"] == pytest.approx((chips - 1) / chips / (2 * len(dims)))          # V / (W x axes), the scaling book's rule
        assert out["bandwidth_s"] < torus.collective("all_gather", 1.0, dims, 1.0, 0.0, schedule="axes")["bandwidth_s"]
    assert torus.collective("all_gather", 1.0, (4, 4), 1.0, 0.0, wrap=False)["bandwidth_s"] == pytest.approx(15 / 16 / 2)


def test_measurements_are_slower_than_the_model_and_by_how_much():
    """No software and no protocol overhead is modelled, so ours is the faster in every row."""
    from torus_rack import checks
    found = {what: ours / seen if unit == "us" else seen / ours for what, ours, seen, unit in checks()}
    assert all(share < 1 for share in found.values())
    assert found["TPU v5e all-gather, 34 MB, 4-chip mesh axis"] == pytest.approx(0.83, abs=0.01)
    assert found["TPU v4 all-to-all 4x4x8"] == pytest.approx(0.80, abs=0.01) and found["TPU v4 all-to-all 4x8x8"] == pytest.approx(0.79, abs=0.01)
    assert found["Trainium2 all-to-all, 16 chips"] < 0.4


def test_names_and_levels():
    assert torus.parse("nvl72") is None and rack.TOPOLOGIES == ("nv4_a100", "dgx_h100_nvswitch", "nvl72")
    assert torus.parse("torus2d", 72)["dims"] == (8, 9)
    for bad in ("torus2d:8x8x8", "torus3d:4x4x4@v5e", "torus3d:4x4x6+ocs", "torus2d:8x8@v9"):
        with pytest.raises(ValueError):
            torus.parse(bad)
    with pytest.raises(ValueError, match="is 64 chips, not 72"):
        rack.levels("torus2d:8x8", 72)
    switched, flat, cube, ocs = (rack.levels(t, 64)[0] for t in ("nvl72", "torus2d:8x8", "torus3d:4x4x4", "torus3d:4x4x4+ocs"))
    assert flat.bytes_per_s == cube.bytes_per_s == switched.bytes_per_s == 900e9
    assert flat.idle_bits_per_s == cube.idle_bits_per_s == pytest.approx(switched.idle_bits_per_s)      # the same lanes on each chip
    assert flat.switches == cube.switches == 0 and ocs.switches * ocs.switch_w == pytest.approx(81)      # 48 of 108 W for 64 cubes
    assert ocs.link_pj_per_bit > cube.link_pj_per_bit
    assert rack.levels("torus2d:16x16@v5e", 256)[0].bytes_per_s == 180e9
    assert rack.levels("mesh2d:4x4", 16)[0].idle_bits_per_s == pytest.approx(0.75 * rack.levels("torus2d:4x4", 16)[0].idle_bits_per_s)


def test_switched_rack_is_a_little_faster_and_the_torus_takes_far_less_energy():
    from torus_rack import answer
    rows = {(r["port"], r["rack"]): r for r in answer()}
    for port in (1.0, 0.125):
        switched, published = (rows[port, name] for name in ("switched, 41 switches for 72 (derived)", "switched, 18 (published)"))
        for name in ("torus 8x8", "torus 4x4x4, copper", "torus 4x4x4, optical switches"):
            torus_row = rows[port, name]
            assert 0.96 < torus_row["tokens_per_s"] / switched["tokens_per_s"] < 1
            assert torus_row["j_per_token"] < published["j_per_token"] < switched["j_per_token"]
    # 0.0814 until the stored chip steps were made again by one engine: 305.6 tokens/s and 186.8 mJ a token, was 313.5 and 180.2
    assert rows[1.0, "torus 8x8"]["j_per_token"] == pytest.approx(0.0825, abs=2e-4)


def test_the_documented_command_takes_a_torus(monkeypatch):
    """`vlsr rack --topology torus3d:4x4x4` goes through two parsers; the first one used to refuse every torus."""
    from vlsr import cli, rack
    asked = {}
    monkeypatch.setattr(rack, "sweep", lambda *a, **k: asked.update(k) or [])
    base = ["rack", "qwen3_8b", "examples/chips/nw45_vlsr_realistic.yaml", "--gpus", "1,64", "--topology"]
    assert cli.main([*base, "torus3d:4x4x4"]) in (0, None)
    assert asked["topology"] == "torus3d:4x4x4"
    with pytest.raises(SystemExit):
        cli.main([*base, "torus9d:2"])
