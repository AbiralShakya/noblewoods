"""compute: {arrays: {in_use: best}}: a step may leave arrays idle, so more arrays never make a chip slower."""
from dataclasses import replace

import pytest

from vlsr.chipspec import arrays_in_use, compile_chip

SPEC = {"chip": "t", "base": "design:interposer_25d", "compute": {"arrays": {"count": 8, "in_use": "best"}}}


def tiers():
    return [{"name": "local", "attachment": "on_die", "size": "2MiB", "regions": 8, "active_banks_per_region": 32},
            {"name": "hbm", "attachment": "rdl"}]


@pytest.mark.parametrize("arrays, regions, ports, size", [(8, 8, 32, "2MiB"), (4, 4, 64, "2048KiB"), (5, 5, 51, "2040KiB"),
                                                          (6, 6, 42, "2040KiB"), (12, 8, 32, "2MiB")])
def test_every_array_in_use_gets_an_equal_region(arrays, regions, ports, size):
    """512 macros of 4 KiB behind 256 ports: five arrays reach 255 of them, where the base cut gave them 160."""
    cut = tiers()
    arrays_in_use.wire(cut, arrays)
    assert (cut[0]["regions"], cut[0]["active_banks_per_region"], cut[0]["size"]) == (regions, ports, size)
    assert cut[1] == tiers()[1]


def chip(count):
    built = compile_chip(SPEC)
    return replace(built, design_edits={**built.design_edits, "array_count": count})


def fake(times):
    def evaluate(part, model, batch, context, phase, **_):
        count = part.design_edits["array_count"]
        assert "arrays_in_use" not in part.design_edits and part.design_edits["arrays_wired"] in (count, None)
        return {"feasible": True, "step_time_s": times[count], "tokens_per_s": 1 / times[count], "energy_j_per_token": 2.0,
                "energy_j_per_token_by_component": {"static": 2.0}}
    return evaluate


def test_the_fastest_number_is_kept_and_the_idle_ones_are_paid_for(monkeypatch):
    monkeypatch.setattr(arrays_in_use, "_idle_watts", lambda chip, m, b, c, p, installed, used: 0.5 * (installed - used))
    times = {2: 9.0, 3: 6.0, 4: 4.0, 5: 5.0, 6: 4.5}
    row = arrays_in_use.best(fake(times), chip(6), "m", 1, 1, "decode")
    assert (row["arrays_in_use"], row["arrays_installed"], row["step_time_s"]) == (4, 6, 4.0)
    assert row["energy_j_per_token"] == pytest.approx(2.0 + 2 * 0.5 * 4.0)
    assert set(row["tokens_per_s_by_arrays"]) == {3, 4, 5, 6}
    assert arrays_in_use.chosen(chip(6), "m", 1, 1, "decode").design_edits["array_count"] == 4


def test_more_arrays_never_lose_up_to_twice_as_many(monkeypatch):
    monkeypatch.setattr(arrays_in_use, "_idle_watts", lambda *a: 0.0)
    times = {1: 8.0, 2: 5.0, 3: 5.5, 4: 3.0, 5: 3.6, 6: 3.4, 7: 3.3, 8: 3.1}
    best = [arrays_in_use.best(fake(times), chip(n), "m", 1, 1, "decode")["step_time_s"] for n in range(4, 9)]
    assert best == sorted(best, reverse=True) == [3.0] * 5


def test_the_base_regions_are_kept_where_they_are_faster(monkeypatch):
    monkeypatch.setattr(arrays_in_use, "_idle_watts", lambda *a: 0.0)

    def evaluate(part, *point, **_):
        time = {None: 3.9, 5: 4.0}.get(part.design_edits["arrays_wired"], 6.0)
        return {"feasible": True, "step_time_s": time, "tokens_per_s": 1 / time}

    row = arrays_in_use.best(evaluate, chip(5), "base", 1, 1, "decode")
    assert (row["arrays_in_use"], row["step_time_s"]) == (5, 3.9)
    assert arrays_in_use.chosen(chip(5), "base", 1, 1, "decode").design_edits["arrays_wired"] is None


def test_off_unless_asked_for():
    plain = compile_chip({**SPEC, "compute": {"arrays": {"count": 8}}})
    assert "arrays_in_use" not in plain.design_edits
    assert compile_chip({**SPEC, "compute": {"arrays": {"count": 8, "in_use": "all"}}}).design_edits == plain.design_edits
    with pytest.raises(ValueError, match="in_use"):
        compile_chip({**SPEC, "compute": {"arrays": {"in_use": 5}}})
