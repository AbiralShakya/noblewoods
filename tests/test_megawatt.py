"""repro/megawatt: the rows that carry docs/experiments/megawatt.md, worked out again with fewer requests than the page has."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("megawatt_run", ROOT / "repro/megawatt/megawatt.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


@pytest.fixture(autouse=True)
def as_it_was():
    """A chip of repro/array_area sets the refresh buffer, and its array area, for the whole process."""
    from vlsr import array_corrections, estimate
    held = array_corrections.REQUESTS
    estimate._chips.rows.clear()
    yield
    array_corrections.REQUESTS = held
    estimate._chips.rows.clear()


def test_the_mix_and_the_mean_answer():
    assert sum(o for _, o in run.MIX) / len(run.MIX) == run.NEW == pytest.approx(300.8) and sum(p for p, _ in run.MIX) / len(run.MIX) == pytest.approx(1177.6)


def test_e_alone_gives_the_pages_tokens_and_a_chip_for_chip_draws_less():
    tokens, chips, watts, wires = run.facility("E", "alone")
    page = (ROOT / "docs/experiments/megawatt.md").read_text()
    assert (chips, wires) == (1, 0) and f"| **{tokens:.0f}** | **{watts:.0f}** | **{round(1e3 * tokens / watts, -1):,.0f}** |" in page
    a, e = (run.facility(n, "alone", at=0.1)[2] for n in ("A", "E"))
    assert f"A draws {a:.1f} W" in page and f"and E {e:.1f}." in page and a < e


def test_a_rack_takes_longer_with_a_slower_network_and_pays_for_its_switches():
    fast, slow = (run.steps("E", "ep", 64, late=s)[0].decode(64 * 32, 256) for s in (0.0, 0.01))
    assert slow[0] == pytest.approx(fast[0] + 0.01) and slow[1] == pytest.approx(fast[1] + 0.01 * run.steps("E", "ep", 64)[1])
    assert run.rack.levels("nvl72", 64, 1 / 8)[0].switches == 5
