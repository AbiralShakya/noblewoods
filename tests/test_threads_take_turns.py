"""A chip's corrections replace functions of the engine while it is evaluated. Two threads used to correct a design several times, and our own chips were then refused or mispriced."""
from concurrent.futures import ThreadPoolExecutor

from vlsr import bundled, compare


def jobs():
    model = str(bundled.model("smollm2_135m"))
    return [(model, str(bundled.chip(chip)), "decode", batch, 512) for chip in ("nw45_vlsr_realistic", "nw45_vlsr2") for batch in (1,)]


def told(job):
    found = compare.price(job)
    return found["step_s"], found["energy_j"]


def test_threads_give_what_one_after_another_gives():
    alone = [told(j) for j in jobs()]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(told, jobs())) == alone
