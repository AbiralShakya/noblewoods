"""``vlsr traffic``: the server against queues whose waiting time is known, and the ledger of every wait."""
import random
from math import log

import pytest

from vlsr import traffic as t


class Reading:
    """A server that only reads prompts, at one second a thousand tokens."""

    decode = staticmethod(lambda batch, context: (1e9, 0.0))
    piece = staticmethod(lambda a, b: ((b - a) / 1000, 0.0))
    start = staticmethod(lambda: (0.0, 0.0))


ONE = t.Server(slots=1, tokens=10**9)


def queue(load, n, exponential, seed=1):
    """Mean time in the queue and in the system, one request at a time, in service times."""
    r = random.Random(seed)
    clock, arrive, prompt = 0.0, [], []
    for _ in range(n):
        clock += r.expovariate(load)
        arrive.append(clock)
        prompt.append(max(1, round(1000 * r.expovariate(1))) if exponential else 1000)
    got = t.serve(arrive, prompt, [1] * n, Reading, ONE)
    return arrive, prompt, got


@pytest.mark.parametrize("load, exponential", [(0.3, True), (0.9, True), (0.3, False), (0.9, False)])
def test_every_wait_is_lindley_s(load, exponential):
    """W(k+1) = max(0, W(k) + S(k) - gap): exact for one server in order of arrival, whatever the arrivals."""
    arrive, prompt, got = queue(load, 20_000, exponential)
    w = 0.0
    for k in range(len(arrive)):
        assert got.first_s[k] - arrive[k] == pytest.approx(w + prompt[k] / 1000, abs=1e-6)
        if k + 1 < len(arrive):
            w = max(0.0, w + prompt[k] / 1000 - (arrive[k + 1] - arrive[k]))
