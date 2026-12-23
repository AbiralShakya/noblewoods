"""choices: {score_buffers: in_place}: one buffer for a score, its exponential and its probability."""
import pytest

from vlsr.chipspec import compile_chip
from vlsr.chipspec.runner import _design_scope
from vlsr.mappers.base import BufferLifetime
from vlsr.mappers.score_buffers import buffers, shared

SPEC = {"chip": "t", "base": "design:interposer_25d", "compute": {"arrays": {"count": 8, "fold": "pipelined"}}}
LIVE = tuple(BufferLifetime("local", role, size, role) for role, size in (
    ("S", 65536), ("E", 65536), ("P", 32768), ("row_max", 16), ("score_accumulator", 512)))


def test_three_stages_share_the_largest_buffer():
    assert shared(LIVE) is LIVE
    with buffers("in_place"):
        kept = shared(LIVE)
    assert [(b.operand, b.bytes_per_bank) for b in kept] == [("S", 65536), ("row_max", 16), ("score_accumulator", 512)]
    with buffers(None):
        assert shared(LIVE) is LIVE


def test_two_waves_then_fit_where_one_did():
    """nw45: 4 queries on 4,096 keys, 32 bits a score, 8 arrays, 2 MiB of local SRAM."""
    scores = 4 * 4096 * 4
    small = 206368 - 3 * scores                 # the plan's other buffers a bank (measured from the plan)
    assert 2 * 8 * (3 * scores + small) > 2 * 2**20 > 2 * 8 * (scores + small)


def test_the_choice_reaches_the_mapper_and_is_off_unless_stated():
    plain, chosen = compile_chip(SPEC), compile_chip({**SPEC, "choices": {"score_buffers": "in_place"}})
    assert "score_buffers" not in plain.design_edits and plain.hash != chosen.hash
    with _design_scope(plain.design_edits):
        assert shared(LIVE) is LIVE
    with _design_scope(chosen.design_edits):
        assert len(shared(LIVE)) == 3
    assert shared(LIVE) is LIVE
    with pytest.raises(ValueError, match="score_buffers"):
        compile_chip({**SPEC, "choices": {"score_buffers": "one"}})
