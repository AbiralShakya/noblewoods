"""Weights that go past the buffer, and the buffer that is then too large.

    from vlsr.ideas import compare
    from vlsr.ideas.library.machine_five import wide
    from vlsr.ideas.library.machine_skip import past_the_buffer
    print(compare(past_the_buffer(), "smollm2_135m", wide(), phase="prefill", batch=1, context=1024))
"""
from vlsr.ideas import Idea
from vlsr.ideas.machine import resize
from vlsr.ideas.memory import bypass


def past_the_buffer(level: str = "buffer", size: str = None) -> Idea:
    def chip(spec):
        spec = bypass(spec, ".*", level, "B")
        return resize(spec, level, size=size, workspace="32MiB") if size else spec
    return Idea("weights skip the buffer" + (f", now {size}" if size else ""), chip=chip)
