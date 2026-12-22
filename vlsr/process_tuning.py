"""Settings for processes that only run VLSR: the command line and the evaluation workers. Importing the package as a
library changes none of them."""
from __future__ import annotations

import gc

# One evaluation keeps a few hundred thousand records alive until it ends and leaves almost no cycles behind, so
# collections at CPython's default of 700 allocations walk live records and free nothing (12 % of an evaluation's time).
# Cycles are still collected, only less often.
GC_THRESHOLDS = (20_000, 20, 20)


def relax_garbage_collector() -> None:
    """Collect less often, unless the collector is off or someone already chose rarer collections."""
    if gc.isenabled() and 0 < gc.get_threshold()[0] < GC_THRESHOLDS[0]:
        gc.set_threshold(*GC_THRESHOLDS)
