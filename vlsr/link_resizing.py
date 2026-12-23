"""Links resized for a workload's wire coupling, kept between the operating points of an evaluation.

One evaluation prices the workload several times (sizing probe, published point, sensitivity replays), and every
pass resizes the same few links. ``silicon.links.resize_link_miller`` is a pure function of the link's contents, the
coupling factor and the loaded technology, so those form the key. ``repr`` tells every float, and 1 from 1.0, apart.
It does not tell a traced number (``vlsr.marginal_trace.Number``) from its float, so only built-in values are kept.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import Lock

SIZES = 256
_sizes: "OrderedDict[tuple, tuple]" = OrderedDict()
_lock = Lock()
_SCALARS = frozenset((type(None), bool, int, float, str))


def _plain(value) -> bool:
    kind = type(value)
    if kind in _SCALARS:
        return True
    if kind is dict:
        return all(map(_plain, value)) and all(map(_plain, value.values()))
    return kind in (list, tuple) and all(map(_plain, value))


def resized_link(link, miller):
    """``resize_link_miller(link, miller)``, remembered when the link names a technology and was actually resized."""
    from silicon.links import resize_link_miller as resize
    from silicon.tech import load_tech

    def resize_link_miller(link, miller):
        resized, design = resize(link, miller)
        if design is not None and "hbm_phy" in link.assumptions:         # sizing starts from the wire; the interface behind it stays
            from vlsr.hbm_phy import kept
            resized = kept(resized, link.assumptions["hbm_phy"])
        return resized, design

    name = (link.derived_from or {}).get("tech")
    if link.package_wire_budget or not isinstance(name, str) or not name or not _plain([miller, vars(link)]):
        return resize_link_miller(link, miller)      # package budgets and in-memory technologies are not in the key
    tech = load_tech(name)
    key = resize, id(tech), repr(miller), repr(link)
    with _lock:
        known = _sizes.get(key)
        if known is not None:
            _sizes.move_to_end(key)
            return known[1]
    answer = resize_link_miller(link, miller)
    if answer[1] is not None:
        with _lock:
            _sizes[key] = tech, answer               # holding the technology keeps its id from being reused
            while len(_sizes) > SIZES:
                _sizes.popitem(last=False)
    return answer
