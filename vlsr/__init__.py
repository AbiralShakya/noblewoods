"""Configurable accelerator, memory fabric, and inference workload evaluation.

    import vlsr

    card = vlsr.run("qwen3_8b", "nw45_final_fast", batch=1, context=4096)
    print(card)                         # tokens/s, J/token, power, energy split, what sets the step time
    card.feasible, card.infeasible      # whether the point runs, and why not
    card.to_dict()                      # plain values for json.dumps

``vlsr.list_models()``, ``vlsr.list_chips()`` and ``vlsr.list_presets()`` name what ships with the package. Importing
vlsr loads no simulator, plotting or numerical library; the first :func:`run` does.
"""

import sys as _sys
import types as _types

from vlsr.ir import Access, Op, Parallelism, Precision, Scenario, Tensor, Workload
from vlsr.presets import load_preset
from vlsr.spec import HardwareSpec, hardware_from_dict, load_hardware
from vlsr.api import Card, list_chips, list_models, list_presets, run
from vlsr.export import tables
from vlsr.techpack import load_techpack, pack_names

__all__ = [
    "tables",
    "Access", "Op", "Parallelism", "Precision", "Scenario", "Tensor", "Workload",
    "study", "open_study", "StudyError", "ROOT", "HardwareSpec", "hardware_from_dict", "load_hardware", "load_preset",
    "run", "Card", "list_models", "list_chips", "list_presets", "load_techpack", "pack_names", "__version__",
]


_STUDY = {"study": "study", "open_study": "open_study", "StudyError": "StudyError"}      # vlsr/study.py, read when asked for


def __getattr__(name: str):
    if name in _STUDY:
        import importlib

        globals()[name] = found = getattr(importlib.import_module("vlsr.study"), _STUDY[name])
        return found
    if name == "ROOT":                  # the folder with data/, examples/ and bundles/
        from vlsr._resources import RESOURCE_ROOT

        return RESOURCE_ROOT
    if name == "__version__":           # read when asked for: the lookup costs as much as the rest of the import
        from vlsr._resources import distribution_version

        globals()[name] = version = distribution_version()
        return version
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _VlsrModule(_types.ModuleType):
    """Keep ``vlsr.run`` and ``vlsr.study`` bound to the public functions even after ``import vlsr.run``."""

    def __setattr__(self, name: str, value) -> None:
        if name in ("run", "study") and isinstance(value, _types.ModuleType) and value.__name__ == f"vlsr.{name}":
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _VlsrModule
