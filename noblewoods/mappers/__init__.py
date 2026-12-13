"""Pluggable mappers (see :mod:`noblewoods.mappers.base` for the protocol).

Importing this package registers the built-ins (ideal, analytic, calibrated) and any
optional backends that are present (``noblewoods.mappers.timeloop``, ...).
"""

from noblewoods.mappers.base import (CALIBRATED, UNVALIDATED, VALIDATED, DEFAULT_PREFERENCE, FLOPS_PER_ELEMENT_OP, MATRIX_KINDS, VECTOR_KINDS, CapacityError, EvaluationError,
                                     LevelTraffic, Mapper, MappingResult, available_mappers, class_value, declared_traffic,
                                     default_mapper_name, ideal_cycles, ideal_matrix_cycles, is_available,
                                     level_bandwidth, level_by_name, level_capacity, link_path, macs_of, make_mapper,
                                     register_mapper, registered_mappers, transfer_times, vector_cycles, vector_energy_j)
from noblewoods.mappers import builtin  # noqa: F401  (registers ideal / analytic / calibrated)
from noblewoods.mappers.builtin import AnalyticMapper, CalibratedMapper, IdealMapper

import importlib as _importlib

for _opt in ("timeloop", "scalesim", "accelforge"):
    try:
        _importlib.import_module(f"noblewoods.mappers.{_opt}")
    except ImportError as _e:  # module absent, or its own optional dependency missing
        if getattr(_e, "name", None) not in (f"noblewoods.mappers.{_opt}",):
            import warnings as _w

            _w.warn(f"noblewoods.mappers.{_opt} failed to import: {_e}", RuntimeWarning)

__all__ = [
    "CALIBRATED", "UNVALIDATED", "VALIDATED", "DEFAULT_PREFERENCE", "MATRIX_KINDS", "VECTOR_KINDS", "CapacityError", "EvaluationError", "LevelTraffic",
    "Mapper", "MappingResult", "available_mappers", "class_value", "declared_traffic", "default_mapper_name", "ideal_cycles",
    "ideal_matrix_cycles", "is_available", "level_bandwidth", "level_by_name", "level_capacity", "link_path", "macs_of",
    "make_mapper", "register_mapper", "registered_mappers", "transfer_times", "vector_cycles", "vector_energy_j",
    "FLOPS_PER_ELEMENT_OP",
    "AnalyticMapper", "CalibratedMapper", "IdealMapper",
]
