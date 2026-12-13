"""Sourced inputs for the physical expert exchange."""

from dataclasses import dataclass
from math import isfinite

from noblewoods.mappers import EvaluationError


def _fields(raw, fields, path):
    if not isinstance(raw, dict):
        raise EvaluationError("declare " + ", ".join(f"{path}.{field}" for field in fields))
    if missing := [f"{path}.{field}" for field in fields if field not in raw or raw[field] is None]:
        raise EvaluationError("declare " + ", ".join(missing))
    if unknown := sorted(raw.keys() - set(fields), key=str):
        raise EvaluationError(f"{path}: unknown field {unknown[0]!r}")


def _source(raw, path):
    if not isinstance(raw, str) or not raw.strip():
        raise EvaluationError(f"{path}: provide a nonempty source")
    return raw


def _number(value, path, *, positive=False, integer=False):
    try:
        valid = type(value) in ((int,) if integer else (int, float)) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid or value < 0 or (positive and value == 0):
        requirement = "positive" if positive else "nonnegative"
        raise EvaluationError(f"{path}: expected a finite {requirement} {'integer' if integer else 'number'}")
    return value


@dataclass(frozen=True)
class EndpointSplit:
    tx_fraction: float
    source: str

    @classmethod
    def parse(cls, raw, path):
        _fields(raw, ("tx_fraction", "source"), path)
        fraction = _number(raw["tx_fraction"], f"{path}.tx_fraction")
        if fraction > 1:
            raise EvaluationError(f"{path}.tx_fraction: expected a fraction between 0 and 1")
        return cls(fraction, _source(raw["source"], f"{path}.source"))


@dataclass(frozen=True)
class SwitchForwarding:
    bandwidth_bytes_per_s: float
    latency_ns: float
    energy_pj_per_bit: float
    buffer_bytes: int
    source: dict[str, str]

    @classmethod
    def parse(cls, raw, path):
        fields = tuple(cls.__dataclass_fields__)
        _fields(raw, fields, path)
        quantities = fields[:-1]
        _fields(raw["source"], quantities, f"{path}.source")
        return cls(
            _number(raw["bandwidth_bytes_per_s"], f"{path}.bandwidth_bytes_per_s", positive=True),
            _number(raw["latency_ns"], f"{path}.latency_ns", positive=True),
            _number(raw["energy_pj_per_bit"], f"{path}.energy_pj_per_bit", positive=True),
            _number(raw["buffer_bytes"], f"{path}.buffer_bytes", positive=True, integer=True),
            {field: _source(raw["source"][field], f"{path}.source.{field}") for field in quantities},
        )


def exchange_inputs(topology, split, forwarding, path):
    if topology != "switch" and forwarding is not None:
        raise EvaluationError(f"{path}.switch_forwarding: requires topology: switch")
    return (
        EndpointSplit.parse(split, f"{path}.endpoint_energy_split") if split is not None else None,
        SwitchForwarding.parse(forwarding, f"{path}.switch_forwarding") if forwarding is not None else None,
    )
