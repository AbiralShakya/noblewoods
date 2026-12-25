"""Design-declared link attachments.

A fabric design may declare its own attachments under ``hardware.attachments``. Each one starts from a
catalog attachment (``extends``) for its placement geometry and replaces the catalog's fixed endpoint
envelope with a link derived by ``silicon.links`` (``derive``). Fixed energy or latency envelopes stay in
the catalog: a declared attachment always prices its link from circuit physics.

Two optional derivations replace geometry inputs with the repository's own characterization:

``data_fraction: pdn``
    Area attachments take the payload share of pad sites left after the static power and ground pads of
    ``vlsr.derivations.pdn`` at the same bond kind and pitch.
``gbps_per_mm: pdn``
    Edge attachments derive their shoreline density from the technology's interposer bump field: signal
    bumps per mm of die edge (bump field depth / pitch², times the PDN signal share at that bump pitch),
    capped by the RDL tracks that can leave that edge (layers / trace pitch), times the lane rate.

For an explicit edge density, the conductor count follows the declared payload per conductor.
Differential pairs reserve both conductors even when actual port traffic uses less capacity.

The declared records are active only while one design compiles (``declared``), so catalog attachments and
every design that declares none are unchanged.
"""

from __future__ import annotations

import contextvars
import math
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from functools import cache

FIELD = "hardware.attachments"
DERIVED_KINDS = ("interposer_25d", "hybrid_bond_3d", "microbump_3d")
AREA_KINDS = ("hybrid_bond_3d", "microbump_3d")
_REQUIRED = ("extends", "derive", "source")
_OPTIONAL = ("kind", "geometry", "pitch_um", "data_fraction", "gbps_per_mm", "gbps_per_lane", "reach_mm",
             "reference_route_mm", "assumptions", "compatible_memory")
# Catalog fields that describe a fixed endpoint envelope or its evidence. A declared attachment derives
# these, so they are not inherited from the base record.
_ENVELOPE = ("energy", "latency_ns", "host_read_share", "proxy_inputs", "pad_geometry", "derive", "source",
             "assumptions", "data_fraction_source", "route_circuit", "lumped_endpoint", "endpoint_budget",
             "published_link", "parallel_signaling", "edge_signals")
_PDN_KIND = {"hybrid_bond_3d": "hybrid_bond", "microbump_3d": "microbump", "interposer_25d": "microbump"}

_ACTIVE = contextvars.ContextVar("vlsr_design_attachments", default=None)


def active():
    """The attachments declared by the design being compiled, or None."""
    return _ACTIVE.get()


@contextmanager
def declared(records):
    token = _ACTIVE.set(records or None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def base_name(name):
    """The catalog attachment whose device compatibility a declared attachment inherits."""
    records = active()
    return records[name]["extends"] if records and name in records else name


def carries(name, technology, allowed):
    """Whether a tier's memory technology may use this attachment: the catalog list for catalog attachments and
    for declared ones of the base's kind; the design's asserted list for one that changes the kind."""
    records = active()
    record = records.get(name) if records else None
    if record and "compatible_memory" in record:
        return technology in record["compatible_memory"]["technologies"]
    return base_name(name) in allowed


def _number(value, field, *, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (
            value <= 0 if positive else value < 0):
        raise ValueError(f"{field}: give a finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


@cache
def _pdn_options():
    from vlsr._resources import resource_path
    from vlsr.spec import load_yaml

    from vlsr.techpack import data_file

    return load_yaml(data_file("derivations.pdn"))


def pdn_signal_fraction(kind, pitch_um, field):
    """Tightest static power-delivery upper bound on signal sites at the declared bond pitch. With a package technology
    active (hardware.package.technology) at its own contact pitch, its derivation (silicon.links.power_pad_budget on
    the technology's contact, data/packaging/link_physics.json) answers."""
    row = pdn_option(kind, pitch_um, field)
    return row["signal_site_fraction_max"], (
        f"vlsr.derivations.pdn option {row['option']!r}: {row['pg_site_fraction']:.2%} of {pitch_um:g} µm "
        f"sites carry static power and ground for the reference tile; signal share is an upper bound "
        f"({row['scope']})")


def pdn_option(kind, pitch_um, field):
    want = _PDN_KIND.get(kind)
    from vlsr import package_technology as pt

    key = pt.current()
    if key is not None and math.isclose(pt.geometry(key)["bond_pitch_um"], pitch_um):
        pd = pt.physics().get("technologies", {}).get(key, {}).get("power_delivery") or {}
        row = (pd.get("value") or {}).get("row")
        if row is None:
            basis = pd.get("basis", "not derived: run physical/packaging/link_spice.py --pdn-only")
            raise ValueError(f"{field}: package technology {key} has no feasible static power-delivery share at its "
                             f"{pitch_um:g} µm contact pitch ({basis})")
        if row["kind"] == want:
            return row
    data = _pdn_options()
    rows = [row for row in data["options"] if row["kind"] == want and math.isclose(row["pitch_um"], pitch_um)
            and row.get("feasible", True)]
    if not rows:
        have = sorted({f"{row['kind']} {row['pitch_um']:g} µm" for row in data["options"]})
        raise ValueError(f"{field}: no power-delivery derivation for a {want} pad field at {pitch_um:g} µm "
                         f"(available: {', '.join(have)}); run python -m vlsr.derivations.pdn")
    return min(rows, key=lambda row: row["signal_site_fraction_max"])


def record_clock_boundary(link, stage):
    """Expose the physical channel scope and the remaining endpoint clock inputs."""
    link.setdefault("link_circuits", {})["clock_boundary"] = {
        "medium": link["kind"],
        "source": link["source"],
        "modeled_latency_ns": link["latency_ns"],
        "modeled_scope": link.get("assumptions", {}).get("latency_ns", "Declared attachment latency budget."),
        "missing_stage": stage,
        "required_inputs": (
            "Endpoint clock relationship and verified handoff implementation and latency at the declared lane rate."
        ),
    }


def edge_signals_per_mm(technology, field, *, bump_pitch_um=None, reserve_power=True):
    """Single-ended signals one millimetre of die edge can escape onto a silicon interposer.

    Bumps: the bump field of depth D at pitch p holds D/p² bumps per mm of edge; the PDN derivation removes the
    static power/ground share at that pitch. Tracks: each RDL layer leaves the edge at one trace per trace pitch.
    The smaller of the two sets the escape density.
    """
    from silicon.tech import load_tech

    ip = load_tech(technology).interposer
    pitch = ip.bump_pitch_um if bump_pitch_um is None else _number(bump_pitch_um, f"{field}.bump_pitch_um")
    fraction, pdn_source = (pdn_signal_fraction("interposer_25d", pitch, field) if reserve_power
                            else (float(True), "Geometric ceiling before reserving power and ground sites."))
    bumps = ip.shoreline_depth_um / 1000 * (1000 / pitch) ** 2 * fraction
    tracks = ip.rdl_layers * 1000 / ip.trace_pitch_um
    signals = min(bumps, tracks)
    detail = {
        "bump_field_depth_um": ip.shoreline_depth_um, "bump_pitch_um": pitch,
        "signal_bump_fraction": fraction, "signal_bumps_per_mm": bumps,
        "rdl_layers": ip.rdl_layers, "rdl_trace_pitch_um": ip.trace_pitch_um, "rdl_tracks_per_mm": tracks,
        "signals_per_mm": signals, "binding": "bump field" if bumps <= tracks else "RDL tracks",
        "source": (f"Technology {technology} interposer: {ip.shoreline_depth_um:g} µm bump field at "
                   f"{pitch:g} µm pitch, {ip.rdl_layers} RDL layers at {ip.trace_pitch_um:g} µm trace "
                   f"pitch; {pdn_source}"),
    }
    return signals, detail


def _reference_link(technology, kind, derive, length_mm):
    from silicon.links import characterize_link

    params = {key: value for key, value in derive.items() if key not in {"kind", "source", "assumptions"}}
    if kind == "interposer_25d":
        params["length_mm"] = length_mm
    return characterize_link("attachment_rate", technology, kind, **params)


def compile_attachments(raw, technology):
    """Validate the design's attachments and resolve each against its catalog base."""
    from vlsr.fabric import catalog, _sku
    from silicon.links import SERDES_NOT_DERIVED, validate_link_inputs

    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{FIELD}: give a nonempty mapping from attachment name to declaration")
    resolved = {}
    for name, row in raw.items():
        path = f"{FIELD}.{name}"
        if not isinstance(name, str) or not name or any(char in name for char in ".:/ "):
            raise ValueError(f"{path}: give a name without dots, colons, slashes or spaces")
        if name in catalog()["attachments"]:
            raise ValueError(f"{path}: {name!r} is a catalog attachment; choose a new name")
        if not isinstance(row, Mapping):
            raise ValueError(f"{path}: expected a mapping")
        missing = set(_REQUIRED) - set(row)
        unknown = set(row) - set(_REQUIRED) - set(_OPTIONAL)
        if missing or unknown:
            raise ValueError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}; a declared attachment "
                             "derives its link energy and delay and keeps fixed envelopes in the catalog")
        base_key = row["extends"]
        if not isinstance(base_key, str) or base_key not in catalog()["attachments"]:
            raise ValueError(f"{path}.extends: name a catalog attachment ({', '.join(catalog()['attachments'])})")
        if not isinstance(row["source"], str) or not row["source"].strip():
            raise ValueError(f"{path}.source: give the design basis")
        base = _sku(base_key, "attachments")
        record = {key: deepcopy(value) for key, value in base.items() if key not in _ENVELOPE}
        record.update({key: deepcopy(row[key]) for key in _OPTIONAL if key in row and key != "assumptions"})
        kind = record.get("kind")
        if kind == "serdes":
            raise ValueError(f"{path}.kind: {SERDES_NOT_DERIVED}")
        if kind not in DERIVED_KINDS:
            raise ValueError(f"{path}.kind: a declared attachment derives one of {', '.join(DERIVED_KINDS)}")
        geometry = "area" if kind in AREA_KINDS else "edge"
        if record.get("geometry") != geometry:
            if "geometry" in row:
                raise ValueError(f"{path}.geometry: {kind} uses {geometry} geometry")
            record["geometry"] = geometry
        assumptions = {}
        if kind != base.get("kind"):
            # Changing the link type leaves the catalog's device compatibility behind: the design must assert which
            # memory devices the new attachment carries, with its basis.
            claim = row.get("compatible_memory")
            if not isinstance(claim, Mapping) or not isinstance(claim.get("source"), str) or not claim["source"].strip() \
                    or not isinstance(claim.get("technologies"), list) or not claim["technologies"] \
                    or any(not isinstance(name, str) or name not in catalog()["memory"]
                           for name in claim["technologies"]):
                raise ValueError(f"{path}.compatible_memory: changing {base_key}'s kind {base.get('kind')} to {kind} "
                                 "needs {technologies: [...], source: ...} listing compatible catalog memory entries")
            record["compatible_memory"] = {"technologies": list(claim["technologies"]), "source": claim["source"],
                                           "classification": "asserted (user)"}
            assumptions["compatible_memory"] = f"Asserted (user): {claim['source']}"
        elif "compatible_memory" in row:
            raise ValueError(f"{path}.compatible_memory: only an attachment that changes its base's kind declares it")
        derive = row["derive"]
        if not isinstance(derive, Mapping):
            raise ValueError(f"{path}.derive: expected a mapping")
        inherited = {}
        if kind == base.get("kind"):
            inherited = {key: value for key, value in (base.get("derive") or {}).items()
                         if key not in {"source", "assumptions", "pitch_um", "kind"}}
        derive = {**deepcopy(inherited), **deepcopy(dict(derive))}
        derive.setdefault("kind", kind)
        if derive["kind"] != kind:
            raise ValueError(f"{path}.derive.kind: must match the attachment kind {kind}")
        if kind == "interposer_25d" and "length_mm" in derive:
            raise ValueError(f"{path}.derive.length_mm: an interposer channel takes each route's length")
        if "clock_ghz" not in derive:
            raise ValueError(f"{path}.derive.clock_ghz: give the transfer clock the link is sized to meet")
        inherited_keys = sorted(set(inherited) - set(row["derive"]))
        if inherited_keys:
            assumptions["derive"] = (f"Circuit settings not declared here ({', '.join(inherited_keys)}) "
                                     f"follow catalog {base_key}: {base['derive'].get('source', '')}")
        if geometry == "area":
            pitch = _number(record.get("pitch_um"), f"{path}.pitch_um")
            if derive.setdefault("pitch_um", pitch) != pitch:
                raise ValueError(f"{path}.derive.pitch_um: must equal the attachment pitch {pitch:g} µm")
            record["pitch_um"] = pitch
            if record.get("data_fraction") == "pdn":
                record["data_fraction"], record["data_fraction_source"] = pdn_signal_fraction(
                    kind, pitch, f"{path}.data_fraction")
            else:
                fraction = _number(record.get("data_fraction"), f"{path}.data_fraction")
                if fraction > 1:
                    raise ValueError(f"{path}.data_fraction: give a share of pad sites at most one")
        elif "pitch_um" in row or "data_fraction" in row:
            raise ValueError(f"{path}: pitch_um and data_fraction apply to area attachments")
        _number(record.get("reference_route_mm"), f"{path}.reference_route_mm", positive=False)
        if "reach_mm" in record:
            _number(record["reach_mm"], f"{path}.reach_mm")
        if kind == "interposer_25d":
            _number(record["reference_route_mm"], f"{path}.reference_route_mm")
        validate_link_inputs(derive, f"{path}.derive", deferred=("length_mm",) if kind == "interposer_25d" else ())
        if "reach_mm" in record and record["reference_route_mm"] > record["reach_mm"]:
            raise ValueError(f"{path}.reference_route_mm: exceeds reach_mm")
        try:
            reference = _reference_link(technology, kind, derive, record["reference_route_mm"])
            closed_rate = reference.lane_rate_gbps / reference.wires_per_bit
            record["wires_per_bit"] = reference.wires_per_bit
        except ValueError as error:
            raise ValueError(f"{path}.derive: {error}") from None
        if "gbps_per_lane" in row:
            budget = _number(row["gbps_per_lane"], f"{path}.gbps_per_lane")
            if budget > closed_rate and not math.isclose(budget, closed_rate):
                raise ValueError(f"{path}.gbps_per_lane: reference circuit closes at {closed_rate:g} Gb/s per lane")
        else:
            record["gbps_per_lane"] = closed_rate
            assumptions["gbps_per_lane"] = ("Derived: the lane rate silicon.links closes at the declared clock "
                                            "per physical conductor on the reference route.")
        if geometry == "edge":
            if record.get("gbps_per_mm") == "pdn":
                signals, detail = edge_signals_per_mm(technology, f"{path}.gbps_per_mm",
                                                      bump_pitch_um=derive.get("bump_pitch_um"))
                record["gbps_per_mm"] = signals * record["gbps_per_lane"]
                record["edge_escape"] = detail
                assumptions["gbps_per_mm"] = (
                    f"Derived: {signals:.1f} single-ended signals per mm of edge ({detail['binding']} binds) at "
                    f"{record['gbps_per_lane']:g} Gb/s. {detail['source']}")
            else:
                density = _number(record.get("gbps_per_mm"), f"{path}.gbps_per_mm")
                if kind == "interposer_25d":
                    signals, _ = edge_signals_per_mm(technology, f"{path}.gbps_per_mm",
                                                     bump_pitch_um=derive.get("bump_pitch_um"), reserve_power=False)
                    ceiling = signals * record["gbps_per_lane"]
                    if density > ceiling and not math.isclose(density, ceiling):
                        raise ValueError(f"{path}.gbps_per_mm: exceeds the {ceiling:g} Gb/s/mm geometric ceiling")
        stated_assumptions = row.get("assumptions", {})
        if not isinstance(stated_assumptions, Mapping):
            raise ValueError(f"{path}.assumptions: give a mapping from field to its design basis")
        record.update(
            derive=derive, extends=base_key, declared=True,
            source=(f"Design attachment {name} (geometry from catalog {base_key}; link derived by silicon.links): "
                    f"{row['source']}"),
            assumptions={**assumptions, **stated_assumptions},
            inherited_source=base.get("source", ""),
        )
        if "data_fraction_source" in record:
            record["assumptions"]["data_fraction"] = record["data_fraction_source"]
        resolved[name] = record
    return resolved


def report(records):
    """The resolved declarations, for the console and JSON."""
    return {name: {key: value for key, value in record.items() if key != "declared"}
            for name, record in (records or {}).items()}
