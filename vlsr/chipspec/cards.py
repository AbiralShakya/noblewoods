"""Block cards: a person's own compute block, memory level or link, described by its numbers, in a chip spec.

    blocks:
      - card: my_mesh          # the block's name
        kind: compute          # compute | memory | link
        replaces: mxu          # optional: the base's block this card re-specifies (its engine name)
        type: systolic         # compute: systolic | tensor_core | matrix | vector | scalar (new blocks)
        node: 45nm             # process node of the numbers
        source: "my PrimeTime power report, run 12"   # required: a report, a paper, or "estimate"
        fields:                # the block's numbers, in the engine's own field names (vlsr.spec)
          freq_ghz: 0.32
          energy_pj_per_mac: {int8: 1.1}
          ...

Cards add no model of their own. A card that ``replaces`` a block of the base becomes the engine's existing
user-assertion path (vlsr.asserted: each field an ``asserted`` entry with the card's source, labelled
"asserted (user)" in every result's provenance), for designs and presets alike. A new block on a preset base is
appended to the preset's own unit, memory or link list. A new block on a characterized design has no place in the
routed fabric and is refused (re-specify one of its blocks instead).

Before a run, ``check`` compares a card's numbers with the engine's own characterized blocks at the nearest process
node (energy per op and per bit, density, leakage); a number outside a factor of 4 of the reference is a warning
with the comparison, and the server does not run a spec with warnings unless they are accepted.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

KINDS = ("compute", "memory", "link")
COMPUTE_TYPES = ("systolic", "tensor_core", "matrix", "vector", "scalar")
ALIASES = {"clock_ghz": "freq_ghz", "capacity": "capacity_bytes", "bandwidth": "bandwidth_bytes_per_s"}
# A new block needs these (in engine names) to be priced at all.
REQUIRED_NEW = {
    "compute": ("count", "freq_ghz", "area_mm2", "leakage_w"),
    "memory": ("capacity_bytes", "bandwidth_bytes_per_s", "energy_pj_per_bit", "latency_ns", "area_mm2", "leakage_w"),
    "link": ("energy_pj_per_bit", "latency_ns", "activity"),
}
PLAUSIBLE_FACTOR = 4.0     # assumption: a number more than 4x off the nearest characterized block is worth a look


class CardError(ValueError):
    pass


def _err(card: str, msg: str):
    raise CardError(f"block card {card}: {msg}")


def _engine_fields(kind: str) -> Dict[str, Any]:
    from vlsr.spec import ComputeUnit, LinkModel, MemoryLevel
    cls = {"compute": ComputeUnit, "memory": MemoryLevel, "link": LinkModel}[kind]
    return {f.name: f for f in dataclasses.fields(cls)}


def load_card(card: Any, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """A card from a mapping or a YAML file (relative to base_dir), checked for shape, names and field names."""
    if isinstance(card, str):
        import yaml
        p = Path(card).expanduser()
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if not p.exists():
            raise CardError(f"block card file not found: {card}")
        card = {**(yaml.safe_load(p.read_text()) or {}), "_file": str(p)}
    if not isinstance(card, Mapping):
        raise CardError("a block card must be a mapping or a YAML file path")
    c = copy.deepcopy(dict(card))
    name = c.get("card")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or ""):
        raise CardError("block card: give card: a name of letters, digits and _ (it names the block)")
    allowed = {"card", "kind", "replaces", "type", "node", "source", "fields", "notes", "_file"}
    extra = set(c) - allowed
    if extra:
        _err(name, f"unknown keys {sorted(extra)}; allowed: {sorted(allowed - {'_file'})}")
    if c.get("kind") not in KINDS:
        _err(name, f"kind: one of {KINDS}")
    if not isinstance(c.get("source"), str) or not c["source"].strip():
        _err(name, 'source: required: your synthesis or power report, a paper, or "estimate"')
    if not isinstance(c.get("node"), (str, int, float)) or str(c["node"]).strip() == "":
        _err(name, "node: required: the process node of these numbers (e.g. 45nm, 7nm)")
    f = c.get("fields")
    if not isinstance(f, Mapping) or not f:
        _err(name, "fields: give the block's numbers")
    known = _engine_fields(c["kind"])
    fields = {}
    for k, v in f.items():
        kk = ALIASES.get(k, k)
        if kk in ("name", "kind", "source") or kk not in known:
            _err(name, f"fields.{k}: not a field of a {c['kind']} block in vlsr.spec "
                       f"({', '.join(sorted(x for x in known if x not in ('name', 'kind', 'source'))[:40])} ...)")
        _check_value(name, k, v)
        fields[kk] = v
    c["fields"] = fields
    if c.get("replaces") is None:
        if c["kind"] == "compute" and c.get("type") not in COMPUTE_TYPES:
            _err(name, f"type: a new compute block needs one of {COMPUTE_TYPES}")
        missing = [x for x in REQUIRED_NEW[c["kind"]] if x not in fields]
        if missing:
            _err(name, f"fields: a new {c['kind']} block needs {missing}")
        if c["kind"] == "compute" and not ({"energy_pj_per_mac", "energy_pj_per_flop", "energy_pj_per_vector_op"} & fields.keys()):
            _err(name, "fields: a new compute block needs its energy (energy_pj_per_mac, energy_pj_per_flop or "
                       "energy_pj_per_vector_op)")
    elif not isinstance(c["replaces"], str):
        _err(name, "replaces: the engine name of the base's block (e.g. mxu, vpu, sram, hbm)")
    return c


_UNIT_RE = re.compile(r"^\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*[A-Za-zµ/°%²]+.*$")


def _check_value(card: str, key: str, v: Any):
    """Numbers, numbers with a unit ("2 MiB", "1.2 pJ/bit"), lists of numbers, or maps of those."""
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        if v != v or v in (float("inf"), float("-inf")):
            _err(card, f"fields.{key}: not a finite number")
        return
    if isinstance(v, str):
        if not (_UNIT_RE.match(v) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]*", v)):
            _err(card, f"fields.{key}: '{v}' is neither a number with a unit nor a name")
        return
    if isinstance(v, (list, tuple)):
        for x in v:
            _check_value(card, key, x)
        return
    if isinstance(v, Mapping):
        for k, x in v.items():
            _check_value(card, f"{key}.{k}", x)
        return
    _err(card, f"fields.{key}: unsupported value {v!r}")


def section(kind: str) -> str:
    return {"compute": "compute", "memory": "memory", "link": "links"}[kind]


def assertions(card: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """A replacing card as the engine's own assertions (vlsr.asserted): one entry per number, each with the
    card's source, scoped to the design. Maps (energy_pj_per_mac: {int8: ...}) become one entry per key."""
    src = f"{card['source']} [block card {card['card']}, {card['node']}]"
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in card["fields"].items():
        base = f"{section(card['kind'])}.{card['replaces']}.{k}"
        if isinstance(v, Mapping):
            for sub, x in v.items():
                out[f"{base}.{sub}"] = {"value": x, "source": src, "scope": "design"}
        else:
            out[base] = {"value": v, "source": src, "scope": "design"}
    return out


def new_block(card: Mapping[str, Any]) -> Dict[str, Any]:
    """A new block for a preset's unit, memory or link list, in the preset's own dict form."""
    f = {k: v for k, v in card["fields"].items()}
    rev = {v: k for k, v in ALIASES.items()}
    if card["kind"] == "memory":
        f = {rev.get(k, k) if k in ("capacity_bytes", "bandwidth_bytes_per_s") else k: v for k, v in f.items()}
    row = {"name": card["card"], **f, "source": f"{card['source']} [block card {card['card']}, {card['node']}]"}
    if card["kind"] == "compute":
        row["kind"] = card["type"]
    return row


def apply_to_preset(hw: Dict[str, Any], cards: List[Mapping[str, Any]]) -> List[str]:
    """Install cards in a preset's hardware dict. Returns notes."""
    notes = []
    asserted = dict(hw.get("asserted") or {})
    for c in cards:
        sec = section(c["kind"])
        if c.get("replaces"):
            names = [u.get("name") for u in hw.get(sec, [])] if sec != "links" else list((hw.get("links") or {}).keys())
            if c["replaces"] not in names:
                _err(c["card"], f"replaces: {c['replaces']} is not a {c['kind']} block of this base ({', '.join(map(str, names))})")
            for k, v in assertions(c).items():
                if k in asserted:
                    _err(c["card"], f"{k} is already asserted by the base or another card")
                asserted[k] = v
            notes.append(f"block card {c['card']} re-specifies {sec}.{c['replaces']} ({len(c['fields'])} numbers, user-supplied)")
        else:
            row = new_block(c)
            if sec == "links":
                links = hw.setdefault("links", {})
                if c["card"] in links:
                    _err(c["card"], "a link of that name exists; use replaces: to re-specify it")
                links[c["card"]] = {k: v for k, v in row.items() if k != "name"}
            else:
                if any(u.get("name") == c["card"] for u in hw.get(sec, [])):
                    _err(c["card"], f"a {c['kind']} block of that name exists; use replaces: to re-specify it")
                hw.setdefault(sec, []).append(row)
            notes.append(f"block card {c['card']} adds a {c.get('type') or c['kind']} block (user-supplied)")
    if asserted:
        hw["asserted"] = asserted
    return notes


def design_assertions(cards: List[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Cards on a characterized design: only re-specifying its blocks is possible (the fabric routes its own)."""
    out: Dict[str, Dict[str, Any]] = {}
    for c in cards:
        if not c.get("replaces"):
            _err(c["card"], "a characterized design places only its own blocks; add replaces: mxu, vpu, a memory "
                            "tier or a link to re-specify one, or use a preset base to add a new block")
        for k, v in assertions(c).items():
            if k in out:
                _err(c["card"], f"{k} is asserted by two cards")
            out[k] = v
    return out


# ------------------------------------------------------------------ plausibility

def _node_nm(node: Any) -> Optional[float]:
    s = str(node).lower()
    if "nangate45" in s or "freepdk45" in s:
        return 45.0
    if "asap7" in s:
        return 7.0
    m = re.search(r"(\d+(\.\d+)?)\s*nm", s) or re.fullmatch(r"\s*(\d+(\.\d+)?)\s*", s)
    return float(m.group(1)) if m else None


def _num(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        from vlsr.spec import parse_bandwidth, parse_bytes
        for parse in (parse_bytes, parse_bandwidth):
            try:
                return float(parse(v))
            except Exception:
                pass
        m = re.match(r"^\s*([+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?)", v)
        return float(m.group(1)) if m else None
    return None


def check(card: Mapping[str, Any], refs: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Compare a card's numbers with the engine's characterized blocks at the nearest node (``refs``, from
    ``references``). Each finding: field, value, reference value and where it comes from, ratio, ok, reason."""
    nm = _node_nm(card.get("node"))
    out: List[Dict[str, Any]] = []
    if nm is None:
        return [{"field": "node", "ok": False, "reason": f"node '{card.get('node')}' is not a process node the checks know"}]
    base = None
    if card.get("replaces"):
        base = next((r for r in refs.get("blocks", []) if r["name"] == card["replaces"] and r["kind"] == card["kind"]), None)
    cls = _class(card["kind"], card.get("type") or (base or {}).get("type"), card["fields"])
    pool = [r for r in refs.get("blocks", []) if r["kind"] == card["kind"] and r.get("node_nm")
            and _class(r["kind"], r.get("type"), r.get("fields", {})) == cls]
    pool = [r for r in pool if max(r["node_nm"], nm) / min(r["node_nm"], nm) <= 1.5]   # same process generation
    if not pool:
        return [{"field": "node", "ok": True,
                 "reason": f"no characterized {cls} block at {nm:g} nm in the engine to compare with; the numbers are "
                           "used as given (user-supplied)"}]
    f = card["fields"]
    metrics = _metrics(card["kind"], card.get("type"), f)
    if base:
        # a partial card: fill the rest of the metric from the block it replaces
        if True:
            merged = {**base.get("fields", {}), **f}
            metrics = _metrics(card["kind"], card.get("type") or base.get("type"), merged)
    for key, (val, unit, label) in metrics.items():
        cands = [(r, r["metrics"][key][0]) for r in pool if key in r["metrics"] and r["metrics"][key][0]]
        if val is None or not cands:
            continue
        r, ref = min(cands, key=lambda rv: abs(_log(val / rv[1])))
        ratio = val / ref
        ok = 1 / PLAUSIBLE_FACTOR <= ratio <= PLAUSIBLE_FACTOR
        out.append({"field": key, "label": label, "value": val, "unit": unit, "reference": ref, "ratio": ratio,
                    "reference_block": f"{r['name']} ({r['from']})", "ok": ok,
                    "reason": (f"{label} {val:.3g} {unit} is {ratio:.2g}x the {r['name']} block of {r['from']} "
                               f"({ref:.3g} {unit})" + ("" if ok else f": outside {PLAUSIBLE_FACTOR:g}x either way"))})
    return out


def _class(kind: str, typ: Optional[str], fields: Mapping[str, Any]) -> str:
    """What a block is compared as: matrix or vector compute, on-die SRAM or DRAM memory, link."""
    if kind == "compute":
        return "matrix compute" if str(typ) in ("systolic", "tensor_core", "matrix") else "vector compute"
    if kind == "memory":
        t = str(typ or fields.get("technology") or "").lower()
        return "DRAM" if any(x in t for x in ("hbm", "dram", "ddr", "gddr")) else "SRAM"
    return "link"


def _log(x: float) -> float:
    import math
    return math.log(x) if x > 0 else float("inf")


def _metrics(kind: str, typ: Optional[str], f: Mapping[str, Any]) -> Dict[str, tuple]:
    """Comparable quantities: (value, unit, label)."""
    m: Dict[str, tuple] = {}
    area = _num(f.get("area_mm2"))
    leak = _num(f.get("leakage_w"))
    if area and leak is not None:
        m["leakage_w_per_mm2"] = (leak / area, "W/mm²", "leakage density")
    if kind == "compute":
        e = f.get("energy_pj_per_mac")
        if isinstance(e, Mapping):
            for fmt, v in e.items():
                if _num(v):
                    m[f"energy_pj_per_mac:{fmt}"] = (_num(v), "pJ/MAC", f"energy per {fmt} MAC")
        if _num(f.get("energy_pj_per_flop")):
            m["energy_pj_per_flop"] = (_num(f["energy_pj_per_flop"]), "pJ/FLOP", "energy per FLOP")
        shape, count, clk = f.get("shape"), _num(f.get("count")), _num(f.get("freq_ghz"))
        macs = f.get("macs_per_pe_per_cycle")
        if shape and count and area and isinstance(macs, Mapping):
            pes = 1.0
            for s in shape[:2]:
                pes *= float(s)
            for fmt, v in macs.items():
                if _num(v):
                    m[f"mac_density:{fmt}"] = (count * pes * _num(v) / area, "MAC/cycle/mm²", f"{fmt} MACs per cycle per mm²")
    if kind == "memory":
        if _num(f.get("energy_pj_per_bit")):
            m["energy_pj_per_bit"] = (_num(f["energy_pj_per_bit"]), "pJ/bit", "access energy per bit")
        cap = _num(f.get("capacity_bytes", f.get("capacity")))
        if cap and area:
            m["bytes_per_mm2"] = (cap / area, "B/mm²", "storage density")
    if kind == "link":
        if _num(f.get("energy_pj_per_bit")):
            m["energy_pj_per_bit"] = (_num(f["energy_pj_per_bit"]), "pJ/bit", "energy per bit")
    return m


def references(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Reference blocks (from compiled engine hardware) with their comparable metrics."""
    out = []
    for b in blocks:
        out.append({**b, "metrics": _metrics(b["kind"], b.get("type"), b.get("fields", {}))})
    return {"blocks": out}


def block_from_compiled(kind: str, row: Mapping[str, Any], node_nm: float, origin: str) -> Dict[str, Any]:
    """A compiled engine block (from vlsr.design.inspect_config or a preset dict) in card terms."""
    keep = _engine_fields(kind)
    fields = {}
    for k, v in row.items():
        kk = ALIASES.get(k, k)
        if kk in keep and kk not in ("name", "kind", "source", "assumptions", "evidence") and v not in (None, {}, [], ()):
            fields[kk] = list(v) if isinstance(v, tuple) else v
    return {"name": row.get("name"), "kind": kind, "type": row.get("kind") if kind == "compute" else row.get("technology"),
            "node_nm": node_nm, "from": origin, "source": row.get("source"), "fields": json.loads(json.dumps(fields, default=str))}
