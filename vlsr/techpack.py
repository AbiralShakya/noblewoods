"""Process technology packs: one file per process that names every process-dependent input the evaluator reads.

A pack (``data/techpacks/<name>.yaml``, schema ``vlsr.techpack/2``) has a ``runtime`` block:

* ``node``: the fabric process node (``vlsr/presets/fabric/process_nodes.yaml``) a die declares;
* ``silicon_tech``: the device/wire technology preset of ``silicon/presets`` used for links and repeaters;
* ``files``: every process-dependent data file read at evaluation time, by role (paths under ``data/``);
* ``carried``: roles whose file is borrowed from another process because this one has no characterization yet,
  reported with every result that uses the pack.

and, below it, the process's characterized constants (``design_constants``, ``process_files``) with value, unit,
source and status, as produced by the characterization flows (``trust/techpack``, ``asap7_port/techpack``).

Code reads process data only through :func:`data_file` (and :func:`active`), so a team substitutes its own process by
writing a pack with its own files and selecting it, either per run (``hardware.process: <name or path>``) or for a block of code
(:func:`use`). The default pack is ``freepdk45``; its files are the ones
the evaluator always read, so default results are bit-identical with or without this layer.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple, Union

from vlsr._resources import resource_path

SCHEMA = "vlsr.techpack/2"
DEFAULT = "freepdk45"


@dataclass(frozen=True)
class Techpack:
    name: str
    node: str
    silicon_tech: str
    label: str
    files: Dict[str, str]
    carried: Tuple[str, ...] = ()
    attachment_technology: Optional[str] = None
    sram_technology: Optional[Dict[str, str]] = None
    carried_technology: Optional[str] = None
    routed_vector_instructions: bool = False
    path: str = ""
    constants: Dict[str, dict] = field(default_factory=dict, compare=False, hash=False, repr=False)

    def file(self, role: str) -> Path:
        if role not in self.files:
            raise KeyError(f"techpack {self.name}: no file for role {role!r}; roles: {', '.join(sorted(self.files))}")
        return resource_path("data", *self.files[role].split("/"))

    def constant(self, cid: str):
        """A characterized constant's value (with its unit, status and source in ``constants[cid]``)."""
        if cid not in self.constants:
            raise KeyError(f"techpack {self.name}: no constant {cid!r}")
        return self.constants[cid]["value"]

    def summary(self) -> dict:
        return {"name": self.name, "node": self.node, "silicon_tech": self.silicon_tech, "label": self.label,
                "carried_roles": list(self.carried), "attachment_technology": self.attachment_technology,
                "sram_technology": self.sram_technology, "carried_technology": self.carried_technology,
                "path": self.path}


def pack_dir() -> Path:
    return resource_path("data", "techpacks")


def pack_names() -> Tuple[str, ...]:
    return tuple(sorted(p.stem for p in pack_dir().glob("*.yaml")))


def _resolve(name_or_path: Union[str, Path]) -> Path:
    p = Path(str(name_or_path))
    if p.suffix in (".yaml", ".yml"):
        if not p.is_file():
            raise FileNotFoundError(f"techpack {name_or_path!s} not found")
        return p.resolve()
    q = pack_dir() / f"{name_or_path}.yaml"
    if not q.is_file():
        raise ValueError(f"unknown techpack {name_or_path!r}; packs: {', '.join(pack_names())} (or a YAML path)")
    return q


@lru_cache(maxsize=None)
def _load(path: str) -> Techpack:
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA or not isinstance(raw.get("runtime"), dict):
        raise ValueError(f"{path}: expected schema {SCHEMA} with a runtime block")
    rt = raw["runtime"]
    for key in ("name", "node", "silicon_tech", "files"):
        if key not in rt:
            raise ValueError(f"{path}: runtime.{key} is required")
    files = {str(k): str(v) for k, v in rt["files"].items()}
    carried = tuple(rt.get("carried") or ())
    unknown = [r for r in carried if r not in files]
    if unknown:
        raise ValueError(f"{path}: runtime.carried names roles without files: {unknown}")
    constants = {c["id"]: c for c in raw.get("design_constants") or () if isinstance(c, dict) and "id" in c}
    return Techpack(name=str(rt["name"]), node=str(rt["node"]), silicon_tech=str(rt["silicon_tech"]),
                    label=str(rt.get("label", "")), files=files, carried=carried,
                    attachment_technology=rt.get("attachment_technology"), sram_technology=rt.get("sram_technology"),
                    carried_technology=rt.get("carried_technology"),
                    routed_vector_instructions=bool(rt.get("routed_vector_instructions", False)),
                    path=path, constants=constants)


def load_techpack(name_or_path: Union[str, Path, Techpack, None] = None) -> Techpack:
    if isinstance(name_or_path, Techpack):
        return name_or_path
    return _load(str(_resolve(name_or_path or DEFAULT)))


_ACTIVE: contextvars.ContextVar[Optional[Techpack]] = contextvars.ContextVar("vlsr_techpack", default=None)


def active() -> Techpack:
    pack = _ACTIVE.get()
    return pack if pack is not None else load_techpack(DEFAULT)


@contextlib.contextmanager
def use(pack: Union[str, Path, Techpack, None]) -> Iterator[Techpack]:
    """Evaluate a block of code against ``pack`` (None keeps the current one)."""
    if pack is None:
        yield active()
        return
    token = _ACTIVE.set(load_techpack(pack))
    try:
        yield _ACTIVE.get()
    finally:
        _ACTIVE.reset(token)


def data_file(role: str) -> Path:
    """The active pack's file for ``role`` (a path under data/)."""
    return active().file(role)


def pack_for_config(config, config_dir=None) -> Optional[Techpack]:
    """The pack a design file or mapping selects (see :func:`pack_for_hardware`); None when it names none."""
    from vlsr.spec import load_yaml

    import yaml

    try:
        data = config if isinstance(config, dict) or hasattr(config, "keys") else load_yaml(Path(config))
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        # A file that does not parse selects no pack here; the design loader reports it with file:line:column.
        return None
    hw = data.get("hardware") if hasattr(data, "get") else None
    return pack_for_hardware(dict(hw)) if hasattr(hw, "keys") else None


def pack_for_hardware(hardware: dict) -> Optional[Techpack]:
    """The pack a hardware spec selects with ``hardware.process`` (a pack name or path); None keeps the active pack.
    A die's ``node`` alone does not select a pack: carrying another process's data (SRAM macros, PHY lanes) is a
    choice the spec states, so a node without its own characterization is still refused."""
    if not isinstance(hardware, dict) or not hardware.get("process"):
        return None
    return load_techpack(hardware["process"])
