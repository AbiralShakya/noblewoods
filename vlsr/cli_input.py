"""What a person or an agent typed: the chips and models a command line may name, checked before anything is simulated,
and the closest valid name for one that does not exist."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

YAML_SUFFIXES = (".yaml", ".yml", ".json")


def presets() -> List[str]:
    from vlsr.api import preset_names

    return preset_names()


def chip_specs() -> Dict[str, Path]:
    """The shipped chip specs by name (examples/chips)."""
    from vlsr._resources import resource_path

    return {path.stem: path for path in sorted(resource_path("examples", "chips").glob("*.yaml"))}


def bundled_models() -> Dict[str, Path]:
    """The shipped model configurations by name (data/models)."""
    from vlsr._resources import resource_path

    return {path.parent.name: path for path in sorted(resource_path("data", "models").glob("*/config.json"))}


def _model_aliases() -> Dict[str, List[str]]:
    from vlsr._resources import resource_path

    try:
        rows = json.loads(resource_path("data", "models", "catalog.json").read_text(encoding="utf-8"))["models"]
        return {row["id"]: [str(alias).lower() for alias in row.get("aliases") or ()] for row in rows}
    except (OSError, ValueError, KeyError, TypeError):      # the catalog only orders the suggestions
        return {}


def similar(name: str, names: Iterable[str], limit: int = 3) -> List[str]:
    """The valid names closest to a mistyped one: those that hold it, then those that share a word that is particular
    to a product (b200 in b200_class), else those that are spelled much alike. The closest spelling is first."""
    names = list(dict.fromkeys(names))
    typed = str(name).strip().lower()[:80]
    plain = re.sub(r"[^a-z0-9]", "", typed)
    if len(plain) < 2:
        return []
    flat = {known: re.sub(r"[^a-z0-9]", "", known.lower()) for known in names}

    def nearest(known: str) -> float:
        return -difflib.SequenceMatcher(None, plain, flat[known]).ratio()

    found = sorted((known for known in names if plain in flat[known]), key=nearest)
    words = [word for word in re.split(r"[^a-z0-9]+", typed) if len(word) > 2 and re.search(r"\d", word)]
    found += sorted((known for known in names if any(word in flat[known] for word in words)), key=nearest)
    if not found:
        lower = {known.lower(): known for known in reversed(names)}
        found = [lower[near] for near in difflib.get_close_matches(typed, list(lower), limit, 0.6)]
        # bandwith for bandwidth_bytes_per_s: the beginning of a longer name, misspelled
        found += [known for known in names if len(plain) > 4 and difflib.SequenceMatcher(
            None, plain, flat[known][:len(plain) + 1]).ratio() > 0.8]
    return list(dict.fromkeys(found))[:limit]


def did_you_mean(names: Iterable[str]) -> str:
    names = list(names)
    if not names:
        return ""
    return "; did you mean " + (", ".join(names[:-1]) + " or " if names[1:] else "") + names[-1] + "?"


def _suggestion(names: List[str]) -> str:
    """``did_you_mean`` in the middle of a message, or the end of the sentence."""
    return did_you_mean(names) or "."


def similar_models(name: str) -> List[str]:
    models, typed = bundled_models(), str(name).strip().lower()
    exact = [known for known, aliases in _model_aliases().items() if known in models and typed in aliases]
    stem = Path(typed).stem if typed.endswith(YAML_SUFFIXES) else typed.rpartition("/")[2]
    return list(dict.fromkeys([*exact, *similar(stem, models)]))[:3]


def similar_chips(name: str) -> List[str]:
    """Presets by name, then chip specs by path: each can be pasted back as it is."""
    stem = Path(name).stem if str(name).lower().endswith(YAML_SUFFIXES) else name
    specs = chip_specs()
    paths = [str(specs[near]) for near in similar(stem, specs)]
    near = similar(stem, presets())
    return ([*paths, *near] if stem in specs or str(name).lower().endswith(YAML_SUFFIXES) else [*near, *paths])[:3]


def check_model(ref: str) -> str:
    """The model a command line names: a file, a directory with a config.json, a bundled model's name (given back as its
    path) or a Hugging Face id. ValueError when it is none of these, or is not a JSON object."""
    from workloads.hf import is_hub_repo_id

    if not ref.strip():
        raise ValueError("the model is empty: give a config.json path, a bundled model or a Hugging Face id")
    path = Path(ref).expanduser()
    if path.is_dir():
        if not (path / "config.json").is_file():
            raise ValueError(f"model {ref}: the directory has no config.json")
        path = path / "config.json"
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, RecursionError) as error:
            raise ValueError(f"model {path}: not valid JSON: {error}") from None
        if not isinstance(data, dict):
            raise ValueError(f"model {path}: expected a JSON object, as in a Hugging Face config.json")
        text = data.get("text_config")
        if not (data.get("model_type") or "ops" in data or (isinstance(text, dict) and text.get("model_type"))):
            raise ValueError(f"model {path}: no model_type, so this is not a Hugging Face config.json")
        return ref
    if path.exists():       # a pipe: only the command itself may read it
        return ref
    models = bundled_models()
    if ref in models:
        return str(models[ref])
    if is_hub_repo_id(ref) and not ref.lower().endswith(YAML_SUFFIXES):
        return ref
    raise ValueError(f"model {ref!r} is not a file, a bundled model or a Hugging Face id (organization/name)"
                     f"{_suggestion(similar_models(ref))} Bundled models: {', '.join(models)}")


def check_local_model(ref: str, command: str) -> str:
    """``check_model`` for a command that reads the config.json itself: the file, never a Hugging Face id."""
    path = Path(check_model(ref)).expanduser()
    if path.is_dir():
        path = path / "config.json"
    if not path.exists():
        raise ValueError(f"model {ref}: {command} reads a local config.json, not a Hugging Face id; download the "
                         f"model's config.json and give its path{did_you_mean(similar_models(ref))}")
    return str(path)


def _is_file(ref: str, what: str) -> bool:
    if not ref.strip():
        raise ValueError(f"the {what} is empty: give a preset name or a YAML path")
    path = Path(ref).expanduser()
    if path.is_dir():
        raise ValueError(f"{what} {ref}: is a directory; give a YAML file")
    return path.exists()


def check_hardware(ref: str) -> None:
    """Refuse a --hw that is neither a hardware preset nor a hardware YAML."""
    from vlsr.api import _is_chip_spec, _read

    known = presets()
    if _is_file(ref, "hardware"):
        data, _ = _read(ref)
        if data and _is_chip_spec(data):
            raise ValueError(f"hardware {ref}: this is a chip spec; run it as: vlsr run MODEL {ref}")
        if data and "hardware" in data and "workload" in data:
            raise ValueError(f"hardware {ref}: this is a whole design; run it as: vlsr design {ref}")
        return
    name = Path(ref).stem if ref.endswith((".yaml", ".yml")) else ref
    if name not in known:
        raise ValueError(f"no hardware preset or file {ref!r}{_suggestion(similar(name, known))}"
                         f" Presets: {', '.join(known)}")


def check_chip(ref: str) -> None:
    """Refuse a CHIP that is neither a preset nor a chip spec, design or hardware YAML."""
    from vlsr.api import _read

    known = presets()
    if ref in known:
        return
    if _is_file(ref, "chip"):
        if not Path(ref).suffix.lower() in YAML_SUFFIXES and Path(ref).is_file():
            raise ValueError(f"chip {ref}: expected a .yaml, .yml or .json file")
        _read(ref)
        return
    near = similar_chips(ref)
    raise ValueError(f"no chip preset or file {ref!r}{_suggestion(near)} Give a chip spec, a "
                     f"design or hardware YAML, or a preset name ({', '.join(known)})")


def check_chip_spec(ref: str, model: str) -> None:
    """Refuse the CHIP of ``vlsr run MODEL CHIP`` when it is something else, and name the command that takes it."""
    from vlsr.api import _is_chip_spec, _read

    if not Path(ref).expanduser().exists() and ref in presets():
        raise ValueError(f"{ref} is a hardware preset, and vlsr run MODEL CHIP takes a chip spec YAML. Use: vlsr run "
                         f"--hw {ref} --model {model} --phase decode --batch 1 --seq 4096, or vlsr roofline {model} {ref}")
    if not _is_file(ref, "chip"):
        stem = Path(ref).stem if ref.lower().endswith(YAML_SUFFIXES) else ref
        specs = chip_specs()
        near = [str(specs[name]) for name in similar(stem, specs)] or [
            f"--hw {name}" for name in similar(stem, presets())]
        raise ValueError(f"chip spec: file not found: {ref}{_suggestion(near)} The catalog is "
                         f"examples/chips/README.md ({len(specs)} specs)")
    data, _ = _read(ref)
    if data is not None and not _is_chip_spec(data) and data.keys() & {"hardware", "workload", "format", "compute_units"}:
        raise ValueError(f"chip {ref}: this is a design or hardware YAML, not a chip spec (chip: and base:). Use vlsr "
                         f"design {ref}, or vlsr roofline {model} {ref}")


# A refusal that names an unknown word and lists the valid ones.
_UNKNOWN = re.compile(r"\b(?:unknown|invalid choice|has no (?:memory level|field|metric)|no software stack|no known)\b")
_CHOICES = re.compile(r"\b(?:choose from|registered|slots|known|profiles|have|available|allowed|supported|fields are"
                      r"|use one of|takes|has)\b[: ]")
_QUOTED = re.compile(r"'([^'\s]+)'")


# A refusal that is right but does not say what to do next, and what to do next.
_SPLITS = "other ways to split it are dp (every chip runs its own sequences), pp (by layers) and, for a model with experts, ep"
_WAYS = (
    (r"\btp: \d+ chips > (\d+) attention heads", lambda m: f"Split by tensor (tp) this model goes to {m[1]} chips at most; {_SPLITS}."),
    (r"\bpp: \d+ stages > (\d+) layers", lambda m: f"Split by layers (pp) this model goes to {m[1]} chips at most; dp and tp are other ways to split it."),
    (r"each chip needs [\d.,]+ GB of \w+ and has [\d.,]+ GB", lambda m: "Fewer sequences (--batch) or a shorter --context need less memory."),
    (r"logic needs ([\d.]+) mm² for compute, SRAM, controllers and routing, only ([\d.]+) mm² available", lambda m:
     f"It is {float(m[1]) - float(m[2]):.1f} mm² too large: take less shared SRAM (overrides: {{hardware.tiers.sram.size: 8MiB}}), fewer vector banks (compute.vector.banks_per_array) or fewer arrays "
     "(compute.arrays.count). What each takes: examples/chips/README.md, Change the arrays, the ports or the SRAM."),
    (r"macro accesses per cycle requested but only \d+ macros", lambda m: "The ports of a tier are its regions x active_banks_per_region, and there is one a macro: ask for fewer, or make the tier larger (hardware.tiers.local.size)."),
    (r"overrides\.hardware\.tiers\.\w+\.ports: 'ports' does not exist", lambda m: "The ports of a tier are its regions x active_banks_per_region, 8 bytes each."),
    (r"workload\.precision\.weights must specify floating-point weights for a quantized model", lambda m: "A quantized checkpoint is trained in BF16: add --precision weights=bf16 to vlsr roofline or vlsr rack."),
    (r"model_type '[^']*' is not supported; supported families", lambda m:
     "A model of another family cannot be priced from its config.json. A layer of it can: write it in PyTorch and give it to vlsr layer (docs/LAYER.md)."),
)


def ways_on(message: str) -> List[str]:
    """What somebody can do about a refusal that states a limit and stops there."""
    return [say(found) for pattern, say in _WAYS if (found := re.search(pattern, message))]


def with_hint(message: str) -> str:
    """``message`` with the way on after a limit, or with the closest valid name when it refuses a name and does not already suggest one."""
    if ways := [way for way in ways_on(message) if way not in message]:
        return ". ".join([message.rstrip(". "), " ".join(ways)])
    if "did you mean" in message:
        return message
    if found := re.search(r"unknown hardware reference '([^']*)'", message):
        return message.rstrip(".") + did_you_mean(similar(found[1], presets()))
    if found := re.search(r"unknown system '([^']*)'", message):
        from vlsr.design import _rate_paths, system_paths

        return message.rstrip(".") + did_you_mean(similar(found[1], [*system_paths(), *_rate_paths()]))
    if found := re.search(r"model file '([^']*)' does not exist", message):
        models = bundled_models()
        return message + did_you_mean(str(models[name]) for name in similar_models(found[1]))
    unknown = _UNKNOWN.search(message)
    if not unknown:
        return message
    typed = _QUOTED.search(message, unknown.end())
    before = list(_QUOTED.finditer(message, 0, unknown.start()))
    if before and (not typed or message[before[-1].end():unknown.start()] in ("] ", " ")):     # "['x'] unknown; choose"
        typed = before[-1]
    choices = typed and _CHOICES.search(message, typed.end())
    if not choices:
        return message
    words = [word for word in re.findall(r"[\w.\-]+", message[choices.end():]) if word != typed[1]]
    return message + did_you_mean(similar(typed[1], words, 1))


def missing_design(ref: str) -> Optional[str]:
    """What to say of a design path that does not exist; None when it does."""
    from vlsr._resources import resource_path

    path = Path(ref).expanduser()
    if path.exists():
        return None
    beside = {str(p.stem): str(p) for p in sorted(path.parent.glob("*.y*ml"))} if path.parent.is_dir() else {}
    shipped = {p.stem: str(p) for p in sorted(resource_path("examples", "design").glob("*.yaml"))}
    stem = path.stem if path.suffix in YAML_SUFFIXES else path.name
    near = [beside[name] for name in similar(stem, beside)] + [shipped[name] for name in similar(stem, shipped)]
    return f"{ref}: No such file or directory{did_you_mean(list(dict.fromkeys(near))[:3])}"


def option_hint(typed: Iterable[Any], options: Iterable[str]) -> str:
    """The closest option to the first unknown one on a command line."""
    word = next((str(item).partition("=")[0] for item in typed if str(item).startswith("--")), "")
    return did_you_mean(difflib.get_close_matches(word, list(options), 1, 0.75)) if word else ""
