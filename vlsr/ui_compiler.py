"""Compile a plain-language question into a workbench configuration.

Contract: compile first (always return a runnable configuration), flag on impact (every field the prompt did not
state is listed as inferred, with alternatives where the choice moves the answer), never silent (anything the prompt
asks for that the model cannot represent is returned in ``unmodeled_constraints``, not dropped).

A deterministic rule-based parser handles preset switches, models, batch, context, parallelism, precision, the
matrix-array logic knobs, weight prefetch and sweep requests with no API key. With a key (OpenAI, Anthropic or Google),
a language model proposes the patch instead and the same validation runs on it; if the call fails the rules answer.
"""
from __future__ import annotations

import copy
import functools
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlsr.model_import import bundled_model, find_reference, imported_models
from vlsr.spec import load_yaml, parse_bytes
from vlsr.ui_engine import (CHIP_WORKLOAD_KEYS, CONTEXTS, FORMAT_ALIASES, FORMAT_LABELS, KNOB_LABELS, LOGIC_OPTIONS,
                            MODELS, POWERS_OF_TWO, PRECISION_ROLES, diff_lines, flatten, get_path, is_chip,
                            matrix_formats, _drop_prefetch, _memory_levels, hardware_presets, model_list, preset_ids,
                            resolve, retarget_prefetch, set_path, with_value, _PRESETS_ROOT, model_path)
from workloads.hub import HubReferenceError, parse_hub_reference

DEFAULT_CONFIG: Dict[str, Any] = {
    "hardware": {"extends": "fabric_hbm"},
    "workload": {"model": "qwen3_8b", "phase": "decode", "batch": 1, "context": 4096, "parallelism": {"tp": 4}},
}

MAX_PROMPT_BYTES = 8 * 1024      # a question, not a document
MAX_NUMBER_CHARS = 16            # a longer run of digits is no setting; it is reported, not read
MAX_LEFTOVERS = 20               # unrecognized settings reported one by one; the rest are counted
MAX_CLAUSE_CHARS = 200           # how much of the prompt one report quotes
# A number in a prompt. It starts only at the head of a digit run and is bounded, so a long run of digits is read once
# (and is reported as unrecognized rather than cut to a value the question did not state).
_PROMPT_NUM = r"((?<!\d)\d[\d,\.]{0,15}(?!\d)[km]?)"
_PROMPT_INT = r"((?<!\d)\d{1,9}(?!\d))"

# "4 chips" after a product's name counts chips; it is not the product's version ("trainium 4 chips").
_NOT_A_COUNT = r"(?!\s*(?:chips?|devices?|gpus?|accelerators?|ranks?)\b)"

# (pattern, preset id, label). Matched in the order they appear in the prompt; the first is the active choice.
HARDWARE_PATTERNS: Tuple[Tuple[str, str, str], ...] = (
    (r"direct[- ]?bond\w*|hybrid[- ]bond\w*|stacked dram|3d[- ]?dram|direct[- ]dram|dram on logic",
     "fabric_direct_dram", "Direct-bonded DRAM"),
    (r"wafer[- ]?scale|\bwafer\b", "fabric_wafer_sram", "Wafer-scale SRAM"),
    (r"hybrid cache", "fabric_hbm_hybrid_cache", "HBM3 + hybrid cache"),
    (r"in[- ]package hbm\d?e?|\bhbm\d?e? in[- ]package\b", "fabric_hbm_in_package", "In-package HBM"),
    (r"speculative(?!\s*(?:expert|gather|prefetch))", "fabric_speculative", "Speculative-decode fabric"),
    (r"\bedge\b", "fabric_edge", "Edge fabric"),
    (r"\ba100s?\b", "nvidia_a100_sxm4_80gb", "NVIDIA A100"),
    (r"\bh100s?\b", "nvidia_h100_sxm", "NVIDIA H100"),
    (r"\bb200s?\b", "nvidia_b200", "NVIDIA B200"),
    (r"\bmi300x?s?\b", "amd_mi300x", "AMD MI300X"),
    (r"tpu ?v5e", "google_tpu_v5e", "TPU v5e"),
    (r"tpu ?v5p", "google_tpu_v5p", "TPU v5p"),
    (r"tpu ?v6e|trillium", "google_tpu_v6e", "TPU v6e"),
    (r"tpu ?v4\b", "google_tpu_v4", "TPU v4"),
    (rf"trainium ?2\b|trainium\b(?! ?[13]\b{_NOT_A_COUNT})", "aws_trainium2", "AWS Trainium2"),
    (rf"gaudi ?3\b|gaudi\b(?! ?[12]\b{_NOT_A_COUNT})", "intel_gaudi3", "Intel Gaudi 3"),
    (r"wse-?3|cerebras(?! ?(?:wse|cs)-?[12]\b)", "cerebras_wse3", "Cerebras WSE-3"),
    (r"\bgroq\b|\btsp\b", "groq_tsp", "Groq TSP"),
    (r"wormhole", "tenstorrent_wormhole_n150", "Tenstorrent Wormhole"),
    (r"blackhole", "tenstorrent_blackhole_p150", "Tenstorrent Blackhole"),
)
# A memory technology names a design of its own ("HBM vs SRAM") unless it describes a chip the question names ("B200
# with HBM3e"). No preset is built around the last group.
MEMORY_PATTERNS: Tuple[Tuple[str, Optional[str], str], ...] = (
    (r"\bsram\b(?! staging)", "fabric_sram_mesh", "SRAM mesh"),
    (r"\bhbm\d?e?\b", "fabric_hbm", "HBM3 fabric"),
    (r"\blpddr\d?x?\b", "fabric_edge", "Edge fabric"),
    (r"\bgddr\d?x?\b|\bddr\d\b|\bflash memory\b|\bnand\b|\bmram\b|\bre?ram\b", None, ""),
)
_MEMORY_GENERATION = re.compile(r"(?:hbm|lpddr|gddr|ddr)\d[ex]?")
_SEPARATOR = re.compile(r"\b(?:vs?|versus|against|compared?|or|and|than|to|then)\b|[,;/?]")
_ATTACHED_CHARS = 40        # how far from a chip's name its memory is still described
# Chips and versions a question can name that no preset describes: reported, never answered with a sibling.
UNBUNDLED_CHIPS = re.compile(
    r"\b(?:g[bh][23]00|h[28]00|h20|b[13]00|a800|a[34]0|a10g?|l40s?|[vp]100|mi(?:2\d\d|3[2-9]\d|4\d\d)x?|mi300[ac]|"
    r"tpu ?v(?:[1237]\w?|8\w?)|ironwood|inferentia ?\d?|"
    rf"trainium ?[13]\b{_NOT_A_COUNT}|gaudi ?[12]\b{_NOT_A_COUNT}|(?:cerebras )?(?:wse|cs)-?[12]|nvl ?\d+)s?\b", re.I)
_ARTICLE = r"(?:the\s+|an?\s+|our\s+|my\s+|its\s+)?"
_REPLACES = re.compile(rf"\b(?:from|replace|swap(?:\s+out)?|switch|change)\s+{_ARTICLE}$")
_BECOMES = re.compile(rf"\s*(?:to|with|for|by|->|→)\s*{_ARTICLE}")
_NOT_THIS = re.compile(rf"(?:\binstead of|\brather than|\bin place of|\bnot|n['’]t (?:use|do|run|want)|\bno|\bwithout)\s+{_ARTICLE}$")


def live_mentions(text: str, mentions: List[Tuple]) -> List[Tuple]:
    """The ``(start, end, ...)`` mentions a prompt asks for, in order: "from A to B" and "B instead of A" ask for B."""
    mentions = sorted(mentions, key=lambda m: m[:2])
    dropped = {m[:2] for m in mentions if _NOT_THIS.search(text[max(0, m[0] - 40):m[0]])}
    for a, b in zip(mentions, mentions[1:]):
        if _REPLACES.search(text[max(0, a[0] - 40):a[0]]) and _BECOMES.fullmatch(text[a[1]:b[0]]):
            dropped.add(a[:2])
    return [m for m in mentions if m[:2] not in dropped]


DEFAULT_ALTERNATIVES = {
    "fabric_hbm": ["fabric_direct_dram", "fabric_sram_mesh"],
    "fabric_direct_dram": ["fabric_hbm", "fabric_sram_mesh"],
    "fabric_sram_mesh": ["fabric_hbm", "fabric_wafer_sram"],
    "fabric_wafer_sram": ["fabric_sram_mesh", "fabric_hbm"],
}
PRESET_LABELS = {pid: label for _, pid, label in (*MEMORY_PATTERNS, *HARDWARE_PATTERNS) if pid}


def default_alternatives(extends: str) -> List[str]:
    """Designs of the same class to offer beside the active one: a product's are products, not a 45 nm fabric."""
    if extends in DEFAULT_ALTERNATIVES:
        return DEFAULT_ALTERNATIVES[extends]
    if extends.startswith("chip:"):
        return [pid for pid in DEFAULT_CHIPS if pid != extends and pid in preset_ids()]
    if extends.startswith("fabric_"):
        return ["fabric_hbm"]
    ready = {p["id"] for p in hardware_presets() if p.get("llm_ready")}
    return [pid for pid in ("nvidia_b200", "amd_mi300x", "nvidia_a100_sxm4_80gb") if pid != extends and pid in ready][:2]


DEFAULT_CHIPS = ("chip:nw45_vlsr_realistic", "chip:nw45_vlsr2")

# Both phases, or several models, side by side. ``ui/src/canvasPrompt.ts`` sends the same wordings here.
_BESIDE = r"\s*(?:vs?\.?|versus|and|or|against|&|/)\s*"
_OR_WITH = rf"(?:{_BESIDE}|\s+with\s+)"
_BOTH_PHASES = (rf"\bdecode{_OR_WITH}prefill\b|\bprefill{_OR_WITH}decode\b|\bboth phases\b"
                r"|\b(?:sweep|vary|across|compare)\s+(?:the\s+)?(?:two\s+)?phases?\b")
_WHICH = r"(?:(?:the|all|across|over|different|featured|bundled)\s+)*"
_SEVERAL_MODELS = rf"\b(?:sweep|vary|scan|across)\s+{_WHICH}models?\b|\bcompare\s+{_WHICH}models\b"
_BETWEEN_MODELS = re.compile(rf"\s*(?:,|;|{_BESIDE}|,\s*(?:and|or)\b)\s*")
MAX_NAMED_MODELS = 12

# A model named in a question: its family with the version and size that follow it. ``ui/src/ask.ts`` reads the same way.
_FAMILY = (r"(?<![\w.])(?:qwen|llama|mixtral|mistral|smollm|inkling|deepseek|gemma|gpt|kimi|glm|phi"
           r"|nemotron(?:[\s_-]*labs)?(?:[\s_-]*cascade)?|muse(?:[\s_-]*(?:glimmer|spark))?)"
           r"(?:[\s_-]*[krv]?\d(?:\.\d+)?(?![\w]|\.\d))?(?:[\s_-]*(?:\d+x\d+b|\d+(?:\.\d+)?b|\d{3}m)(?!\w))?"
           r"(?:[\s_-]*a\d+b(?!\w))?(?![a-z])")
_SIZE = r"(?<![\w.])\d+(?:\.\d+)?b(?!\w)"


# A variant is part of a model's name: "deepseek v4.1 pro" is not DeepSeek-V4.1-Flash.
_VARIANT = re.compile(r"[\s_-]*(?:pro|flash(?!\s*memory)|mini|ultra|lite|nano|turbo|air|coder|spark)(?![\w])", re.I)


def _alias_pattern(alias: str) -> str:
    parts = re.sub(r"([a-z])(?=\d)", r"\1 ", alias.lower()) if re.match(r"[a-z]{3}", alias) else alias.lower()
    return r"(?<![\w.])" + r"[\s_-]*".join(map(re.escape, parts.split())) + r"(?!\w|\.\d)"


def find_model(text: str) -> Tuple[Optional[str], Optional[str], List[Tuple[int, int]]]:
    """(bundled model id, name of a model that is not bundled, spans read) of the first model a question names.

    Another size or version of a bundled family is reported, never answered with the size that is bundled.
    """
    models = [*MODELS, *imported_models()]
    named = find_reference(text)
    if named is not None:       # a Hugging Face name or link says exactly which model, whatever else the text contains
        try:
            ref = parse_hub_reference(named[0])
        except HubReferenceError:
            return None, named[0], [named[1]]
        model = bundled_model(ref, models)
        return (model["id"], None, [named[1]]) if model else (None, named[0], [named[1]])
    hits = [(m.start(), m.end(), model["id"]) for model in models for name in (model["id"], *model["aliases"])
            for m in re.finditer(_alias_pattern(name), text, re.I)]
    mentions = [m.span() for m in re.finditer(_FAMILY, text, re.I)]
    for start, end in mentions:
        cover = [h for h in hits if h[0] <= start and h[1] >= end]
        if not cover:
            end += re.match(r"(?:\.?\w)*", text[end:]).end()      # the rest of an id such as llama3_3_70b
            return None, text[start:end].strip(), [(start, end)]
        size = next((s for s in re.finditer(_SIZE, text, re.I)
                     if not any(h[0] <= s.start() < h[1] for h in hits)
                     and not any(a <= s.start() < b for a, b in mentions)), None)
        if size:
            return None, f"{text[start:end].strip()} {size.group()}", [(start, end), size.span()]
        best = max(cover, key=lambda h: h[1] - h[0])
        if variant := _VARIANT.match(text, best[1]):
            return None, text[best[0]:variant.end()].strip(), [(best[0], variant.end())]
        return best[2], None, [best[:2]]
    if not hits:
        return None, None, []
    best = min(hits, key=lambda h: (h[0], h[0] - h[1]))
    return best[2], None, [best[:2]]


MAX_MODELS = 4              # models read from one prompt
_NAMES_A_MODEL = re.compile(_FAMILY + r"|glimmer", re.I)
_OTHER_SIZE = re.compile(r"\s*(?:vs\.?|versus|against|or|and|to|with|,|/)\s*", re.I)


def find_models(text: str) -> List[Tuple[int, int, Optional[str], Optional[str]]]:
    """Every model a question names, in order, as (start, end, bundled id, name when it is not bundled).

    The first is ``find_model``'s. A later word counts only when it names a family ("vs qwen4"), or a size right after
    another model ("llama 8b vs 70b"): "mixtral moe" is one model.
    """
    found: List[Tuple[int, int, Optional[str], Optional[str]]] = []
    rest, one_reference = text, find_reference(text) is not None
    while len(found) < MAX_MODELS:
        model, unknown, spans = find_model(rest)
        if not spans:
            break
        start, end = spans[0]
        after = max((f[1] for f in found if f[1] <= start), default=None)
        if not found or _NAMES_A_MODEL.match(text, start) or (
                after is not None and _OTHER_SIZE.fullmatch(text[after:start])):
            found.append((start, end, model, unknown))
        for a, b in spans:
            rest = rest[:a] + "#" * (b - a) + rest[b:]
        if one_reference:
            break
    return sorted(found, key=lambda f: f[:2])


def unbundled_reason(name: str) -> str:
    if "/" in name:
        return f"{name} is not among the models here; import it from the Model menu first"
    family = re.match(r"[a-z]+", name.lower())
    kin = [m["name"] for m in MODELS if family and m["name"].lower().startswith(family.group())]
    return f"{name} does not name a bundled model" + (
        f"; bundled: {', '.join(kin)}" if kin else "; choose one from the Model menu")


_NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)(k|m)?"
MAX_RANKS = 1024            # a rack is 72; a preset that installs fewer says so when it is evaluated
_SETTINGS = {
    "workload.batch": (r"batch(?:\s*size)?|bs", 1024),
    "workload.context": (r"context(?:\s*(?:length|window))?|ctx|seq(?:uence)?\s*len(?:gth)?", 1048576),
    "workload.parallelism.tp": (r"tp|tensor[- ]parallel(?:ism)?", MAX_RANKS),
    "workload.parallelism.pp": (r"pp|pipeline[- ]parallel(?:ism)?|pipeline stages?", 64),
}


def find_settings(text: str) -> Tuple[Dict[str, Tuple[int, Tuple[int, int]]], List[Tuple[str, Tuple[int, int]]]]:
    """Batch, context and rank counts in either word order ("batch 16 context 4096", "4k context 16 batch").

    Each number is read once. Whichever order the question opens with is tried first, so "batch 16 context 4096" is
    never read as a context of 16. Returns {path: (value, span)} and [(message, span)] for values out of range.
    """
    names = "|".join(name for name, _ in _SETTINGS.values())
    before = rf"(?<![\w.-]){_NUMBER}[\s-]*(?:tokens?\s*(?:of\s*)?)?(?:%s)\b"
    after = rf"\b(?:%s)\s*(?:of|=|:|is|at|(?:back |up |down )?to)?\s*{_NUMBER}(?![\w.]|,\d|\s*(?:to|-|–|through|\.\.)\s*\d)"
    first = re.search(rf"\b(?:{names})\b|(?P<number>{before % names})", text, re.I)
    orders = [before, after] if first and first.group("number") else [after, before]
    found: Dict[str, Tuple[int, Tuple[int, int]]] = {}
    errors, used = [], []
    for order in orders:
        for path, (name, limit) in _SETTINGS.items():
            if path in found or any(path == e[2] for e in errors):
                continue
            for m in re.finditer(order % name, text, re.I):
                if any(a < m.end() and m.start() < b for a, b in used):
                    continue
                if len(m.group(1)) > MAX_NUMBER_CHARS:
                    continue            # _leftovers reports it
                used.append(m.span())
                value = _value(m.group(1) + (m.group(2) or ""))
                if 1 <= value <= limit:
                    found[path] = (value, m.span())
                else:
                    errors.append((f"{KNOB_LABELS.get(path, path)} must be between 1 and {limit:,}", m.span(), path))
                break
    return found, [e[:2] for e in errors]


UNMODELED = (
    (r"(?:\b2:4\s*)?(?:structured\s*)?(?:sparsity|\bsparse\b)", "Structured sparsity", "Sparse tensor-core peaks are not modelled; dense rates are used."),
    (r"liquid|immersion|cold plate", "Cooling technology", "Cooling enters only as the power-density budget "
     "(thermal.max_w_per_mm2) or a HotSpot stack; the named cooling hardware is not modelled."),
    (r"\byield\b", "Yield", "Yield enters only the cost estimate's scenarios."),
    (r"\bprice\b|\$\d|dollars?", "Price", "Cost per token is an amortized hardware-plus-energy estimate, not a "
     "market price."),
    (r"\bslo\b|p99|tail latency", "Latency SLO", "Tail-latency service objectives are not checked by the workbench; "
     "the step time is reported."),
    (r"training|backward|fine[- ]?tun", "Training", "The workbench evaluates inference (prefill/decode) points."),
)

# "double the batch", "2x the context", "half the chips": a change to the design in hand.
_FACTORS = {"doubl": 2, "twice": 2, "tripl": 3, "quadrupl": 4, "hal": 0.5}
_FACTOR = (r"(?P<factor>\b(?:doubl(?:e|es|ed|ing)|twice|tripl(?:e|es|ed|ing)|quadrupl(?:e|es|ed|ing)|halv(?:e|es|ed|ing)|half)\b"
           r"|(?<![\w.])\d{1,4}(?:\.\d{1,3})?\s?[x×](?=\s+(?:the|our|my|its|as|more)\b|\s+(?:batch|context|sram)))")
_OF = r"(?:\s+as\s+(?:many|much)|\s+more)?\s+(?:(?:the|our|my|its)\s+)?(?:(?:number|amount|size)\s+of\s+)?"
_CHIPS = r"chips?|devices?|gpus?|accelerators?|ranks?"
_SCALED = (("workload.batch", r"batch(?:\s*size)?|bs"),
           ("workload.context", r"context(?:\s*(?:length|window))?|ctx|seq(?:uence)?\s*len(?:gth)?"),
           ("chips", rf"(?:{_CHIPS})(?:\s*count)?"),
           ("workload.parallelism.tp", _SETTINGS["workload.parallelism.tp"][0]),
           ("workload.parallelism.pp", _SETTINGS["workload.parallelism.pp"][0]))
_ON_DIE = r"(?:on[- ](?:chip|die)\s+|shared\s+)?"
_NOT_CAPACITY = r"(?!\s*(?:bandwidth|speed|latency|ports?|banks?|energy|staging)\b)"
_SRAM_SCALED = re.compile(rf"{_FACTOR}{_OF}{_ON_DIE}(?P<memory>sram)\b{_NOT_CAPACITY}(?:\s*(?:capacity|size))?", re.I)
_SRAM_SIZE = re.compile(
    rf"(?<![\w.])(?P<size>\d{{1,6}}(?:\.\d{{1,3}})?)\s?(?P<unit>[kmg]i?b)\s+(?:of\s+)?{_ON_DIE}(?P<memory>sram)\b{_NOT_CAPACITY}"
    r"|\b(?P<memory2>sram)\b(?:\s*(?:capacity|size))?\s*(?:of|=|:|is|at|(?:up |down )?to)?\s*"
    r"(?P<size2>\d{1,6}(?:\.\d{1,3})?)\s?(?P<unit2>[kmg]i?b)\b(?!/)", re.I)
# "double the HBM bandwidth", "more SRAM": the memory in hand, not a design built around that memory.
_MEMORY_CHANGE = re.compile(
    rf"(?:{_FACTOR}|\b(?:more|less|fewer|bigger|larger|smaller|increase|reduce|grow|shrink|expand|lower|raise|cut)\b){_OF}"
    rf"{_ON_DIE}(?P<memory>sram|hbm\d?e?|lpddr\d?x?|dram)\b(?:\s*(?:capacity|size|bandwidth|speed|latency|stacks?|ports?|banks?))?"
    r"(?!\s*(?:chips?|designs?|fabrics?|mesh)\b)", re.I)
_RESIZE_WORD = re.compile(rf"{_FACTOR}(?![- ](?:buffer|bond))", re.I)

# Numbers that belong to model names, not to settings.
_MODEL_NUMBER = re.compile(r"qwen\s*-?\s*\d+(\.\d+)?|llama\s*-?\s*\d+(\.\d+)?|\b\d+(\.\d+)?b\b|a3b|v\d+[ep]?|\b\d{3}m\b|"
                           r"\b[a-z]+\d+[a-z]*\b|(?<!\d)\d+\s*nm|hbm\d+e?|gddr\d|lpddr\d|\b\d+[- ]?bit\b|\bfp\d+|\bint\d+|"
                           r"bf16|(?<!\d)\d+\s*[x×]\s*\d+")


def _value(text: str) -> int:
    text = text.lower().replace(",", "").strip()
    scale = 1
    if text.endswith("k"):
        scale, text = 1024, text[:-1]
    elif text.endswith("m"):
        scale, text = 1024 * 1024, text[:-1]
    return int(round(float(text) * scale))


def _range(lo: int, hi: int, base: List[int]) -> List[int]:
    lo, hi = min(lo, hi), max(lo, hi)
    values = [v for v in base if lo <= v <= hi]
    if not values or values[0] != lo:
        values = [lo] + values
    if values[-1] != hi:
        values.append(hi)
    v = lo
    out = []
    while v <= hi and len(out) < 12:
        out.append(v)
        v *= 2
    if out and out[-1] != hi and len(out) < 12:
        out.append(hi)
    return sorted(set(out if len(out) > 1 else values))


_LIST_NUM = r"(?<![\w.])\d{1,9}(?:\.\d{1,3})?[km]?(?![\w.])"
_SWEEPS = re.compile(r"\b(?:sweep|vary|scan|range|plot|curve|across|over|explore)\b")
_EDITS = re.compile(r"\b(?:change|raise|increase|bump|grow|extend|lower|reduce|decrease|drop|cut|shrink|move|go|switch|set)\b")
_COMPARES = re.compile(r"\bvs\b|\bversus\b|\bcompar")
SRAM_MACRO_BYTES = 4096
_FORMAT = (r"(?:bf16|bfloat16|fp16|half precision|fp-?8(?:_e4m3)?|int-?8|8[- ]?bit|nvfp4|mxfp4|fp-?4|int-?4|4[- ]?bit)")


def _format_name(text: str) -> str:
    text = re.sub(r"[- ]", "", text.lower())
    return {"bfloat16": "bf16", "halfprecision": "bf16", "8bit": "int8", "4bit": "int4", **FORMAT_ALIASES}.get(text, text)


def _role(word: str) -> str:
    return {"k": "kv_cache", "w": "weights", "a": "activations", "c": "compute"}[word[0]]


def _factor(word: str) -> float:
    word = word.lower()
    return next((value for stem, value in _FACTORS.items() if word.startswith(stem)), None) or float(word.rstrip("x× "))


class RuleCompiler:
    def __init__(self, prompt: str, base: Mapping[str, Any], has_current: bool):
        self.prompt = re.sub(r"\s+", " ", prompt)      # single spaces keep the optional-space patterns linear
        self.text = self.prompt.lower()
        self.base = copy.deepcopy(dict(base))
        if isinstance(self.base.get("hardware"), str):          # "hardware: fabric_hbm" names a preset
            self.base["hardware"] = {"extends": self.base["hardware"]}
        self.config = copy.deepcopy(self.base)
        self.has_current = has_current
        self.origins: Dict[str, str] = {}
        self.consumed: List[Tuple[int, int]] = []
        self.unmodeled: List[Dict[str, str]] = []
        self.sweep: Optional[Dict[str, Any]] = None
        self.notes: List[str] = []
        self.hardware_hits: List[str] = []
        self.model_hits: List[str] = []
        self.phase_hits: List[str] = []
        self.unlisted = 0
        self.chips_named: List[Tuple[int, int]] = []

    # helpers ---------------------------------------------------------------------------------------------------
    def set(self, path: str, value, origin: str = "explicit"):
        if path == "hardware.extends":
            hw = self.config.get("hardware")
            if not isinstance(hw, dict) or get_path(self.base, "hardware.extends") != value:
                # A preset switch drops design edits that belong to the previous preset's structure.
                keep = {k: v for k, v in (hw or {}).items() if k == "logic" and str(value).startswith("fabric_")} \
                    if isinstance(hw, dict) else {}
                self.config["hardware"] = {"extends": value, **keep}
            else:
                hw["extends"] = value
            self._fit_prefetch()
        else:
            set_path(self.config, path, value)
        self.origins[path] = origin

    def search(self, pattern: str):
        m = re.search(pattern, self.text, re.I)
        if m:
            self.consumed.append(m.span())
        return m

    def _free(self, span: Tuple[int, int]) -> bool:
        return not any(a < span[1] and span[0] < b for a, b in self.consumed)

    def _report(self, span: Tuple[int, int], label: str, reason: str) -> None:
        self.consumed.append(span)
        if len(self.unmodeled) >= MAX_LEFTOVERS:
            self.unlisted += 1          # _leftovers counts them
            return
        self.unmodeled.append({"text": self.prompt[span[0]:span[1]].strip(), "label": label, "reason": reason})

    def _fit_prefetch(self) -> None:
        """Prefetch between memory levels this hardware has, or say that it has none to prefetch from."""
        extends = str(get_path(self.config, "hardware.extends", ""))
        if extends.startswith("chip:") or retarget_prefetch(self.config):
            return
        _drop_prefetch(self.config)
        for path in [p for p in self.origins if p.startswith("options.weight_prefetch")]:
            del self.origins[path]
        self.unmodeled.append({"text": "weight prefetch", "label": "Not applied",
                               "reason": f"{PRESET_LABELS.get(extends, extends)} keeps its weights in on-chip SRAM; it has "
                                         "no slower memory to prefetch from"})

    # passes ----------------------------------------------------------------------------------------------------
    def run(self) -> "RuleCompiler":
        self._hardware()
        self._model()
        self._phase()
        self._scale()
        self._sweep()
        self._numbers()
        self._precision()
        self._logic()
        self._prefetch()
        self._unmodeled()
        self._leftovers()
        self._infer()
        return self

    def _hardware(self):
        named: List[Tuple[int, int, str]] = []
        for pid in preset_ids():        # a reference chip by its spec name (nw45_vlsr)
            if pid.startswith("chip:"):
                m = re.search(rf"\b{re.escape(pid[len('chip:'):])}\b", self.text, re.I)
                if m:
                    named.append((*m.span(), pid))
        for pattern, pid, _ in HARDWARE_PATTERNS:
            named += [(*m.span(), pid) for m in re.finditer(pattern, self.text, re.I)]
        self.consumed += [(start, end) for start, end, _ in named]
        self.chips_named = [(start, end) for start, end, _ in named]
        self._unbundled_chips()
        hits = list(named)
        changes = [_SRAM_SCALED, _MEMORY_CHANGE] if self.has_current or named else [_SRAM_SCALED]
        if self.has_current or named:
            changes.append(_SRAM_SIZE)
        edited = [m.span(name) for change in changes for m in change.finditer(self.text)
                  for name in ("memory", "memory2") if m.groupdict().get(name)]
        for pattern, pid, _ in MEMORY_PATTERNS:
            for m in re.finditer(pattern, self.text, re.I):
                if any(start <= m.start() < end for start, end in edited):
                    continue            # "double the SRAM" edits this design
                self.consumed.append(m.span())
                if any(start <= m.start() < end for start, end, _ in named):       # "in-package HBM"
                    continue
                owner = self._described_chip(m, named)
                if owner is None and pid:
                    hits.append((*m.span(), pid))
                self._memory_mismatch(m, owner or pid)
        if re.search(r"speculative decod", self.text):
            hits = [h for h in hits if h[2] != "fabric_speculative"] + [(-1, -1, "fabric_speculative")]
        ordered = []
        for *_, pid in live_mentions(self.text, hits):
            if pid not in ordered and pid in preset_ids():
                ordered.append(pid)
        self.hardware_hits = ordered
        if ordered:
            self.set("hardware.extends", ordered[0])

    def _described_chip(self, memory, named: List[Tuple[int, int, str]]) -> Optional[str]:
        """The named chip whose memory a mention describes ("B200 with HBM3e", "HBM3 + hybrid cache"), or None when the
        memory stands for a design of its own ("A100 vs HBM3 fabric", "compare A100 with HBM3")."""
        if re.match(r"\s*(?:fabric|design|mesh)\b", self.text[memory.end():]):
            return None
        comparing = re.search(r"\bcompar|\bvs\b|\bversus\b", self.text) and len({pid for *_, pid in named}) == 1
        for start, end, pid in sorted(named, key=lambda hit: (hit[0] > memory.start(), abs(hit[0] - memory.start()))):
            gap = self.text[end:memory.start()] if start < memory.start() else self.text[memory.end():start]
            if len(gap) <= _ATTACHED_CHARS and not _SEPARATOR.search(gap) and not (comparing and "with" in gap):
                return pid
        return None

    def _memory_mismatch(self, memory, pid: Optional[str]) -> None:
        """Report a memory the design does not use. A bare "HBM" or "SRAM" asks for no particular one."""
        word = self.prompt[memory.start():memory.end()]
        asked = _MEMORY_GENERATION.fullmatch(memory.group().lower())
        if pid is None:
            reason = f"none of our fabrics uses {word}, and it was not applied; the design keeps its own memory"
        elif not asked:
            return
        elif pid.startswith("chip:"):
            reason = f"{pid[len('chip:'):]} runs with the memory its spec states; {word} was not applied"
        else:
            used = [m.group() for _, technology in _memory_levels(pid) if (m := _MEMORY_GENERATION.match(technology))]
            if not used or asked.group() in used:
                return
            reason = f"{PRESET_LABELS.get(pid, pid)} uses {used[-1].upper().replace('E', 'e').replace('X', 'x')}; " \
                     f"{word} was not applied"
        self.unmodeled.append({"text": word, "label": "Memory not applied", "reason": reason})

    def _unbundled_chips(self) -> None:
        for m in UNBUNDLED_CHIPS.finditer(self.text):
            if any(start < m.end() and m.start() < end for start, end in self.consumed):
                continue
            self.consumed.append(m.span())
            name = self.prompt[m.start():m.end()]
            if name.lower().startswith("nvl"):
                self.unmodeled.append({"text": name, "label": "Rack not bundled",
                                       "reason": f"no bundled preset describes the {name} rack; a chip count sets the ranks, "
                                                 "and the preset's own links join them"})
                continue
            self.chips_named.append(m.span())
            self.unmodeled.append({"text": name, "label": "Chip not bundled",
                                   "reason": f"no bundled preset describes {name}; it was not replaced with another chip. "
                                             "Choose a bundled design, or add its datasheet"})

    def _model(self):
        """The model a question names, or the several it sets side by side ("Qwen4 vs Muse-Glimmer on MI300X")."""
        found = find_models(self.text)
        spans = [f[:2] for f in found]
        self.consumed.extend(spans)
        # Digits in a model name are not settings: "qwen 3 context 4096" has a context of 4096.
        self.settings_text = self.text
        for a, b in spans:
            self.settings_text = self.settings_text[:a] + "#" * (b - a) + self.settings_text[b:]
        asked = live_mentions(self.text, found)
        named: List[Tuple[int, int, str]] = []
        for a, b, model, unknown in asked:
            if unknown:
                self.unmodeled.append({"text": unknown, "label": "Model not bundled", "reason": unbundled_reason(unknown)})
                if not self.model_hits:
                    break
            elif model not in self.model_hits:
                self.model_hits.append(model)
                named.append((a, b, model))
        if not self.model_hits:
            return
        self.set("workload.model", self.model_hits[0])
        beside = [_BETWEEN_MODELS.fullmatch(self.text[a[1]:b[0]]) for a, b in zip(named, named[1:])]
        if len(self.model_hits) > 1 and (any(beside) or re.search(r"\bcompar", self.text)):
            self._sweep_over("workload.model", list(self.model_hits))

    def _phase(self):
        named = [(*m.span(), "prefill" if m.group() == "prefill" else "decode")
                 for m in re.finditer(r"\bprefill\b|(?<!speculative )\bdecod(?:e|ing)\b", self.text)]
        asked = [phase for *_, phase in live_mentions(self.text, named)]
        self.consumed += [m[:2] for m in named]
        if named and not asked:             # "not prefill" leaves decode
            asked = ["decode" if named[0][2] == "prefill" else "prefill"]
        if asked:
            comparing = bool(_COMPARES.search(self.text) or re.search(_BOTH_PHASES, self.text))
            self.phase_hits = list(dict.fromkeys(asked))
            if len(self.phase_hits) > 1 and comparing:
                self._sweep_over("workload.phase", ["decode", "prefill"])
            elif len(self.phase_hits) > 1:
                self.phase_hits = ["prefill"]
                at = next(m[:2] for m in named if m[2] == "decode")
                self._report(at, "One phase at a time", "a design runs one phase; prefill was applied. Ask to compare "
                                                        "prefill vs decode, or for decode on its own")
            self.set("workload.phase", self.phase_hits[0])
        elif self.search(_BOTH_PHASES):
            self._sweep_over("workload.phase", ["decode", "prefill"])
            self.set("workload.phase", "decode")
        elif self.search(r"time[- ]to[- ]first[- ]token|\bttft\b|prompt processing"):
            self.set("workload.phase", "prefill")
        elif self.search(r"\bdecode\b|\bdecoding\b|generation|tokens?/s|tok/s"):
            self.set("workload.phase", "decode")

    def _scale(self):
        """Settings stated against their current value: "double the batch", "2x the chips", "halve the SRAM"."""
        for m in _SRAM_SCALED.finditer(self.text):
            self._resize_sram(m.span(), factor=_factor(m.group("factor")))
        for m in _SRAM_SIZE.finditer(self.text):
            if self._free(m.span("size" if m.group("size") else "size2")):
                size, unit = m.group("size") or m.group("size2"), m.group("unit") or m.group("unit2")
                self._resize_sram(m.span(), size=float(size) * 1024 ** " kmg".index(unit[0].lower()))
        if self.has_current or self.chips_named:
            for m in _MEMORY_CHANGE.finditer(self.text):
                if self._free(m.span()):
                    self._report(m.span(), "Memory not resized",
                                 "a prompt sets the SRAM capacity (\"double the SRAM\", \"SRAM to 8 MB\"); other memory "
                                 "settings are edited in the design file")
        for path, name in _SCALED:
            scaled = [(m, _factor(m.group("factor"))) for m in re.finditer(rf"{_FACTOR}{_OF}(?:{name})\b", self.text, re.I)]
            scaled += [(m, 0.5) for m in re.finditer(rf"\b(?:{name})\s+(?:in|by)\s+half\b", self.text, re.I)]
            for m, factor in scaled:
                if not self._free(m.span()):
                    continue
                target = "workload.parallelism.tp" if path == "chips" else path
                limit = _SETTINGS[target][1]
                current = get_path(self.config, target, 1)
                value = current * factor if isinstance(current, (int, float)) else 0
                if value != int(value) or not 1 <= value <= limit:
                    self._report(m.span(), "Not applied", f"{KNOB_LABELS[target]} is {current}; the change must give a whole "
                                                          f"number between 1 and {limit:,}")
                    continue
                self.consumed.append(m.span())
                self.set(target, int(value))
        for m in _RESIZE_WORD.finditer(self.text):
            loose = m.group().startswith(("half", "twice")) and not re.match(r"\s+(?:the|as|of)\b", self.text[m.end():])
            if self._free(m.span()) and not m.group()[0].isdigit() and not loose:
                end = min([i for i in (self.text.find(c, m.end()) for c in ",;.") if i >= 0] or [len(self.text)])
                self._report((m.start(), min(end, m.end() + _ATTACHED_CHARS)), "Not applied",
                             "only batch, context, chip count and SRAM capacity can be scaled from their current value")

    def _resize_sram(self, span: Tuple[int, int], factor: Optional[float] = None, size: Optional[float] = None) -> None:
        """Set the capacity of the fabric's shared SRAM tier, as ``hardware.tiers`` merges it into the preset."""
        extends = str(get_path(self.config, "hardware.extends", ""))
        tiers = get_path(self.config, "hardware.tiers")
        tiers = copy.deepcopy(tiers) if isinstance(tiers, list) else []
        preset = {name: capacity for name, technology, capacity in _preset_tiers(extends) if technology == "sram"}
        entry = next((t for t in tiers if isinstance(t, dict) and t.get("name") == "sram"), None)
        if not extends.startswith("fabric_") or "sram" not in preset:
            self._report(span, "Not applied", f"{PRESET_LABELS.get(extends, extends or 'this design')} describes a fixed product; "
                                              "SRAM capacity is set on the 45 nm fabric presets (fabric_*)")
            return
        if size is None:
            stated = (entry or {}).get("size")
            size = (parse_bytes(stated) if stated is not None else preset["sram"]) * factor
        if size < SRAM_MACRO_BYTES or size % SRAM_MACRO_BYTES:
            self._report(span, "Not applied", "SRAM capacity must be a whole number of 4 KB macros")
            return
        if entry is None:
            tiers.append(entry := {"name": "sram"})
        entry["size"] = _size_text(int(size))
        self.consumed.append(span)
        self.set("hardware.tiers", tiers)

    def _sweep_over(self, path: str, values: List[Any]) -> None:
        if self.sweep and self.sweep["param"] != path:
            kept, dropped = KNOB_LABELS[path], KNOB_LABELS[self.sweep["param"]]
            self.unmodeled.append({"text": dropped, "label": "One setting is swept at a time",
                                   "reason": f"this sweep is over {kept.lower()}; {dropped.lower()} keeps one value"})
        self.sweep = {"param": path, "values": values}

    def _sweep(self):
        several = self.search(_SEVERAL_MODELS)
        if several:
            # "all models" is every bundled one, and "all featured models" still the featured ones.
            every = re.search(r"\ball\b", several.group()) and "featured" not in several.group()
            self._sweep_over("workload.model", [m["id"] for m in MODELS if every or m.get("featured")])
            return
        num = _PROMPT_NUM
        params = (("workload.batch", r"batch(?:\s*sizes?)?|\bbs\b", POWERS_OF_TWO + [128, 256]),
                  ("workload.context", r"context(?:\s*(?:length|window|lengths))?|sequence length|seq(?:uence)? len",
                   CONTEXTS),
                  ("workload.parallelism.tp", r"\btp\b|tensor[- ]parallel(?:ism)?|chips|devices|gpus|ranks", [1, 2, 4, 8, 16]))
        to = r"\s*(?:up to|to|-|–|—|through|\.\.)\s*"
        for path, name, base in params:
            limit = _SETTINGS[path][1]
            m = (self.search(rf"(?:{name})\s*(?:of|=|:)?\s*(?:from\s*)?{num}{to}{num}")
                 or self.search(rf"(?:{name})\s*between\s*{num}\s*(?:and|to)\s*{num}")
                 or self.search(rf"(?:from\s*)?{num}{to}{num}\s*(?:tokens?\s*(?:of\s*)?)?(?:{name})"))
            if m:
                lo, hi = _value(m.group(1)), _value(m.group(2))
                if not (1 <= lo <= limit and 1 <= hi <= limit):
                    self._report(m.span(), "Not applied", f"{KNOB_LABELS[path]} must be between 1 and {limit:,}")
                    return
                if _EDITS.search(self.text[:m.start()]) and not _SWEEPS.search(self.text):
                    self.set(path, hi)              # "raise context from 4k to 32k" is an edit
                    continue
                values = _range(lo, hi, base)
                self._sweep_over(path, values)
                self.set(path, values[0], "explicit")
                return
            verb = rf"(?:sweep|vary|scan|across|over)\s+(?:the\s+)?(?:{name})\s*"
            settings = "|".join(words for words, _ in _SETTINGS.values())
            m = self.search(rf"{verb}(?:of|=|:|at|over|in)?\s*[\[(]?\s*"
                            rf"(?P<list>{_LIST_NUM}(?:\s*(?:,\s*and|,|/|and|\s)\s*{_LIST_NUM}(?!\s*(?:{settings})\b)){{1,15}})")
            if m:
                values = sorted({_value(v) for v in re.findall(_LIST_NUM, m.group("list"))})
                if len(values) > 1 and 1 <= values[0] and values[-1] <= limit:
                    self.sweep = {"param": path, "values": values}
                    self.set(path, values[0])
                else:
                    self._report(m.span(), "Not applied", f"{KNOB_LABELS[path]} must be between 1 and {limit:,}")
                return
            m = self.search(rf"{verb}up to\s*{num}")
            if m and 1 <= (hi := _value(m.group(1))) <= limit:
                values = _range(min(base[0], hi), hi, base)
                self.sweep = {"param": path, "values": values}
                self.set(path, values[0])
                return
            if re.search(rf"(?:sweep|vary|across|over|scan)\s+(?:the\s+)?(?:{name})", self.text):
                self.search(rf"(?:sweep|vary|across|over|scan)\s+(?:the\s+)?(?:{name})")
                values = {"workload.batch": POWERS_OF_TWO, "workload.context": CONTEXTS,
                          "workload.parallelism.tp": [1, 2, 4, 8]}[path]
                self._sweep_over(path, values)
                return
        m = self.search(r"(?:sweep|vary|across)\s+(?:the\s+)?(fold pipelining|weight load mode|hit rate)")
        if m:
            key = {"fold pipelining": "hardware.logic.fold_pipelining",
                   "weight load mode": "hardware.logic.weight_load_mode",
                   "hit rate": "options.weight_prefetch.hit_rate"}[m.group(1)]
            values = LOGIC_OPTIONS.get(key.rsplit(".", 1)[-1]) or [0.6, 0.8, 1.0]
            self._sweep_over(key, values)

    def _numbers(self):
        num = _PROMPT_NUM
        sweep_param = (self.sweep or {}).get("param")
        found, errors = find_settings(self.settings_text)
        for path, (value, span) in found.items():
            if path != sweep_param:
                self.set(path, value)
                self.consumed.append(span)
        for message, (a, b) in errors:
            self.consumed.append((a, b))
            self.unmodeled.append({"text": self.prompt[a:b], "label": "Not applied", "reason": message})
        if "workload.batch" not in found and sweep_param != "workload.batch":
            m = self.search(rf"\b{num}\s*(?:concurrent\s*)?(?:requests|users|sequences|streams)\b")
            if m:
                self.set("workload.batch", _value(m.group(1)))
        if sweep_param != "workload.parallelism.tp":
            self._chip_count("workload.parallelism.tp" in found)

    def _chip_count(self, tp_stated: bool) -> None:
        """"8 chips", "8-gpu", "8x B200", "8 B200s", "B200 x8": the ranks a design runs on."""
        counts = [(m.span(), m.group(1)) for m in re.finditer(
            rf"(?<![\w.]){_PROMPT_NUM}(?:[- ]?way tensor|[\s-]*(?:{_CHIPS})\b)", self.settings_text)]
        counts += [(m.span(), m.group(1)) for m in re.finditer(
            rf"\b(?:{_CHIPS})(?:\s*count)?\s*(?:=|:|to)\s*{_PROMPT_NUM}(?![\w.])", self.settings_text)]
        for start, end in self.chips_named:
            before = re.search(rf"(?<![\w.]){_PROMPT_NUM}\s*[x×]?\s*(?:(?:nvidia|amd|google|intel|aws)\s+)?$",
                               self.settings_text[max(0, start - _ATTACHED_CHARS):start])
            after = re.match(rf"\s*[x×]\s*{_PROMPT_NUM}(?![\w.])", self.settings_text[end:end + _ATTACHED_CHARS])
            if before:
                offset = max(0, start - _ATTACHED_CHARS)
                counts.append(((offset + before.start(), offset + before.end()), before.group(1)))
            if after:
                counts.append(((end + after.start(), end + after.end()), after.group(1)))
        applied: Optional[int] = None
        for span, text in sorted(counts):
            if not self._free(span):
                continue
            chips, pp = _value(text), get_path(self.config, "workload.parallelism.pp", 1) or 1
            tp = get_path(self.config, "workload.parallelism.tp", 1)
            if not 1 <= chips <= MAX_RANKS:
                self._report(span, "Not applied", f"a chip count must be between 1 and {MAX_RANKS:,}")
            elif applied not in (None, chips):
                self._report(span, "Not applied", f"the design runs on one chip count; {applied} was applied")
            elif tp_stated and chips != tp * pp:
                self._report(span, "Not applied", f"the stated parallelism runs on {tp * pp} ranks; it was kept")
            elif chips % pp:
                self._report(span, "Not applied", f"{chips} chips cannot be split over {pp} pipeline stages")
            else:
                applied = chips
                self.consumed.append(span)
                if not tp_stated:
                    self.set("workload.parallelism.tp", chips // pp)

    def _precision(self):
        fmt = _FORMAT
        fabric = str(get_path(self.config, "hardware.extends", "")).startswith("fabric_")
        role = r"kv[- ]cache|kv(?![- ]cache)|weights?|activations?|compute|computation"
        more = rf"(?:\s*(?:,\s*and|,|and|&|/)\s*(?:the\s+)?(?:{role}))+"
        # "fp4 weights, kv cache fp8": a list ends before a role that is followed by a format of its own.
        orders = [rf"\b(?P<format>{fmt})\s+(?:for\s+)?(?:the\s+)?"
                  rf"(?P<roles>(?:{role})(?:{more}(?!\s*(?:in|to|at|as|=|:)?\s*\b{fmt}\b))?)\b",
                  rf"\b(?P<roles>(?:{role})(?:{more})?)\s*(?:in|to|at|as|is|=|:)?\s*(?:in\s+)?(?P<format>{fmt})\b"]
        # Whichever comes first, the format or what it applies to, orders the rest: "weights fp4 kv cache fp8".
        first = re.search(rf"\b(?:(?P<format>{fmt})|{role})\b", self.text)
        if first and not first.group("format"):
            orders.reverse()
        for order in orders:
            start = 0
            while m := re.compile(order).search(self.text, start):
                if not self._free(m.span()):
                    start = m.start() + 1       # the rest of an overlapping match may still be unread
                    continue
                start = m.end()
                named = re.findall(role, m.group("roles"))
                self._format(tuple(dict.fromkeys(_role(word) for word in named)), _format_name(m.group("format")), m)
        bare = [(*m.span(), m) for m in re.finditer(rf"\b{fmt}\b", self.text) if self._free(m.span())]
        asked = live_mentions(self.text, bare)
        self.consumed += [b[:2] for b in bare if b not in asked]
        if asked:
            m = asked[0][2]
            name = _format_name(m.group())
            # The fabrics always read a bare format as the weights'; a product computes in it end to end. INT4 is a
            # storage format where no matrix unit computes in it.
            weights_only = (fabric and name in ("int8", "bf16")) or (
                name == "int4" and name not in matrix_formats(self.config))
            self._format(("weights",) if weights_only else PRECISION_ROLES, name, m)
        for m in re.finditer(r"\b(?:fp|bf|int|uint|nf)-?\d+\w*|\b\d{1,3}[- ]bit\b", self.text):
            if self._free(m.span()):
                known = _format_name(m.group()) in FORMAT_LABELS
                self._report(m.span(), "Precision", "one format is applied to a design at a time; say what this one is for, "
                             "as in \"fp4 weights and fp8 kv cache\"" if known else
                             f"the workbench does not offer {m.group()}; it was not applied")
        self._match_compute(fabric)

    def _match_compute(self, fabric: bool) -> None:
        """FP8 and FP4 operands convert only to some compute formats. Where the question left the compute format open,
        choose one that reads them, and flag it."""
        stated = get_path(self.config, "workload.precision")
        if fabric or is_chip(self.config) or not isinstance(stated, dict) or not any(
                self.origins.get(f"workload.precision.{role}") for role in PRECISION_ROLES):
            return
        blocks = ("fp8_e4m3", "nvfp4", "mxfp4")
        compute = next((stated[role] for role in ("compute", "activations") if stated.get(role) in blocks), None)
        if compute:
            wanted = dict.fromkeys(PRECISION_ROLES, compute)
        elif stated.get("kv_cache") in blocks and not {"compute", "activations"} & set(stated):
            fp8 = stated.get("weights") in blocks and "fp8_e4m3" in matrix_formats(self.config)
            wanted = dict.fromkeys(("activations", "compute"), "fp8_e4m3" if fp8 else "bf16")
        else:
            return
        for role, name in wanted.items():
            if role not in stated:
                self.set(f"workload.precision.{role}", name, "inferred")

    def _format(self, roles, name: str, match):
        computes = matrix_formats(self.config)
        fabric = str(get_path(self.config, "hardware.extends", "")).startswith("fabric_")
        label = FORMAT_LABELS.get(name, name)
        if is_chip(self.config):
            reason = "a reference chip runs in the formats its spec states"
        elif computes and name not in computes and "compute" in roles + ("compute",) * ("activations" in roles):
            reason = (f"this hardware computes in {', '.join(FORMAT_LABELS[f] for f in FORMAT_LABELS if f in computes)}; "
                      f"{label} was not applied")
        elif fabric and name in ("nvfp4", "mxfp4"):
            reason = "the characterized fabrics have no converter for block floating point"
        elif fabric and (name == "fp8_e4m3" or "kv_cache" in roles and name not in ("bf16", "int8")):
            reason = f"the characterized fabrics have no {label} converter for this; {label} was not applied"
        else:
            for role in roles:
                self.set(f"workload.precision.{role}", name)
            self.consumed.append(match.span())
            return
        self._report(match.span(), "Precision", reason)

    def _logic(self):
        fabric = str(get_path(self.config, "hardware.extends", "")).startswith("fabric_")
        edits = []
        if self.search(r"double[- ]buffer\w*"):
            edits.append(("fold_pipelining", "double_buffered"))
        elif self.search(r"(?:fully[- ])?pipelined folds?|fold[- ]pipelin\w*|pipelin\w* (?:the )?folds?"):
            edits.append(("fold_pipelining", "pipelined"))
        if self.search(r"broadcast (?:weight )?load\w*|weight[- ]load broadcast|broadcast weights"):
            edits.append(("weight_load_mode", "broadcast"))
        m = self.search(_PROMPT_INT + r"\s*rows?\s*per\s*cycle")
        if m:
            edits.append(("weight_load_rows_per_cycle", int(m.group(1))))
        if self.search(r"accumulator (?:for )?partial[- ]sums?|partial[- ]sums? (?:in|on) (?:the |an )?accumulator"):
            edits.append(("partial_sum_unit", "accumulator"))
        m = self.search(_PROMPT_INT + r"\s*vector banks?(?: per array)?")
        if m:
            edits.append(("vector_banks_per_array", int(m.group(1))))
        if self.search(r"split[- ]reduction"):
            edits.append(("split_reduction", True))
        m = self.search(rf"{_PROMPT_INT}\s*(?:matrix\s*)?arrays\b|array[_ ]count\s*(?:of|=|:)?\s*{_PROMPT_INT}")
        if m:
            edits.append(("array_count", int(m.group(1) or m.group(2))))
        m = self.search(_PROMPT_INT + r"\s*[x×]\s*\1\s*(?:bf16\s*)?(?:mesh|array|systolic)")
        if m:
            edits.append(("matrix_rows", int(m.group(1))))
        for key, value in edits:
            if fabric:
                self.set(f"hardware.logic.{key}", value)
            else:
                self.unmodeled.append({"text": f"{KNOB_LABELS.get('hardware.logic.' + key, key)} = {value}",
                                       "reason": "Matrix-array logic knobs apply to the 45 nm fabric presets "
                                                 "(fabric_*); this preset describes a fixed product."})

    def _prefetch(self):
        prefetch = self.search(r"weight[- ]prefetch\w*|prefetch(?:ing)? (?:the )?(?:weights|experts)|expert prefetch")
        speculate = self.search(r"speculat\w* (?:expert|gather|prefetch)\w*|prefetch\w* speculat\w*")
        hit = self.search(r"hit[- ]rate\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?")
        demand = self.search(r"demand[- ](?:speculation|fetch|mode)")
        if self.search(r"(?:no|without|disable\w*) (?:weight )?prefetch"):
            self.set("options.weight_prefetch", None)
            return
        if prefetch or speculate or hit or demand:
            if speculate or hit:
                self.set("options.weight_prefetch.speculate_gathers", True)
            else:
                current = get_path(self.config, "options.weight_prefetch")
                if not isinstance(current, dict):
                    set_path(self.config, "options.weight_prefetch", {"source": "hbm", "staging": "sram"})
                self.origins["options.weight_prefetch"] = "explicit"
            if hit:
                value = float(hit.group(1))
                value = value / 100 if hit.group(2) or value > 1 else value
                self.set("options.weight_prefetch.hit_rate", min(1.0, max(0.01, value)))
            if demand:
                self.set("options.weight_prefetch.speculation", "demand")
            self._fit_prefetch()

    def _unmodeled(self):
        for pattern, label, reason in UNMODELED:
            m = re.search(pattern, self.text, re.I)
            if m:
                self.consumed.append(m.span())
                self.unmodeled.append({"text": self.prompt[m.start():m.end()], "label": label, "reason": reason})

    def _leftovers(self):
        """Never silent: any number the parser did not use is reported."""
        model_spans = [m.span() for m in _MODEL_NUMBER.finditer(self.text)]
        unread = 0
        for m in re.finditer(r"\d[\d,\.]*\s*[a-z%/]*", self.text):
            start, end = m.span()
            if any(s <= start < e for s, e in self.consumed + model_spans):
                continue
            unread += 1
            if unread > MAX_LEFTOVERS:
                continue
            left = max(self.prompt.rfind(",", 0, start), self.prompt.rfind(";", 0, start)) + 1
            right = min([i for i in (self.prompt.find(",", end), self.prompt.find(";", end)) if i >= 0]
                        or [len(self.prompt)])
            if right - left > MAX_CLAUSE_CHARS:      # quote the number's surroundings, not the whole clause
                left = max(left, start - MAX_CLAUSE_CHARS // 2)
                right = min(right, left + MAX_CLAUSE_CHARS)
            window = self.prompt[left:right].strip()
            self.unmodeled.append({"text": window, "label": "Unrecognized setting",
                                   "reason": f"'{m.group(0).strip()[:MAX_CLAUSE_CHARS]}' was not mapped to any configuration "
                                             f"field and was not applied."})
        if more := max(0, unread - MAX_LEFTOVERS) + self.unlisted:
            self.unmodeled.append({"text": f"{more} more {'settings' if self.unlisted else 'numbers'}", "label": "Unrecognized settings",
                                   "reason": "not mapped to any configuration field and not applied; ask about one "
                                             "design at a time"})

    def _infer(self):
        workload = self.config.setdefault("workload", {})
        extends = get_path(self.config, "hardware.extends", "")
        if "model" not in self.origins and not self.has_current:
            self.origins.setdefault("workload.model", "inferred")
        for key, value in (("phase", "decode"), ("batch", 1), ("context", 4096)):
            if f"workload.{key}" not in self.origins and (not self.has_current or key not in workload):
                workload.setdefault(key, value)
                self.origins[f"workload.{key}"] = "inferred"
        if str(extends).startswith("chip:"):
            self._keep_chip_settings(str(extends))
            return
        if "workload.parallelism.tp" not in self.origins:
            current = get_path(self.config, "workload.parallelism.tp")
            before = (get_path(self.base, "hardware.extends"), get_path(self.base, "workload.model"))
            hardware, model = str(extends) != str(before[0]), workload.get("model") != before[1]
            # Naming the design or model already in hand is not a change, so its chip count stays.
            if current is None or not self.has_current and (
                    {"hardware.extends", "workload.model"} & set(self.origins)) or self.has_current and (hardware or model):
                weights = get_path(self.config, "workload.precision.weights")
                tp = max(_default_tp(str(extends), name, weights) for name in (self.model_hits or [str(workload.get("model"))]))
                products = not str(extends).startswith("fabric_") and not str(before[0]).startswith(("fabric_", "chip:"))
                if self.has_current and isinstance(current, int) and (not hardware or products):
                    tp = max(tp, min(current, _installed(str(extends))))        # "8 B200s", then "now on H100"
                if current != tp:
                    set_path(self.config, "workload.parallelism.tp", tp)
                self.origins["workload.parallelism.tp"] = "inferred"
        if "hardware.extends" not in self.origins:
            self.origins["hardware.extends"] = "preset" if self.has_current else "inferred"

    def _keep_chip_settings(self, extends: str) -> None:
        """A reference chip runs as the single chip its spec states: drop the settings the evaluator would refuse, and
        report the ones the question asked for."""
        self.config = with_value(self.config, "hardware.extends", extends)
        for path, origin in list(self.origins.items()):
            if get_path(self.config, path) is not None:
                continue
            if origin == "explicit":
                self.unmodeled.append({"text": path, "label": KNOB_LABELS.get(path, path),
                                       "reason": f"{extends[len('chip:'):]} runs as the single chip its spec states"})
            del self.origins[path]
        if self.sweep and self.sweep["param"] not in {f"workload.{key}" for key in CHIP_WORKLOAD_KEYS}:
            self.sweep = None
        self.origins.setdefault("hardware.extends", "preset" if self.has_current else "inferred")


def _model_entry(model: Any) -> Mapping[str, Any]:
    return next((m for m in model_list() if m["id"] == model), {})


def _installed(extends: str) -> int:
    return next((p["installed_chips"] for p in hardware_presets() if p["id"] == extends), None) or 1


@functools.lru_cache(maxsize=None)
def _preset_tiers(preset: str) -> Tuple[Tuple[str, str, float], ...]:
    """(name, technology, bytes per chip) of the memory levels a packaged preset sizes."""
    path = next(_PRESETS_ROOT.rglob(f"{preset}.yaml"), None) if re.fullmatch(r"\w+", preset) else None
    data = load_yaml(path) if path else {}
    return tuple((str(row["name"]), str(row.get("technology") or "").lower(), float(parse_bytes(size)))
                 for row in data.get("tiers") or data.get("memory") or [] if isinstance(row, dict)
                 and (size := row.get("size") or row.get("capacity")) is not None)


def _size_text(size: int) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20)):
        if size >= scale and not size * 100 % scale:
            return f"{size / scale:g}{unit}"
    return f"{size / 1024:g}KiB"


_WEIGHT_BYTES = {"bf16": 2.0, "fp16": 2.0, "int4": 0.5, "nvfp4": 0.5625, "mxfp4": 0.53125}      # one byte where not listed
_MEMORY_FOR_WEIGHTS = 0.8        # the rest holds KV cache and buffers


@functools.lru_cache(maxsize=None)
def _released_format(model: str) -> str:
    """The stored format of most of a checkpoint's weights: its experts', else its linear layers'."""
    from workloads.hf import load_config
    try:
        cfg = load_config(str(model_path(model)))
    except (KeyError, ValueError, OSError):
        return "bf16"
    held = cfg.checkpoint_formats
    return next((fmt for part, fmt in held.items() if part.split("@")[0] == "experts"), held.get("__linear__", cfg.weight_dtype or "bf16"))


def _default_tp(extends: str, model: str, weights: Optional[str] = None) -> int:
    """Chips to infer: one or two of a product, or as many as it takes to hold the weights, in the released format unless one is stated."""
    weights = weights or _released_format(model)
    installed = _installed(extends)
    if extends.startswith("fabric_"):
        return min(4, installed)
    params = _model_entry(model).get("params_b") or 8
    tp = 1 if params <= 20 else 2
    capacity = max((size for *_, size in _preset_tiers(extends)), default=0.0)
    while tp * 2 <= installed and tp * capacity * _MEMORY_FOR_WEIGHTS < params * 1e9 * _WEIGHT_BYTES.get(weights, 1.0):
        tp *= 2
    return tp


# ------------------------------------------------------------------------------------------------------------------
# Language-model path
# ------------------------------------------------------------------------------------------------------------------

LLM_DEFAULT_MODELS = {"openai": "gpt-4.1-mini", "anthropic": "claude-sonnet-5-5", "google": "gemini-2.5-flash"}


def provider_for(provider: Optional[str], api_key: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(provider, key) to use, or (None, None) when no key is configured."""
    env = {"openai": os.environ.get("OPENAI_API_KEY"), "anthropic": os.environ.get("ANTHROPIC_API_KEY"),
           "google": os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")}
    provider = (provider or "auto").lower()
    if provider in ("none", "rules"):
        return None, None
    if api_key:
        if provider in env:
            return provider, api_key
        if api_key.startswith("sk-ant-"):
            return "anthropic", api_key
        if api_key.startswith("AIza"):
            return "google", api_key
        return "openai", api_key
    if provider in env:
        return (provider, env[provider]) if env[provider] else (None, None)
    for name in ("anthropic", "openai", "google"):
        if env[name]:
            return name, env[name]
    return None, None


def llm_configured() -> bool:
    return provider_for("auto", None)[0] is not None


SYSTEM_PROMPT = """You translate a question about AI accelerator performance into edits of a YAML design file.
Reply with one JSON object only:
{"set": {"<dotted.path>": <value>, ...}, "unset": ["<dotted.path>", ...],
 "sweep": {"param": "<dotted.path>", "values": [...]} or null,
 "compare_with": "<hardware preset id>" or null,
 "view_intent": "evaluate" | "sweep" | "compare" | "explain",
 "unmodeled": [{"text": "<words from the question>", "reason": "<why it cannot be represented>"}],
 "explanation": "<one sentence>"}
Only use these paths: hardware.extends (one of PRESETS), workload.model (one of MODELS), workload.phase (decode|prefill),
workload.batch (int), workload.context (int tokens), workload.parallelism.tp (int), workload.parallelism.pp (int),
workload.precision.weights, .activations, .kv_cache and .compute (bf16|fp16|fp8_e4m3|int8|nvfp4|mxfp4|int4; set all four
unless the question names one; fabric_* presets compute in int8 or bf16 only),
hardware.logic.array_count (int), hardware.logic.fold_pipelining (none|double_buffered|pipelined),
hardware.logic.weight_load_mode (shift_chain|broadcast), hardware.logic.weight_load_rows_per_cycle (int),
hardware.logic.partial_sum_unit (vpu|accumulator), hardware.logic.vector_banks_per_array (int),
hardware.logic.split_reduction (bool), options.weight_prefetch.speculate_gathers (bool),
options.weight_prefetch.hit_rate (0-1], options.weight_prefetch.speculation (overfetch|demand).
hardware.logic.* applies only to presets starting with fabric_. Set only what the question states or clearly implies.
Anything the question asks for that these paths cannot express goes in "unmodeled". Never invent numbers."""


def llm_json(system: str, user: str, provider: str, api_key: str, model: Optional[str] = None,
             timeout: float = 30.0) -> Dict[str, Any]:
    """One JSON-object completion from a bring-your-own-key provider (the key is never logged or stored)."""
    from urllib.parse import quote

    import httpx

    if provider not in LLM_DEFAULT_MODELS:
        raise ValueError("unknown provider")
    model = model or os.environ.get(f"VLSR_{provider.upper()}_MODEL") or LLM_DEFAULT_MODELS[provider]
    # The name goes into a request that carries the key (for Google into its URL), so it must be only a name.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}", model) or ".." in model:
        raise ValueError("not a model name")
    with httpx.Client(timeout=timeout) as client:
        if provider == "openai":
            response = client.post("https://api.openai.com/v1/chat/completions",
                                   headers={"Authorization": f"Bearer {api_key}"},
                                   json={"model": model, "response_format": {"type": "json_object"},
                                         "messages": [{"role": "system", "content": system},
                                                      {"role": "user", "content": user}]})
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        elif provider == "anthropic":
            response = client.post("https://api.anthropic.com/v1/messages",
                                   headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                                   json={"model": model, "max_tokens": 2048, "system": system,
                                         "messages": [{"role": "user", "content": user}]})
            response.raise_for_status()
            text = "".join(block.get("text", "") for block in response.json().get("content", []))
        elif provider == "google":
            response = client.post("https://generativelanguage.googleapis.com/v1beta/models/"
                                   f"{quote(model, safe='')}:generateContent",
                                   headers={"x-goog-api-key": api_key},
                                   json={"systemInstruction": {"parts": [{"text": system}]},
                                         "contents": [{"role": "user", "parts": [{"text": user}]}],
                                         "generationConfig": {"responseMimeType": "application/json"}})
            response.raise_for_status()
            text = "".join(p.get("text", "") for p in response.json()["candidates"][0]["content"]["parts"])
        else:
            raise ValueError(f"unknown provider {provider!r}")
    return _json_object(text)


def llm_patch(prompt: str, current_yaml: str, provider: str, api_key: str, model: Optional[str]) -> Dict[str, Any]:
    presets = ", ".join(sorted(preset_ids()))
    system = SYSTEM_PROMPT.replace("PRESETS", f"[{presets}]").replace("MODELS", f"[{', '.join(m['id'] for m in model_list())}]")
    user = f"Current YAML:\n{current_yaml or '(none)'}\n\nQuestion: {prompt}"
    return llm_json(system, user, provider, api_key, model)


def _json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n|\n```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("the model did not return JSON")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("the model did not return a JSON object")
    return data


_ALLOWED = set(KNOB_LABELS) | {"workload.parallelism.pp", "hardware.logic.array_count", "hardware.logic.matrix_rows"}


def apply_llm(base: Mapping[str, Any], patch: Mapping[str, Any], has_current: bool) -> RuleCompiler:
    rc = RuleCompiler("", base, has_current)
    unmodeled = list(patch.get("unmodeled") or [])
    # The preset first: switching it drops settings of the previous one, which must not include this patch's own.
    for path, value in sorted((patch.get("set") or {}).items(), key=lambda item: item[0] != "hardware.extends"):
        if path not in _ALLOWED:
            unmodeled.append({"text": f"{path}: {value}", "reason": "not a workbench field; not applied"})
            continue
        if path.startswith("hardware.logic.") and not str(get_path(rc.config, "hardware.extends", "")).startswith(
                "fabric_") and not str(patch.get("set", {}).get("hardware.extends", "")).startswith("fabric_"):
            unmodeled.append({"text": f"{path}: {value}", "reason": "logic knobs apply to fabric_* presets only"})
            continue
        if path == "hardware.extends" and value not in preset_ids():
            unmodeled.append({"text": str(value), "reason": "unknown hardware preset; not applied"})
            continue
        if path == "workload.model" and not _model_entry(value):
            unmodeled.append({"text": str(value), "reason": "model is not bundled; import it from the Model menu first"})
            continue
        rc.set(path, value)
    for path in patch.get("unset") or []:
        if path in _ALLOWED:
            rc.set(path, None)
    rc.unmodeled = [{"text": str(u.get("text", "")), "label": str(u.get("label", "")),
                     "reason": str(u.get("reason", ""))} for u in unmodeled if isinstance(u, dict)]
    rc._fit_prefetch()
    sweep = patch.get("sweep")
    if isinstance(sweep, dict) and sweep.get("param") in _ALLOWED and isinstance(sweep.get("values"), list):
        rc.sweep = {"param": sweep["param"], "values": sweep["values"][:16]}
    compare = patch.get("compare_with")
    rc.hardware_hits = [get_path(rc.config, "hardware.extends")] + ([compare] if compare in preset_ids() else [])
    rc._infer()
    return rc


# ------------------------------------------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------------------------------------------


def _widget_layout(prompt: str, view_intent: str, has_sweep: bool, has_compare: bool) -> tuple[str, list[str]]:
    """Choose the hero widget and default visible widgets based on what the user asked."""
    low = prompt.lower()
    if any(k in low for k in ("floorplan", "layout", "die area", "reticle", "placement")):
        return "floorplan", ["floorplan", "kpis", "assumptions"]
    if any(k in low for k in ("thermal", "hotspot", "temperature", "cooling", "power density", "watt")):
        return "kpis", ["kpis", "floorplan", "assumptions"]
    if any(k in low for k in ("energy", "joule", "mj/tok", "efficiency", "cost", "$/mtok", "dollar")):
        hero = "sweep" if has_sweep else "energy"
        return hero, [hero, "kpis", "assumptions"]
    if any(k in low for k in ("bottleneck", "bound", "binding", "pipelin", "gemmini", "fold", "stall", "why slow")):
        return "binding", ["binding", "assumptions", "kpis"]
    if any(k in low for k in ("memory", "hbm", "sram", "bandwidth", "dram", "tier")):
        if has_sweep or has_compare:
            return "sweep", ["sweep", "kpis", "assumptions"]
        return "memory", ["memory", "binding", "assumptions"]
    if any(k in low for k in ("roofline", "ridge", "intensity")):
        return "roofline", ["roofline", "kpis", "assumptions"]
    if has_sweep or view_intent in ("sweep", "compare"):
        return "sweep", ["sweep", "kpis", "assumptions"]
    return "binding", ["binding", "kpis", "assumptions"]


def compile_prompt(prompt: str, current: Optional[Mapping[str, Any]], *, provider: str = "auto",
                   api_key: Optional[str] = None, model: Optional[str] = None,
                   current_yaml: str = "") -> Dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is empty")
    if (size := len(prompt.encode("utf-8", errors="replace"))) > MAX_PROMPT_BYTES:
        raise ValueError(f"the prompt is {size:,} bytes; at most {MAX_PROMPT_BYTES:,} are read. Ask about one "
                         "design, and give a datasheet or kernel to document extraction instead")
    has_current = current is not None
    base = copy.deepcopy(dict(current)) if current is not None else copy.deepcopy(DEFAULT_CONFIG)
    used_llm, llm_error = False, None
    from vlsr.ui_server import STARTER_SCENES
    norm_prompt = " ".join(prompt.strip().lower().split())
    is_starter = any(" ".join(sc["prompt"].strip().lower().split()) == norm_prompt for sc in STARTER_SCENES)
    chosen, key = (None, None) if (is_starter and provider == "auto" and not api_key) else provider_for(provider, api_key)
    rc: Optional[RuleCompiler] = None
    if chosen:
        try:
            patch = llm_patch(prompt, current_yaml, chosen, key, model)
            rc = apply_llm(base, patch, has_current)
            rc.view_intent = patch.get("view_intent")  # type: ignore[attr-defined]
            explanation = patch.get("explanation")
            rc.explanation = explanation[:2000] if isinstance(explanation, str) else None  # type: ignore[attr-defined]
            if find_reference(prompt):      # a Hugging Face name or link is read, never guessed
                named = find_model(prompt)[0]
                if named:
                    rc.set("workload.model", named)
            used_llm = True
        except Exception as error:  # fall back to the rules; say so
            llm_error = f"{chosen} call failed ({type(error).__name__}); the rule-based compiler answered instead"
    if rc is None:
        rc = RuleCompiler(prompt, base, has_current).run()
    config, _ = resolve(rc.config)
    before = resolve(base)[0] if has_current else {}
    extends = get_path(config, "hardware.extends")
    hits = [h for h in rc.hardware_hits if h]
    # One dimension is compared at a time: designs, else models, else phases.
    compare = None
    for path, named in (("hardware.extends", hits), ("workload.model", rc.model_hits), ("workload.phase", rc.phase_hits)):
        if len(named) < 2 or named[0] != get_path(config, path):
            continue
        if rc.sweep and path != "hardware.extends":
            continue
        extra = named[1:] if compare else named[2:] if path != "hardware.extends" else []
        if compare is None:
            compare = (path, named)
        for value in extra:
            rc.unmodeled.append({"text": _name_of(path, value), "label": "Not compared", "reason": "one other design, model or "
                                 "phase is compared at a time; ask about this one separately"})
    alternatives_ids = hits[1:] + [a for a in default_alternatives(str(extends)) if a not in hits and a != extends]
    branch = [{"label": f"{PRESET_LABELS.get(str(extends), extends)} (active)", "id": extends, "active": True,
               "patch": {"hardware.extends": extends}}]
    for alt in alternatives_ids[:3]:
        branch.append({"label": PRESET_LABELS.get(alt, alt), "id": alt, "active": False,
                       "patch": {"hardware.extends": alt}})
    view = getattr(rc, "view_intent", None)
    if view not in ("evaluate", "sweep", "compare", "explain"):
        if (len(hits) > 1 or (compare and not rc.sweep)
                or (not rc.sweep and re.search(r"\bvs\.?\b|versus|compare", prompt, re.I))):
            view = "compare"
        elif rc.sweep:
            view = "sweep"
        elif re.search(r"\bwhy\b|what limits|bottleneck|binding|explain", prompt, re.I):
            view = "explain"
        else:
            view = "evaluate"
    compare_yaml_patch = {compare[0]: compare[1][1]} if compare else None
    if compare and compare[0] != "hardware.extends":
        branch = [{"label": _name_of(compare[0], value) + (" (active)" if i == 0 else ""), "id": value, "active": i == 0,
                   "patch": {compare[0]: value}} for i, value in enumerate(compare[1][:4])]
    origins = {path: origin for path, origin in rc.origins.items() if get_path(config, path) is not None
               or origin == "explicit"}
    inferred = sorted(p for p, o in origins.items() if o == "inferred")
    explanation = getattr(rc, "explanation", None) or _explain(config, origins, rc.sweep, view,
                                                             [_name_of(compare[0], v) for v in compare[1]] if compare and
                                                             compare[0] != "hardware.extends" else hits)
    if llm_error:
        explanation += f" ({llm_error}.)"
    return {"config": config, "yaml_diff": diff_lines(before, config) if has_current else
            [f"+ {p}: {v}" for p, v in flatten(config).items()],
            "field_origins": origins, "inferred_fields": inferred, "branch_alternatives": branch,
            "unmodeled_constraints": rc.unmodeled, "view_intent": view, "sweep_spec": rc.sweep,
            "hero_widget": _widget_layout(prompt, view, rc.sweep is not None, compare_yaml_patch is not None)[0],
            "active_widgets": _widget_layout(prompt, view, rc.sweep is not None, compare_yaml_patch is not None)[1],
            "compare_patch": compare_yaml_patch, "explanation": explanation, "used_llm": used_llm,
            "provider": chosen if used_llm else None}


def _name_of(path: str, value: str) -> str:
    return str(_model_entry(value).get("name", value)) if path == "workload.model" else value


def _explain(config, origins, sweep, view, hits) -> str:
    extends = get_path(config, "hardware.extends")
    model = get_path(config, "workload.model")
    model_name = _model_entry(model).get("name", model)
    phase = get_path(config, "workload.phase")
    inferred = [f"{p.rsplit('.', 1)[-1]}={get_path(config, p)}" for p, o in sorted(origins.items())
                if o == "inferred" and get_path(config, p) is not None and p != "workload.model"]
    text = f"Mapped to {extends} with {model_name} {phase}"
    if inferred:
        text += f" (inferred {', '.join(inferred)})"
    text += "."
    if sweep:
        text += f" Sweep {KNOB_LABELS.get(sweep['param'], sweep['param'])} over {sweep['values']}."
    if view == "compare" and len(hits) > 1:
        text += f" Compared against {', '.join(hits[1:])}."
    return text
