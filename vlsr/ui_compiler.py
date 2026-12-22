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
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlsr.model_import import bundled_model, find_reference, imported_models
from vlsr.ui_engine import (CHIP_WORKLOAD_KEYS, CONTEXTS, FORMAT_ALIASES, FORMAT_LABELS, KNOB_LABELS, LOGIC_OPTIONS,
                            MODELS, POWERS_OF_TWO, PRECISION_ROLES, diff_lines, flatten, get_path, is_chip,
                            matrix_formats, _drop_prefetch, _memory_levels, hardware_presets, model_list, preset_ids,
                            resolve, retarget_prefetch, set_path, with_value)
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
    (r"\ba100\b", "nvidia_a100_sxm4_80gb", "NVIDIA A100"),
    (r"\bh100\b", "nvidia_h100_sxm", "NVIDIA H100"),
    (r"\bb200\b", "nvidia_b200", "NVIDIA B200"),
    (r"\bmi300x?\b", "amd_mi300x", "AMD MI300X"),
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
    rf"trainium ?[13]\b{_NOT_A_COUNT}|gaudi ?[12]\b{_NOT_A_COUNT}|(?:cerebras )?(?:wse|cs)-?[12])\b", re.I)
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


DEFAULT_CHIPS = ("chip:nw45_final", "chip:nw45_vlsr")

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
        return best[2], None, [best[:2]]
    if not hits:
        return None, None, []
    best = min(hits, key=lambda h: (h[0], h[0] - h[1]))
    return best[2], None, [best[:2]]


def unbundled_reason(name: str) -> str:
    if "/" in name:
        return f"{name} is not among the models here; import it from the Model menu first"
    family = re.match(r"[a-z]+", name.lower())
    kin = [m["name"] for m in MODELS if family and m["name"].lower().startswith(family.group())]
    return f"{name} does not name a bundled model" + (
        f"; bundled: {', '.join(kin)}" if kin else "; choose one from the Model menu")


_NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)(k|m)?"
_SETTINGS = {
    "workload.batch": (r"batch(?:\s*size)?|bs", 1024),
    "workload.context": (r"context(?:\s*(?:length|window))?|ctx|seq(?:uence)?\s*len(?:gth)?", 1048576),
    "workload.parallelism.tp": (r"tp|tensor[- ]parallel(?:ism)?", 64),
    "workload.parallelism.pp": (r"pp|pipeline[- ]parallel(?:ism)?|pipeline stages?", 64),
}


def find_settings(text: str) -> Tuple[Dict[str, Tuple[int, Tuple[int, int]]], List[Tuple[str, Tuple[int, int]]]]:
    """Batch, context and rank counts in either word order ("batch 16 context 4096", "4k context 16 batch").

    Each number is read once. Whichever order the question opens with is tried first, so "batch 16 context 4096" is
    never read as a context of 16. Returns {path: (value, span)} and [(message, span)] for values out of range.
    """
    names = "|".join(name for name, _ in _SETTINGS.values())
    before = rf"(?<![\w.-]){_NUMBER}[\s-]*(?:tokens?\s*(?:of\s*)?)?(?:%s)\b"
    after = rf"\b(?:%s)\s*(?:of|=|:|is|to)?\s*{_NUMBER}(?![\w.]|,\d|\s*(?:to|-|–|through|\.\.)\s*\d)"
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


class RuleCompiler:
    def __init__(self, prompt: str, base: Mapping[str, Any], has_current: bool):
        self.prompt = re.sub(r"\s+", " ", prompt)      # single spaces keep the optional-space patterns linear
        self.text = self.prompt.lower()
        self.base = copy.deepcopy(dict(base))
        self.config = copy.deepcopy(dict(base))
        self.has_current = has_current
        self.origins: Dict[str, str] = {}
        self.consumed: List[Tuple[int, int]] = []
        self.unmodeled: List[Dict[str, str]] = []
        self.sweep: Optional[Dict[str, Any]] = None
        self.notes: List[str] = []
        self.hardware_hits: List[str] = []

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
        self._unbundled_chips()
        hits = [(start, pid) for start, _, pid in named]
        for pattern, pid, _ in MEMORY_PATTERNS:
            for m in re.finditer(pattern, self.text, re.I):
                self.consumed.append(m.span())
                if any(start <= m.start() < end for start, end, _ in named):       # "in-package HBM"
                    continue
                owner = self._described_chip(m, named)
                if owner is None and pid:
                    hits.append((m.start(), pid))
                self._memory_mismatch(m, owner or pid)
        if re.search(r"speculative decod", self.text):
            hits = [h for h in hits if h[1] != "fabric_speculative"] + [(-1, "fabric_speculative")]
        ordered = []
        for _, pid in sorted(hits):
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
            self.unmodeled.append({"text": name, "label": "Chip not bundled",
                                   "reason": f"no bundled preset describes {name}; it was not replaced with another chip. "
                                             "Choose a bundled design, or add its datasheet"})

    def _model(self):
        """The model a question names, or the several it sets side by side ("Qwen4 vs Muse-Glimmer on MI300X")."""
        self.settings_text = self.text
        named: List[Tuple[int, int, str]] = []
        for _ in range(MAX_NAMED_MODELS):
            model, unknown, spans = find_model(self.settings_text)
            if not spans:
                break
            self.consumed.extend(spans)
            # Digits in a model name are not settings: "qwen 3 context 4096" has a context of 4096.
            for a, b in spans:
                self.settings_text = self.settings_text[:a] + "#" * (b - a) + self.settings_text[b:]
            if not model:       # what follows may be the rest of its name ("deepseek moe"), so no model is read from it
                self.unmodeled.append({"text": unknown, "label": "Model not bundled",
                                       "reason": unbundled_reason(unknown)})
                break
            named.append((*spans[0], model))
        if not named:
            return
        named.sort()
        models = list(dict.fromkeys(model for _, _, model in named))
        self.set("workload.model", models[0])
        # A second model can also be named for another job: "Qwen3-8B with Qwen3-0.6B as its draft model".
        beside = [_BETWEEN_MODELS.fullmatch(self.text[a[1]:b[0]]) for a, b in zip(named, named[1:])]
        if len(models) > 1 and (any(beside) or re.search(r"\bcompar", self.text)):
            self._sweep_over("workload.model", models)

    def _phase(self):
        if self.search(_BOTH_PHASES):
            self._sweep_over("workload.phase", ["decode", "prefill"])
        elif self.search(r"\bprefill\b|time[- ]to[- ]first[- ]token|\bttft\b|prompt processing"):
            self.set("workload.phase", "prefill")
        elif self.search(r"\bdecode\b|\bdecoding\b|generation|tokens?/s|tok/s"):
            self.set("workload.phase", "decode")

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
                  ("workload.parallelism.tp", r"\btp\b|tensor[- ]parallel(?:ism)?|chips|devices", [1, 2, 4, 8, 16]))
        for path, name, base in params:
            pattern = (rf"(?:{name})\s*(?:of|=|:)?\s*(?:from\s*)?{num}\s*(?:to|-|–|through|\.\.|up to)\s*{num}")
            m = self.search(pattern)
            if not m:
                pattern = rf"(?:from\s*)?{num}\s*(?:to|-|–|through)\s*{num}\s*(?:{name})"
                m = self.search(pattern)
            if m:
                lo, hi = _value(m.group(1)), _value(m.group(2))
                values = _range(lo, hi, base)
                self._sweep_over(path, values)
                self.set(path, values[0], "explicit")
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
        if "workload.parallelism.tp" not in found and sweep_param != "workload.parallelism.tp":
            m = self.search(rf"\b{num}[- ]?way tensor") or \
                self.search(rf"\b{num}\s*(?:chips|devices|gpus|accelerators|ranks)\b")
            if m:
                self.set("workload.parallelism.tp", _value(m.group(1)))

    def _precision(self):
        fmt = (r"(bf16|bfloat16|fp16|half precision|fp8(?:_e4m3)?|int-?8|8[- ]bit|nvfp4|mxfp4|fp4|int-?4|4[- ]bit)")
        names = {"bfloat16": "bf16", "half precision": "bf16", "int-8": "int8", "8-bit": "int8", "8 bit": "int8",
                 "int-4": "int4", "4-bit": "int4", "4 bit": "int4", **FORMAT_ALIASES}
        fabric = str(get_path(self.config, "hardware.extends", "")).startswith("fabric_")
        for role, words in (("kv_cache", r"kv(?:[- ]cache)?"), ("weights", r"weights?"),
                            ("activations", r"activations?")):
            m = self.search(rf"\b{fmt}\s+{words}\b") or self.search(rf"\b{words}\s+(?:in\s+|to\s+|=\s*|:\s*)?{fmt}\b")
            if m:
                self._format((role,), names.get(m.group(1), m.group(1)), m)
        m = next((m for m in re.finditer(rf"\b{fmt}\b", self.text, re.I)
                  if not any(a < m.end() and m.start() < b for a, b in self.consumed)), None)
        if m:
            self.consumed.append(m.span())
            name = names.get(m.group(1), m.group(1))
            # The fabrics always read a bare format as the weights'; a product computes in it end to end.
            self._format(("weights",) if fabric and name in ("int8", "bf16") else PRECISION_ROLES, name, m)

    def _format(self, roles, name: str, match):
        computes = matrix_formats(self.config)
        if is_chip(self.config):
            reason = "a reference chip runs in the formats its spec states"
        elif computes and name not in computes and "compute" in roles + ("compute",) * ("activations" in roles):
            reason = (f"this hardware computes in {', '.join(FORMAT_LABELS[f] for f in FORMAT_LABELS if f in computes)}; "
                      f"{FORMAT_LABELS.get(name, name)} was not applied")
        elif str(get_path(self.config, "hardware.extends", "")).startswith("fabric_") and name in ("nvfp4", "mxfp4"):
            reason = "the characterized fabrics have no converter for block floating point"
        else:
            for role in roles:
                self.set(f"workload.precision.{role}", name)
            return
        self.unmodeled.append({"text": self.prompt[match.start():match.end()], "label": "Precision", "reason": reason})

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
            if any(s <= start < e or s < end <= e for s, e in self.consumed + model_spans):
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
        if unread > MAX_LEFTOVERS:
            self.unmodeled.append({"text": f"{unread - MAX_LEFTOVERS} more numbers", "label": "Unrecognized settings",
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
            if current is None or "hardware.extends" in self.origins or "workload.model" in self.origins:
                tp = _default_tp(str(extends), str(workload.get("model")))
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


def _default_tp(extends: str, model: str) -> int:
    if extends.startswith("fabric_wafer"):
        return 4
    if extends.startswith("fabric_"):
        return 4
    params = _model_entry(model).get("params_b") or 8
    return 1 if params <= 20 else 2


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
    import httpx

    model = model or os.environ.get(f"VLSR_{provider.upper()}_MODEL") or LLM_DEFAULT_MODELS[provider]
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
            response = client.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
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
            rc.explanation = patch.get("explanation")  # type: ignore[attr-defined]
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
    alternatives_ids = hits[1:] + [a for a in default_alternatives(str(extends)) if a not in hits and a != extends]
    branch = [{"label": f"{PRESET_LABELS.get(str(extends), extends)} (active)", "id": extends, "active": True,
               "patch": {"hardware.extends": extends}}]
    for alt in alternatives_ids[:3]:
        branch.append({"label": PRESET_LABELS.get(alt, alt), "id": alt, "active": False,
                       "patch": {"hardware.extends": alt}})
    view = getattr(rc, "view_intent", None)
    if view not in ("evaluate", "sweep", "compare", "explain"):
        if len(hits) > 1 or (not rc.sweep and re.search(r"\bvs\.?\b|versus|compare", prompt, re.I)):
            view = "compare"
        elif rc.sweep:
            view = "sweep"
        elif re.search(r"\bwhy\b|what limits|bottleneck|binding|explain", prompt, re.I):
            view = "explain"
        else:
            view = "evaluate"
    compare_yaml_patch = {"hardware.extends": hits[1]} if len(hits) > 1 else None
    origins = {path: origin for path, origin in rc.origins.items() if get_path(config, path) is not None
               or origin == "explicit"}
    inferred = sorted(p for p, o in origins.items() if o == "inferred")
    explanation = getattr(rc, "explanation", None) or _explain(config, origins, rc.sweep, view, hits)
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
