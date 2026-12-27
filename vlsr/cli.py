"""vlsr command line.

  vlsr design examples/design/hbm_decode.yaml
  vlsr doctor [--json]
  vlsr cache info|clear [--json]
  vlsr ui [--host 127.0.0.1] [--port 8000] [--no-browser]
  vlsr mcp
  vlsr roofline MODEL CHIP [--chips N]
  vlsr rack MODEL CHIP [--gpus 1,8,72]
  vlsr sweep experiment.yaml
  vlsr design system.yaml
  vlsr pareto experiment.yaml|results.json [--objectives tokens_per_s,tokens_per_j] [--max power_density_w_mm2=0.86]
  vlsr calibrate --hw nvidia_h100_sxm --model op_table.json --trace trace.json --map mapping.yaml
  vlsr batch --input requests.jsonl --workers 4 --timeout 300

``--hw`` takes a preset name or a YAML path. ``--model`` takes an HF repo id, a config.json
path/directory, or an op-table JSON. The chips, designs and models that ship with VLSR go by name from any
directory (vlsr.bundled). Every number printed traces back to a ``source:``
in the hardware YAML; the JSON output carries those strings, the git SHA and the options.

``vlsr pareto`` computes the Pareto front of a sweep.

For scripts, ``run``, ``design``, ``rack``, ``roofline``, ``sweep``, ``pareto``, ``calibrate`` and ``doctor`` take
``--json``: stdout is then one JSON object (RFC 8259: a number that is not finite is null) and no file is written unless
``--json-out`` (or ``--out``, ``--output-dir``) names it. The object holds the command's own fields and

  command, status       ok | unverified | infeasible | error
  exit_code             the process's exit code: 0 ok or unverified, 2 invalid input, 3 physically infeasible,
                        1 an unexpected failure
  refusal_reason        why there is no feasible answer, else null
  error                 {type, message}, when the command stopped on an exception

Several points in one command succeed when any of them is feasible. The exit codes are the same without ``--json``,
except that ``vlsr design`` keeps its historic 2 for an infeasible design. ``vlsr batch`` answers many requests from
warm worker processes, one JSON line each. A failure that is a bug in vlsr prints one line; VLSR_DEBUG=1 adds the
traceback.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from vlsr import cli_input
from vlsr.strict_json import dumps as _strict_json

# The evaluator is imported by the commands that use it: --help and a refused command line must not wait for it.

_VERIFY_ARGS = ("MAPPER", "N")     # --verify-mapper MAPPER N
_DRAM_LOSS_TERMS = ("refresh", "DQ turnaround", "column cadence", "command bus",
                    "activation spacing", "bank row cycle")


EXIT_OK, EXIT_FAILED, EXIT_INVALID, EXIT_INFEASIBLE = 0, 1, 2, 3
# NotImplementedError is how the workload builders refuse a model family they do not support.
# The evaluator's EvaluationError is a ValueError, so _INPUT_ERRORS does not need to import vlsr.evaluate eagerly.
_INPUT_ERRORS = (OSError, KeyError, ValueError, TypeError, NotImplementedError)
# A reason is physical when it names one of the capacity or feasibility errors, or states a limit in words. Another
# exception quoted in a reason ("ValueError: ...") is a mistake in the input that the evaluator recorded.
_PHYSICAL = re.compile(r"\b(?:Buffer)?CapacityError\b|\bCollectiveFeasibilityError\b|\bTimeloopNoMapping\b"
                       r"|fits in no (?:memory|placement) level|\bB free\b")
_QUOTED_ERROR = re.compile(r"(?:^|: )\w*(?:Error|Exception): ")


class _Parser(argparse.ArgumentParser):
    """Suggests the closest choice or option, and keeps the message of a refused command line for the JSON answer."""

    def error(self, message):
        if found := re.match(r"argument .*?: invalid choice: '([^']*)' \(choose from (.*)\)$", message):
            message += cli_input.did_you_mean(difflib.get_close_matches(
                found[1], re.findall(r"[\w.\-]+", found[2]), 1, 0.6))
        elif message.startswith("unrecognized arguments: "):
            message += cli_input.option_hint(message.split()[2:], self._option_string_actions)
        try:
            super().error(message)
        except SystemExit as stop:
            stop.message = message
            raise


class _Version(argparse.Action):
    """``--version``, looked up only when asked for."""

    def __init__(self, option_strings, dest, help="print the version and exit"):
        super().__init__(option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        from vlsr._resources import distribution_version

        print(f"vlsr {distribution_version()}")
        parser.exit()


class _Refused(SystemExit):
    """A command line refused after parsing. _dispatch prints the message, and the exit code is 2, as argparse does."""

    def __init__(self, message: str):
        super().__init__(message)
        self.code, self.message = EXIT_INVALID, message


_refuse = _Refused


def _infeasible(reason: Any) -> bool:
    """Whether a refusal (an exception, or the text a result keeps of one) is physical rather than a bad input."""
    from vlsr.mappers.base import CapacityError
    from vlsr.network_collectives import BufferCapacityError, CollectiveFeasibilityError

    if isinstance(reason, (CapacityError, BufferCapacityError, CollectiveFeasibilityError)):
        return True
    text = str(reason)
    if _PHYSICAL.search(text):
        return True
    return not _QUOTED_ERROR.search(text) and (not isinstance(reason, BaseException) or "infeasible" in text)


def _refusal(reasons: Sequence[Any]) -> Dict[str, Any]:
    """The status of an answer with no feasible point, from the reason of each point."""
    reasons = [str(reason) for reason in reasons if reason]
    physical = not reasons or any(_infeasible(reason) for reason in reasons)
    return {"status": "infeasible" if physical else "error",
            "exit_code": EXIT_INFEASIBLE if physical else EXIT_INVALID,
            "refusal_reason": "; ".join(dict.fromkeys(reasons)) or "infeasible"}


def _message(error: BaseException) -> str:
    """What an exception says, in words for the person who typed the command."""
    if isinstance(error, KeyError) and error.args:
        text = str(error.args[0])
        return cli_input.with_hint(text if " " in text else f"missing key {text!r}")
    if isinstance(error, OSError) and error.strerror and error.filename is not None:
        return f"{error.filename}: {error.strerror}"
    return cli_input.with_hint(str(error))


def _report_bug(command: Optional[str], error: BaseException) -> None:
    """One line on stderr for a failure that is not the user's, with its traceback on request."""
    if os.environ.get("VLSR_DEBUG", "").strip().lower() not in ("", "0", "false", "no"):
        import traceback

        traceback.print_exception(type(error), error, error.__traceback__)
    print(f"vlsr {command}: unexpected error: {type(error).__name__}: {error} (set VLSR_DEBUG=1 for the traceback)",
          file=sys.stderr)


def _failure(error: BaseException) -> Dict[str, Any]:
    """The status of a command or request that stopped on an exception."""
    from vlsr.doctor import SetupError

    message = _message(error)
    if isinstance(error, (*_INPUT_ERRORS, SetupError)):
        status = ({"status": "infeasible", "exit_code": EXIT_INFEASIBLE} if _infeasible(error) else
                  {"status": "error", "exit_code": EXIT_INVALID})
    else:
        status = {"status": "error", "exit_code": EXIT_FAILED}
    return {**status, "refusal_reason": message or type(error).__name__,
            "error": {"type": type(error).__name__, "message": message}}


_ANSWERED = {"status": "ok", "exit_code": EXIT_OK, "refusal_reason": None}


def _design_status(result: Dict[str, Any]) -> Dict[str, Any]:
    results = result.get("results") or {}
    if results.get("feasible", True) is None:
        return {**_ANSWERED, "status": "unverified"}
    if results.get("feasible", True):
        return _ANSWERED
    return {**_refusal(results.get("infeasibility_reasons")
                       or (result.get("constraints") or {}).get("infeasibility_reasons") or ()),
            "status": "infeasible", "exit_code": EXIT_INFEASIBLE}


class _Reply:
    """What a command run with --json answers: its document, and its status when that is not simply ok."""

    def __init__(self):
        self.document: Dict[str, Any] = {}
        self.status: Optional[Dict[str, Any]] = None

    def give(self, document: Dict[str, Any], status: Optional[Dict[str, Any]] = None) -> None:
        self.document, self.status = document, status or self.status


def _csv_ints(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip()]


def _positive_int(text: str) -> int:
    """argparse type: a whole number of at least 1 (counts, batches and lengths)."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text.strip() or repr(text)}")
    return value


def _positive_seconds(text: str) -> float:
    """argparse type: a finite duration above zero."""
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"must be a positive number of seconds, got {text!r}")
    return value


def _whole_number(text: str) -> int:
    """argparse type: a whole number of at least 0."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or a positive integer, got {text.strip() or repr(text)}")
    return value


def _share(text: str) -> float:
    """argparse type: a number above 0 and at most 1."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most 1, got {text!r}")
    return value


def _positive_ints(text: str) -> str:
    """argparse type: a comma list of positive integers, checked here and split by the command that reads it."""
    items = [item for item in text.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError(f"must list at least one positive integer, got {text!r}")
    return ",".join(str(_positive_int(item)) for item in items)


def _kv(items: Optional[Sequence[str]], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for it in items or []:
        for part in it.split(",") if what == "precision" else [it]:
            k, given, v = part.partition("=")
            if not given or not k.strip():
                raise _refuse(f"--{what} expects key=value, got {part!r}")
            out[k.strip()] = v.strip()
    return out


def _precision(items: Optional[Sequence[str]], *, optimizer: bool = False) -> Dict[str, str]:
    """--precision fields, each a known tensor class in a known number format."""
    from vlsr.ir import FORMAT_BITS

    fields = ("weights", "activations", "kv_cache", "compute", "state", *(("optimizer",) if optimizer else ()))
    stated = _kv(items, "precision")
    for field, fmt in stated.items():
        if field not in fields:
            raise _refuse(f"--precision: unknown field {field!r}; choose from {', '.join(fields)}"
                          + cli_input.did_you_mean(cli_input.similar(field, fields, 1)))
        if fmt not in FORMAT_BITS:
            raise _refuse(f"--precision {field}: unknown number format {fmt!r}; choose from {', '.join(FORMAT_BITS)}"
                          + cli_input.did_you_mean(cli_input.similar(fmt, FORMAT_BITS, 1)))
    return stated


def _verify_request(pair: Optional[Sequence[str]]) -> Optional[tuple]:
    """--verify-mapper MAPPER N, checked."""
    if not pair:
        return None
    from vlsr.mappers.base import registered_mappers

    if pair[0] not in (known := registered_mappers()):      # reported as not installed, and the run goes on
        print(f"warning: --verify-mapper: unknown mapper {pair[0]!r}; choose from {', '.join(known)}"
              + cli_input.did_you_mean(cli_input.similar(pair[0], known, 1)), file=sys.stderr)
    try:
        return pair[0], _positive_int(pair[1])
    except argparse.ArgumentTypeError as error:
        raise _refuse(f"--verify-mapper {pair[0]} N: {error}") from None


def _known_mapper(flag: str, name: str) -> None:
    from vlsr.mappers.base import registered_mappers

    if name not in registered_mappers():
        raise _refuse(f"{flag}: unknown mapper {name!r}; choose from {', '.join(registered_mappers())}"
                      + cli_input.did_you_mean(cli_input.similar(name, registered_mappers(), 1)))


def _eval_options(a: argparse.Namespace) -> Dict[str, Any]:
    opts: Dict[str, Any] = {}
    if a.mapper:
        _known_mapper("--mapper", a.mapper)
        opts["mapper"] = a.mapper
    if a.no_overlap:
        opts["overlap"] = False
    if a.comm_overlap:
        opts["comm_overlap"] = True
    if a.thermal_policy:
        opts["thermal_policy"] = a.thermal_policy
    if a.pin:
        opts["pin"] = _kv(a.pin, "pin")
    if a.fmt_fallback:
        from vlsr.ir import FORMAT_BITS

        opts["fmt_fallback"] = _kv(a.fmt_fallback, "fmt-fallback")
        for fmt in opts["fmt_fallback"]:
            if fmt not in FORMAT_BITS:
                raise _refuse(f"--fmt-fallback: unknown number format {fmt!r}; choose from {', '.join(FORMAT_BITS)}"
                              + cli_input.did_you_mean(cli_input.similar(fmt, FORMAT_BITS, 1)))
    if a.backend:
        opts["backends"] = _kv(a.backend, "backend")
    if a.mapper_option:
        from vlsr.design import mapper_option_names
        from vlsr.evaluate import _coerce

        opts["mapper_options"] = {k: _coerce(v) for k, v in _kv(a.mapper_option, "mapper-option").items()}
        for key in opts["mapper_options"]:
            if key not in (known := sorted(mapper_option_names())):
                raise _refuse(f"--mapper-option: unknown option {key!r}; choose from {', '.join(known)}"
                              + cli_input.did_you_mean(cli_input.similar(key, known, 1)))
    if a.launch_mode:
        opts["launch_mode"] = a.launch_mode
    if a.include_latency is not None:
        opts["include_latency"] = a.include_latency
    if getattr(a, "sensitivity", False):
        opts["assumption_sensitivity"] = True
    if a.exclude_terms:
        opts["exclude_terms"] = [t for t in a.exclude_terms.split(",") if t]
    if getattr(a, "stack", None):
        opts["stack"] = a.stack
    return opts


def _add_script_flags(p: argparse.ArgumentParser, json_help: Optional[str] = None) -> None:
    p.add_argument("--json", action="store_true",
                   help=json_help or "print one JSON object on stdout and write no file unless --json-out names it. "
                                     "Exit codes: 0 ok, 2 invalid input, 3 physically infeasible")
    p.add_argument("--no-cache", action="store_true",
                   help="keep nothing between runs (same as VLSR_NO_CACHE=1). This command stores no results, so the "
                        "option changes nothing here; vlsr rack and vlsr run MODEL CHIP do")


_EXIT_CODES = "Exit codes: 0 ok, 2 invalid input, 3 physically infeasible, 1 an unexpected failure."
_MODEL_HELP = "config.json path or its directory, bundled model name (such as qwen3_8b) or HF repo id"
_PHASES = ("prefill", "decode", "train", "train_fwd", "train_bwd", "optimizer")


def _add_eval_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("evaluator options (apply identically to every design)")
    g.add_argument("--mapper", default=None,
                   help="primary mapper (such as accelforge, analytic or ideal). The default uses the "
                        "hardware's declared mapper or the analytical baseline. Use Timeloop with --verify-mapper.")
    g.add_argument("--mapper-option", action="append", metavar="K=V",
                   help="mapper options, e.g. reuse_traffic=false or coverage=contractions")
    g.add_argument("--no-overlap", action="store_true", help="sum compute and memory time per kernel")
    g.add_argument("--launch-mode", choices=("eager", "graph"), default=None,
                   help="kernel launches: eager = system.launch_overhead_us per kernel; graph = CUDA-graph style, "
                        "one launch per step")
    g.add_argument("--include-latency", action=argparse.BooleanOptionalAction, default=None,
                   help="use causal memory completion bounds and report missing path timings (enabled by default)")
    g.add_argument("--exclude-terms", default=None, metavar="T[,T]",
                   help="leave out cost terms the hardware or stack states (static_power, launch, kernel_fixed, "
                        "staging) so designs are compared on a common basis")
    g.add_argument("--comm-overlap", action="store_true", help="let collectives overlap compute")
    g.add_argument("--thermal-policy", choices=("throttle", "reject", "ignore"), default=None,
                   help="at the thermal limit: throttle the clock, reject the design, or ignore the limit "
                        "(default: the hardware's)")
    g.add_argument("--pin", action="append", metavar="TENSOR_OR_cls:CLASS=LEVEL", help="force residency")
    g.add_argument("--fmt-fallback", action="append", metavar="FMT=FMT", help="run one compute format as another")
    g.add_argument("--stack", default=None, metavar="NAME_OR_YAML",
                   help="software-stack profile (vlsr/presets/stacks/<name>.yaml or a path): kernels and bytes "
                        "per IR op the stack does not fuse, e.g. pytorch_2_14_eager_a100; default: one kernel and the "
                        "compulsory bytes per op (stated in the report's excludes)")
    g.add_argument("--backend", action="append", metavar="SLOT=NAME",
                   help="cost backend per slot: collective=alpha_beta|astrasim, vector=roofline|llmcompass, "
                        "memory=fields|ramulator, thermal=w_per_mm2|hotspot")


def _add_build_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("workload build options (workloads.builders.BuildOptions; HF/config models only, "
                             "no defaults for the required ones)")
    g.add_argument("--gdn-chunk-size", type=int, default=None, metavar="N",
                   help="chunk length of the chunked gated-delta-rule kernel; required for prefill/training of Gated "
                        "DeltaNet models such as Qwen3-Next/Qwen4 (the HF reference and flash-linear-attention use 64)")
    g.add_argument("--muon-ns-iterations", type=int, default=None, metavar="N",
                   help="Newton-Schulz iterations of the Muon optimizer; required with --optimizer muon (the Muon "
                        "reference implementation uses 5)")
    g.add_argument("--attention-impl", choices=("skip_masked", "dense_masked"), default=None,
                   help="skip_masked (builder default): masked tiles skipped, as FlashAttention; dense_masked: the "
                        "full masked score matrix, as the HF eager reference")
    g.add_argument("--mixers", action="append", metavar="FILE.py", default=[],
                   help="a Python file that registers token mixers (docs/OPEN_MIXERS.md); it is run, so load only files you trust")
    g.add_argument("--build", action="append", metavar="KEY=VALUE",
                   help="any other BuildOptions field (score_fmt, prefill_logits, pp_stage, low_precision_vector_fmt, "
                        "expert_probs=routing.json for measured routing); values parsed as YAML")


_FORMAT_HELP = ("number formats of every role, as serving software combines them: bf16, fp16, fp32, fp8, fp8-kv8, int8, nvfp4, nvfp4-kv8, nvfp4-weights, int8-weights, mxfp4, mxfp8, "
                "int4-awq, int4-gptq (docs/NUMBER_FORMATS.md); default: the checkpoint's own")


def _load_mixers(a: argparse.Namespace) -> None:
    """--mixers FILE.py: run the files that register token mixers, before any config is read."""
    for path in getattr(a, "mixers", None) or ():
        if not Path(path).is_file():
            raise _refuse(f"--mixers {path}: no such file")
        from workloads import open_mixer
        open_mixer.load(path)


def _build_options(a: argparse.Namespace) -> Dict[str, Any]:
    """BuildOptions fields stated on the command line (nothing stated = builder defaults)."""
    import yaml

    out: Dict[str, Any] = {}
    if getattr(a, "format", None):
        from workloads.format_recipes import CHECKPOINT, RECIPES
        if a.format not in RECIPES and a.format != CHECKPOINT:
            raise _refuse(f"--format: unknown recipe {a.format!r}; choose from {', '.join(RECIPES)}" + cli_input.did_you_mean(cli_input.similar(a.format, RECIPES, 1)))
        out["format_recipe"] = a.format
    for key, text in _kv(getattr(a, "build", None), "build").items():
        try:
            out[key] = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise _refuse(f"--build {key}: {text!r} is not a YAML value: "
                          f"{getattr(error, 'problem', None) or 'invalid YAML'}") from None
    for flag in ("gdn_chunk_size", "muon_ns_iterations", "attention_impl"):
        v = getattr(a, flag, None)
        if v is not None:
            out[flag] = v
    return out


def _prog() -> str:
    name = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    return "vlsr" if name.startswith("vlsr") else "vlsr"


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=_prog(),
                     description="Configurable hardware x LLM workload evaluator with provenance",
                     epilog=f"{_EXIT_CODES} Give --json to a command for one JSON object on stdout.")
    parser.add_argument("--version", action=_Version)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="evaluate one model on one hardware for one or more scenarios",
                       formatter_class=argparse.RawDescriptionHelpFormatter, description=_RUN_HELP, epilog=_EXIT_CODES)
    p.add_argument("--hw", required=True, help="hardware preset name or YAML path")
    p.add_argument("--model", required=True, help="op-table JSON, or a " + _MODEL_HELP)
    p.add_argument("--revision", default=None, help="HF revision for --model")
    p.add_argument("--phase", default=None, choices=_PHASES, help="required for an HF/config model")
    p.add_argument("--batch", type=_positive_ints, default=None, help="comma list, e.g. 1,8,64 (required for an HF/config model)")
    p.add_argument("--seq", type=_positive_ints, default=None, help="comma list of context/prompt lengths (required for an HF/config model)")
    p.add_argument("--verify-mapper", nargs=len(_VERIFY_ARGS), metavar=_VERIFY_ARGS, default=None,
                   help="spot-check the mapper used against MAPPER (e.g. timeloop) on the N largest matmul shapes")
    for k in ("tp", "pp", "ep", "dp"):
        p.add_argument(f"--{k}", type=_positive_int, default=None, metavar="N", help={
            "tp": "chips the model's tensors are split over", "pp": "pipeline stages",
            "ep": "chips the experts are split over", "dp": "data-parallel replicas"}[k] + " (default 1)")
    p.add_argument("--format", metavar="NAME", default=None, help=_FORMAT_HELP)
    p.add_argument("--precision", action="append", metavar="K=V[,K=V]",
                   help="single roles instead of --format: weights=, activations=, kv_cache=, compute=, state=, optimizer= (e.g. weights=fp8_e4m3)")
    p.add_argument("--optimizer", default=None, help="optimizer of a training step: adamw (the default), muon (5 iterations unless --muon-ns-iterations), sgdm or lion")
    p.add_argument("--set", action="append", dest="overrides", metavar="PATH=VALUE",
                   help="override a hardware field, e.g. memory.hbm.bandwidth=2TB/s or system.chips=8")
    p.add_argument("--sensitivity", action="store_true", help="also price the run again for every stated or sourced input, to say what each is worth (a prompt can take half an hour)")
    p.add_argument("--top", type=_whole_number, default=10, help="ops to print per scenario (0 = all)")
    p.add_argument("--json-out", default=None, help="JSON path (default results/run_<hw>_<model>.json)")
    p.add_argument("--no-json", action="store_true", help="do not write the default JSON file (--json-out still writes)")
    _add_script_flags(p)
    _add_eval_flags(p)
    _add_build_flags(p)

    r = sub.add_parser("roofline", help="one step itemized by every boundary data crosses, from the array to the rack, "
                                         "in time and in energy (floors beside what the engine charged)",
                       epilog=_EXIT_CODES)
    r.add_argument("--data", metavar="DIR", help="write every table of the step as CSV (operations.csv has one row an operation, with the time it asks of each resource) "
                                                 "and all of them in tables.json, with report.json")
    r.add_argument("model", help=_MODEL_HELP)
    r.add_argument("chip", help="chip spec, design or hardware YAML, or preset name")
    r.add_argument("--phase", default="decode", choices=("decode", "prefill", "train", "train_fwd", "train_bwd"),
                   help="train: forward, backward and the optimizer; train_fwd, train_bwd: one pass of it")
    r.add_argument("--optimizer", default=None, choices=("adamw", "muon", "sgdm", "lion"),
                   help="optimizer of a training step (default adamw; muon runs 5 iterations, --build muon_ns_iterations=N for another count)")
    r.add_argument("--batch", type=_positive_int, default=1, help="batch size (default 1)")
    r.add_argument("--ctx", "--context", dest="ctx", type=_positive_int, default=4096,
                   help="context length (default 4096)")
    r.add_argument("--mixers", action="append", metavar="FILE.py", default=[],
                   help="a Python file that registers token mixers (docs/OPEN_MIXERS.md); it is run, so load only files you trust")
    r.add_argument("--build", action="append", metavar="KEY=VALUE", default=[],
                   help="workload build option, e.g. sampling_implementation=gumbel_max (not for chip specs)")
    r.add_argument("--exclude-term", action="append", default=[], help="run option exclude_terms, e.g. launch")
    r.add_argument("--format", metavar="NAME", default=None, help=_FORMAT_HELP + " (not for chip specs)")
    r.add_argument("--precision", action="append", default=[], metavar="K=V[,K=V]",
                   help="workload precision, e.g. weights=bf16 (not for chip specs)")
    _add_script_flags(r, "print the report as JSON (docs/roofline_schema.md). Exit codes: 0 ok, 2 invalid input, "
                         "3 physically infeasible")
    r.add_argument("--chips", type=_positive_int, default=1,
                   help="chips sharing the step (adds the network rows, vlsr.rack)")
    r.add_argument("--topology", default="nvl72", choices=("nv4_a100", "dgx_h100_nvswitch", "nvl72"),
                   help="network between the chips, with --chips (default nvl72)")
    r.add_argument("--strategy", default="tp", choices=("tp", "ep", "pp", "dp"),
                   help="how the step is split, with --chips: tensor, expert, pipeline or data parallel (default tp)")
    r.add_argument("--algorithm", default="ring", choices=("ring", "tree", "in_switch"),
                   help="collective algorithm, with --chips (default ring)")

    bu = sub.add_parser("bundle", help="run a named experiment and keep everything it rests on in a folder: inputs with their hashes, engine and mapper, every operation, area, sources, "
                                         "and the command that makes it again", epilog=_EXIT_CODES + " With --check, 1 when the numbers are not the same")
    bu.add_argument("what", nargs="*", metavar="NAME | MODEL CHIP", help="an experiment of --list, or a model and a chip as for vlsr roofline")
    bu.add_argument("--list", action="store_true", dest="names", help="the named experiments")
    bu.add_argument("--out", metavar="FOLDER", help="where it goes (default: bundles/NAME)")
    bu.add_argument("--check", metavar="FOLDER", nargs="+", help="run these bundles again from the chip and model files inside them, and compare every number")
    bu.add_argument("--phase", default="decode", choices=("decode", "prefill", "train", "train_fwd", "train_bwd"), help="the step (default decode)")
    bu.add_argument("--batch", type=_positive_int, default=1, help="users (default 1)")
    bu.add_argument("--ctx", "--context", dest="ctx", type=_positive_int, default=4096, help="context length (default 4096)")
    bu.add_argument("--against", metavar="CHIP", help="the chip whose pace is `the same traffic`; without it only the energy of a chip that never idles is given")
    _add_script_flags(bu, "print bundle.json, or with --check what differs, as JSON")

    m = sub.add_parser("compare", help="two chips on one model: in how many of 100 assumed scenarios the faster (or the more frugal) one stays ahead, "
                                        "given the errors each boundary and each side carries", epilog=_EXIT_CODES)
    m.add_argument("model", help=_MODEL_HELP)
    m.add_argument("chip_a", help="chip spec, design or hardware YAML, or preset name")
    m.add_argument("chip_b", help="the chip to hold against it")
    m.add_argument("--phase", default="decode", choices=("decode", "prefill"), help="what is compared (default decode)")
    m.add_argument("--batch", type=_positive_ints, default="1", help="batch sizes, comma separated (default 1)")
    m.add_argument("--ctx", "--context", dest="ctx", type=_positive_int, default=4096, help="context length (default 4096)")
    m.add_argument("--jobs", type=_positive_int, default=2, help="points run at once (default 2)")
    m.add_argument("--draws", type=_positive_int, default=4000, help="times the errors are drawn (default 4000)")
    _add_script_flags(m, "print the comparison as JSON, each boundary's error and its source included. Exit codes: 0 ok, 2 invalid input")

    ci = sub.add_parser("circuit", help="what a circuit of yours does to a whole step of a model: put it in place of one of our blocks. Without a block: the blocks, and the "
                                        "most a circuit in each could do", epilog="values: a factor (x0.5), a change (-30%) or a number in the block's unit; what is not given stays ours. " + _EXIT_CODES)
    ci._negative_number_matcher = re.compile(r"^-(\d+\.?\d*|\.\d+)%?$")          # -30% is a value: before Python 3.14 argparse takes it for an option
    ci.add_argument("block", nargs="?", help="mac:int8, mac:bf16, lane, sram, bus, hbm_phy or bond")
    for option, what in (("energy", "energy of one use"), ("write-energy", "energy to write one bit, for sram"), ("idle-energy", "clock energy of a clock without work"), ("period", "shortest clock period, typical corner, ns"),
                         ("leakage", "leakage power, W"), ("area", "area, um2")):
        ci.add_argument(f"--{option}", dest=option.replace("-", "_"), metavar="VALUE", help=what)
    ci.add_argument("--error", type=_share, default=0.0, metavar="SHARE", help="how well you know your numbers, one sigma: 0.2 for 20%%; carried to the answer")
    ci.add_argument("--name", default="your circuit", help="what to call it in the answer")
    ci.add_argument("--source", default="as you stated it", help="where your numbers come from; kept with the answer")
    rtl = ci.add_argument_group("your Verilog, in place of our mac:int8, mac:bf16, or the multiply-add of a lane", "synthesized, placed, routed and simulated on NanGate45 before the answer; needs Docker (openroad/orfs) and Icarus Verilog")
    rtl.add_argument("--rtl", nargs="+", metavar="FILE", help="the design. It must compute y = c + a * w: a, w signed 8 bits and c, y signed 32, or a, w BF16 and c, y FP32, or all FP32 for lane. Registers inside are found by themselves")
    rtl.add_argument("--top", metavar="MODULE", help="its top module")
    rtl.add_argument("--ports", metavar="a=X,w=Y,...", help="your names for the ports a, w, c, y and clk")
    rtl.add_argument("--tie", metavar="rst=0,...", help="inputs to hold at a value")
    rtl.add_argument("--param", metavar="W=32,...", help="parameters of the top module")
    rtl.add_argument("--include", action="append", metavar="FOLDER", help="where `include files are, if not beside the design; may be repeated")
    rtl.add_argument("--zeros", type=float, default=0.0, metavar="SHARE", help="share of the activations that are zero: 0.25, 0.5 or 0.75 (default 0)")
    rtl.add_argument("--clock", type=float, metavar="NS", help="clock to lay it out for, typical corner (default 3.138, as ours were)")
    rtl.add_argument("--spice", action="store_true", help="simulate one cell as transistors as well, to see how many of its glitches are real; needs ngspice, 2 to 15 minutes and up to an hour without registers inside")
    rtl.add_argument("--work", metavar="FOLDER", help="keep the netlist, the layout and the logs")
    ci.add_argument("--chip", default="nw45_vlsr_realistic", help="a chip spec of ours or your own (default nw45_vlsr_realistic, 45 nm)")
    ci.add_argument("--model", default="qwen3_8b", help=_MODEL_HELP)
    ci.add_argument("--step", action="append", choices=("generating", "forward", "backward"), help="only this step; may be repeated (default all three)")
    ci.add_argument("--save", metavar="FOLDER", help="write the answer as JSON, CSV and text")
    _add_script_flags(ci, "print the answer as one JSON object")

    la = sub.add_parser("layer", help="count what a layer you wrote in PyTorch does, and say on which chips, contexts and numbers of users it wins against another one", epilog=_EXIT_CODES)
    la.add_argument("layer", help="FILE.py:CLASS, a torch.nn.Module with forward(x); state(batch, context) and step(x, state) for generating. The file is run as code. Or gqa, mla, gdn or mamba2")
    la.add_argument("--against", default="gqa", help="the layer it is compared with, given the same way (default gqa, grouped-query attention)")
    la.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="an argument of your layer's constructor; may be repeated")
    la.add_argument("--op", action="append", default=[], metavar="CALL=N", help="operations for each output element of a PyTorch call that is reported as not counted; may be repeated")
    la.add_argument("--width", type=_positive_int, default=2048, help="width of the model (default 2048)")
    la.add_argument("--users", "--batch", dest="users", type=_positive_int, default=16, help="users served together (default 16)")
    la.add_argument("--ctx", "--context", dest="ctx", type=_positive_int, default=32768, help="tokens each user has when a new one is made (default 32768)")
    la.add_argument("--tokens", type=_positive_int, default=4096, help="tokens of the forward and backward pass (default 4096)")
    la.add_argument("--time", action="store_true", help="add times on an A100. Rough: from half to 1.35 times what was measured")
    _add_script_flags(la, "print the answer as one JSON object")

    fo = sub.add_parser("follow", help="one change, followed from the circuit or the operation to one chip and to hundreds: what is left of it, and what took the rest. "
                                        "Without a change: the most each part of the step could give", epilog=_EXIT_CODES)
    fo.add_argument("what", nargs="?", help="a circuit (mac:bf16, mac:int8, lane, sram, bus, hbm_phy), a part of the step (attention, recurrence, feed-forward, experts, norms and sums, embedding, optimizer), one operation by name, or network")
    fo.add_argument("--faster", metavar="GAIN", help="an assumed gain for a part or the network: 20%%, or 1.5x")
    for option, said in (("energy", "energy of one use"), ("write-energy", "energy to write one bit, for sram"), ("idle-energy", "clock energy of a clock without work"), ("period", "shortest clock period, typical corner, ns"),
                         ("leakage", "leakage power, W"), ("area", "area, um2")):
        fo.add_argument(f"--{option}", metavar="VALUE", help=f"for a circuit: {said}; x0.8, -30%% or a number")
    fo._negative_number_matcher = re.compile(r"^-(\d+\.?\d*|\.\d+)%?$")          # as for circuit
    fo.add_argument("--source", help="where your number comes from; kept with the answer")
    fo.add_argument("--model", default="qwen3_8b", help=_MODEL_HELP)
    fo.add_argument("--chip", default="nw45_vlsr_realistic", help="a preset or a chip file (default nw45_vlsr_realistic; circuits go into our own designs only)")
    fo.add_argument("--phase", default="forward", choices=("generating", "prompt", "forward", "backward", "training"), help="which step (default forward)")
    fo.add_argument("--batch", type=_positive_int, help="sequences on one chip (default 16 generating, else 1)")
    fo.add_argument("--ctx", "--context", dest="ctx", type=_positive_int, default=4096, help="tokens of each (default 4096)")
    fo.add_argument("--chips", type=_positive_ints, default="8,32,576", help="numbers of chips, comma separated (default 8,32,576)")
    fo.add_argument("--split", default="tp,dp", help="how the model is split over them, comma separated: tp by tensor, dp by data, pp by layers, ep by experts (default tp,dp)")
    fo.add_argument("--topology", default="nvl72", help="the network between them, as in vlsr rack (default nvl72)")
    _add_script_flags(fo, "print the answer as one JSON object")
    next(option for option in fo._actions if option.dest == "no_cache").help = "simulate the step again and keep nothing (same as VLSR_NO_CACHE=1); without it a step already simulated is read from ~/.cache/vlsr/follow"

    me = sub.add_parser("memory", help="where the KV cache should live: the chip's own memory, the server's DRAM, CXL memory, LPDDR or flash, with speed, pauses, energy and capacity for each", epilog=_EXIT_CODES)

    me.add_argument("--chip", default="nvidia_a100_sxm4_80gb", help="a preset with a known host link, or any chip with a link stated in --tiers (default nvidia_a100_sxm4_80gb)")
    me.add_argument("--model", default="qwen3_8b", help=_MODEL_HELP)
    me.add_argument("--context", type=_positive_ints, default="8192,32768,131072", help="cached tokens a user, comma separated (default 8192,32768,131072)")
    me.add_argument("--users", type=_positive_int, default=16, help="users generating at once (default 16)")
    me.add_argument("--tiers", metavar="FILE", help="your own memories and host link, in the form of data/host/memory_tiers.yaml")
    _add_script_flags(me, "print the answer as one JSON object")

    tr = sub.add_parser("traffic", help="requests that arrive at random on one chip with continuous batching: time to first token and per token at the median, 95% and 99%, "
                                        "the highest rate within your limits, and why the slow ones were slow".replace("%", "%%"), epilog=_EXIT_CODES)
    tr.add_argument("model", nargs="?", default="llama3_1_8b", help=_MODEL_HELP)
    tr.add_argument("chip", nargs="?", default="a100_vllm_graph", help="chip spec, or preset name (default a100_vllm_graph, one A100 under vLLM)")
    tr.add_argument("--lengths", default="azure-conv", metavar="WHAT", help="azure-conv or azure-code (fetched once), a CSV of yours with columns prompt and output, or 512:128 for every request")
    tr.add_argument("--rate", type=_positive_seconds, metavar="R", help="requests a second (default: the highest that meets the limits)")
    tr.add_argument("--first-token", type=_positive_seconds, default=2.0, metavar="SECONDS", help="limit on the time to the first token (default 2)")
    tr.add_argument("--per-token", type=_positive_seconds, default=0.1, metavar="SECONDS", help="limit on a request's mean time per token after it (default 0.1)")
    tr.add_argument("--share", type=_share, default=0.99, help="share of the requests that must meet both limits (default 0.99)")
    tr.add_argument("--requests", type=_positive_int, default=4000, help="requests to simulate (default 4000)")
    tr.add_argument("--seed", type=_whole_number, default=0, help="another draw of the traffic")
    tr.add_argument("--slots", type=_positive_int, default=256, help="most requests in a batch: vLLM's max_num_seqs (default 256, vLLM's on an A100)")
    tr.add_argument("--step-tokens", type=_positive_int, default=2048, help="most tokens in a step: vLLM's max_num_batched_tokens (default 2048, vLLM's on an A100)")
    tr.add_argument("--vllm", default="0.35", choices=("0.35", "0.7", "0.5"), help="whose time between two steps on the host: 0.35 (default) plans ahead and takes none, 0.7 is early 2025, 0.5 is 2024 "
                                                                                    "and reads whole prompts before it generates")
    tr.add_argument("--host-ms", type=float, metavar="MS", help="your own time between two steps on the host, in place of that")
    tr.add_argument("--chips", type=_positive_int, default=1, help="chips that serve, each doing everything; requests go round them in turn (default 1)")
    tr.add_argument("--split", metavar="P:D", help="P chips that only read prompts and D that only generate, beside as many that do both")
    tr.add_argument("--link", type=_positive_seconds, metavar="GB/S", help="what each reading chip sends its caches over, GB a second (default 24: measured on A100s with a 200 Gb/s port each)")
    tr.add_argument("--memory-share", type=_share, default=0.9, help="share of the memory the server may fill: vLLM's gpu_memory_utilization (default 0.9)")
    _add_script_flags(tr, "print the answer as one JSON object")

    # vlsr.rack owns its options; main() hands it the arguments before this parser runs.
    sub.add_parser("rack", add_help=False, help="a model on N chips: per-level collective time and energy, scaling "
                                                "efficiency, rack power (vlsr rack --help for its options, and "
                                                "--json for one JSON object on stdout)")

    s = sub.add_parser("sweep", help="run an experiment YAML -> results/<name>.json", epilog=_EXIT_CODES)
    s.add_argument("experiment", help="experiment YAML. Relative input paths start at its directory. "
                                      "Prefix an ambiguous model file path with ./")
    s.add_argument("--output-dir", default=None, help="directory of <name>.json (default: the experiment's, else results)")
    s.add_argument("--json", action="store_true",
                   help="print the sweep as one JSON object on stdout and write no file unless --output-dir names a place")
    s.add_argument("--quiet", action="store_true", help="print only the final point count and output path")
    s.add_argument("--verify-mapper", nargs=len(_VERIFY_ARGS), metavar=_VERIFY_ARGS, default=None,
                   help="compare the N largest matmul shapes against MAPPER (such as timeloop) "
                        "and show each point's mapper check")
    _add_build_flags(s)

    q = sub.add_parser("pareto", help="Pareto front of a sweep (runs the sweep if given an experiment YAML)",
                       epilog=_EXIT_CODES + " A front with no candidate is infeasible.")
    q.add_argument("source", help="experiment YAML or sweep results JSON")
    q.add_argument("--objectives", default="tokens_per_s,tokens_per_j", metavar="METRIC[,METRIC]",
                   help="metrics the front trades off, each in its own better direction: tokens_per_s, tokens_per_j and "
                        "throttle_factor up; j_per_token, step_time_s, power_w and power_density_w_mm2 down "
                        "(default %(default)s)")
    q.add_argument("--min", action="append", default=[], metavar="METRIC=V", help="keep points at or above V")
    q.add_argument("--max", action="append", default=[], metavar="METRIC=V", help="keep points at or below V")
    q.add_argument("--include-infeasible", action="store_true", help="rank infeasible points too")
    q.add_argument("--allow-mixed-terms", action="store_true",
                   help="rank records whose cost terms differ (flagged in the output)")
    q.add_argument("--json-out", default=None, metavar="FILE", help="write the front as JSON here")
    q.add_argument("--json", action="store_true",
                   help="print the front as one JSON object on stdout and write no file unless --json-out names it")

    c = sub.add_parser("calibrate", help="fit per-op-class efficiency from a torch.profiler Chrome trace")
    c.add_argument("--hw", required=True, help="hardware preset name or YAML path")
    c.add_argument("--model", required=True, help="op-table JSON, or with --phase/--batch/--seq a " + _MODEL_HELP)
    c.add_argument("--trace", required=True, help="torch.profiler export_chrome_trace JSON")
    c.add_argument("--map", required=True, help="YAML/JSON {op-name regex: kernel-name regex}")
    c.add_argument("--steps", type=_positive_int, default=None,
                   help="model steps in the trace (default: ProfilerStep count or 1)")
    c.add_argument("--phase", default=None, choices=_PHASES, help="required for an HF/config model")
    c.add_argument("--batch", type=_positive_int, default=None, help="required for an HF/config model")
    c.add_argument("--seq", type=_positive_int, default=None, help="required for an HF/config model")
    c.add_argument("--out", default=None, help="write a calibrated hardware YAML here")
    c.add_argument("--json-out", default=None, metavar="FILE", help="write the fit as JSON here")
    c.add_argument("--json", action="store_true", help="print the fit as one JSON object on stdout")
    _add_build_flags(c)

    d = sub.add_parser("design", help="validate and run a technology-backed system and workload",
                       epilog=_EXIT_CODES + " Without --json an infeasible design exits 2.")
    d.add_argument("config", nargs="?", help="system and workload or serving graph YAML. Relative input paths start "
                                            "at its directory. Prefix an ambiguous model file path with ./")
    mode = d.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list reference architecture classes and exploratory examples")
    mode.add_argument("--catalog", action="store_true",
                      help="list memory, attachment and compute options, including the routed Gemmini block "
                           "library that meshes are assembled from")
    mode.add_argument("--show", metavar="SYSTEM", help="print a copyable reference or exploratory configuration")
    mode.add_argument("--inspect", action="store_true", help="validate hardware and show derived quantities")
    mode.add_argument("--quick-look", action="store_true", help="estimate a process-node lane from a roadmap")
    mode.add_argument("--memory-table", action="store_true",
                      help="tabulate each memory tier's capacity, bandwidth, energy, latency, die and sources")
    d.add_argument("--json-out", help="write rates, constraints and provenance as JSON")
    _add_script_flags(d)
    d.add_argument("--detail", action="store_true", help="include per-kernel records in the JSON")
    d.add_argument("--sensitivity", action="store_true", help="replay disclosed defaults on the fixed plan")
    d.add_argument("--marginal", action="store_true", help="price fixed-plan resource changes and switch points")
    d.add_argument("--write-floorplan", metavar="FILE", help="write a validated editable floorplan YAML")
    d.add_argument("--phy-depths", metavar="YAML", help="PHY block dimensions and sources for placement generation")
    d.add_argument("--floorplan-from", metavar="DEF", help="import a rectangular placement from DEF")
    d.add_argument("--lef", metavar="LEF", help="macro LEF for --floorplan-from")
    d.add_argument("--blocks", metavar="YAML", help="DEF instance, die and pin mapping for --floorplan-from")
    d.add_argument("--floorplan-svg", metavar="FILE", help="draw the accepted placement and path lengths")
    d.add_argument("--offline", action="store_true",
                   help="read Hugging Face models only from the local cache (same as HF_HUB_OFFLINE=1)")
    d.add_argument("--mapper-option", action="append", metavar="K=V",
                   help="set options.mapper_options.K for this run, overriding the YAML, "
                        "e.g. attention_split=disabled")

    b = sub.add_parser("batch", help="answer many requests (NDJSON) from warm worker processes, one JSON line each",
                       formatter_class=argparse.RawDescriptionHelpFormatter, description=_BATCH_HELP)
    b.add_argument("--input", default="-", metavar="FILE", help="NDJSON requests (default: stdin)")
    b.add_argument("--workers", type=_positive_int, default=None, metavar="N",
                   help=f"worker processes (default: the processor count less one, at most {BATCH_WORKERS})")
    b.add_argument("--timeout", type=_positive_seconds, default=BATCH_TIMEOUT_S, metavar="S",
                   help="seconds one request may run before its worker is stopped (default %(default)g)")
    b.add_argument("--full", action="store_true", help="give whole result documents instead of the headline metrics")

    x = sub.add_parser("doctor", help="check this installation: Python, evaluator, data and optional tools")
    x.add_argument("--json", action="store_true", help="print the checks as JSON")

    k = sub.add_parser("cache", help="show or remove what VLSR stored under ~/.vlsr and ~/.cache/vlsr")
    act = k.add_subparsers(dest="action", required=True, help="cache action: info or clear")
    act_info = act.add_parser("info", help="list each location, what it holds and its size")
    act_clear = act.add_parser("clear", aliases=["clean"], help="remove the caches; saved presets and tools stay",
                               description="Remove what VLSR can rebuild or download again. Presets saved from the "
                                           "workbench, tools installed there and locations set by an environment "
                                           "variable are listed and kept. Refuses while vlsr ui is running.")
    act_clear.add_argument("--all", action="store_true", dest="everything",
                           help="also remove saved presets and installed tools")
    act_clear.add_argument("--dry-run", action="store_true", help="say what would be removed, and remove nothing")
    for command in (act_info, act_clear):
        command.add_argument("--json", action="store_true", help="print one JSON object")

    u = sub.add_parser("ui", help="serve the local web interface (needs the ui extra)")
    u.add_argument("--host", default="127.0.0.1", help="interface address (default 127.0.0.1)")
    u.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    u.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    sub.add_parser("mcp", help="serve the Model Context Protocol tools over stdio (needs the mcp extra)")

    return parser


def _version() -> str:
    from vlsr._resources import RESOURCE_ROOT
    from vlsr.doctor import _version as installed

    project = RESOURCE_ROOT / "pyproject.toml"
    if project.is_file() and (stated := re.search(r'(?m)^version = "([^"]+)"', project.read_text(encoding="utf-8"))):
        return f"{stated[1]} (source checkout)"
    return installed("vlsr") or "(version unknown)"


_RUN_HELP = """\
Evaluate one model on one hardware. There are two forms:

  vlsr run --hw HW --model MODEL --phase decode --batch 1,8 --seq 4096
      a hardware preset or YAML, at the stated scenarios (the options below)
  vlsr run MODEL CHIP [--batch 1,16] [--context 8192]
      the first answer for a chip spec (examples/chips): a design card, JSON and a regime map
      (vlsr run MODEL CHIP --help for its options)"""


_UI_HINT = 'the web interface needs the ui extra: pip install ".[ui]"'


def _cmd_cache(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.user_state import clear, main as cache, report

    if reply is not None:
        if a.action == "info":
            reply.give(report())
            return EXIT_OK
        answer = clear(everything=a.everything, dry_run=a.dry_run)
        status = None if answer["ok"] else {
            "status": "error", "exit_code": EXIT_FAILED,
            "refusal_reason": f"workbench running at {answer['running_workbench']['url']}",
        }
        reply.give(answer, status)
        return EXIT_OK if answer["ok"] else EXIT_FAILED
    if a.action == "info":
        return cache("info", as_json=a.json)
    return cache("clear", as_json=a.json, everything=a.everything, dry_run=a.dry_run)


def _cmd_doctor(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.doctor import main as doctor

    if reply is None:
        return doctor()
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        code = doctor(as_json=True)
    document = json.loads(printed.getvalue())
    failed = [f"{check['name']}: {check['detail']}" for check in document["checks"] if check["status"] == "fail"]
    reply.give(document, {"status": "error", "exit_code": code, "refusal_reason": "; ".join(failed)} if code else None)
    return code


def _cmd_ui(a: argparse.Namespace) -> int:
    import importlib.util

    from vlsr.doctor import missing_ui_modules

    if missing := missing_ui_modules():
        print(f"{_prog()} ui: {_UI_HINT} (missing {', '.join(missing)})", file=sys.stderr)
        return EXIT_INVALID
    if importlib.util.find_spec("vlsr.ui_server") is None:
        print(f"{_prog()} ui: this installation has no web interface module (vlsr.ui_server)", file=sys.stderr)
        return 1
    if not 0 < a.port < 65536:
        raise ValueError(f"--port must be between 1 and 65535, got {a.port}")
    import socket

    from vlsr import ui_server
    from vlsr.ui_server import announced

    try:        # before a browser opens on whatever else serves this port
        family = socket.getaddrinfo(a.host, a.port, type=socket.SOCK_STREAM)[0][0]
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            if os.name == "posix":      # as the server does: a port that only just closed is free
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((a.host, a.port))
    except OSError as error:
        raise ValueError(f"cannot serve on {a.host} port {a.port}: {error.strerror or error}; give another --port or "
                         "--host") from None
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}/"
    if not a.no_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    print(f"Serving the VLSR interface at {url} (Ctrl+C to stop)", file=sys.stderr)
    with announced(a.port):         # so that the CLI, the MCP server and vlsr cache find it
        ui_server.serve(ui_server.app, host=a.host, port=a.port)
    return 0


def _cmd_mcp(a: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("mcp") is None:
        print(f"{_prog()} mcp: the MCP server needs the mcp extra: pip install \".[mcp]\"", file=sys.stderr)
        return EXIT_INVALID
    from vlsr.mcp_server import main as serve

    return serve()


def _missing_module(command: str, *modules: str) -> bool:
    """Say so when this installation lacks an engine module a command needs."""
    import importlib.util

    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        print(f"{_prog()} {command}: this installation has no {' or '.join(missing)} module", file=sys.stderr)
    return bool(missing)


def _cmd_roofline(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import bundled
    from vlsr.doctor import preflight

    _load_mixers(a)
    precision = _precision(a.precision)
    a.chip = bundled.chip(a.chip)
    cli_input.check_chip(a.chip)
    a.model = bundled.model(a.model)
    a.model = (cli_input.check_local_model(a.model, "vlsr roofline --chips N") if a.chips > 1 else
               cli_input.check_model(a.model))
    preflight(a.chip)
    if _missing_module("roofline", "vlsr.roofline", *(("vlsr.rack",) if a.chips > 1 else ())):
        return 1
    from vlsr.roofline import format_report as format_roofline, roofline_report

    if a.data:
        if a.chips > 1:
            raise _refuse("--data writes one chip's step; leave out --chips")
        from vlsr import export
        rep, result = export.capture(a.model, a.chip, phase=a.phase, batch=a.batch, context=a.ctx, build=_build_options(a) or None,
                                     options={"exclude_terms": list(a.exclude_term)} if a.exclude_term else None, precision=precision or None,
                                     optimizer=a.optimizer)
        for path in export.write(a.data, rep, result):
            print(f"wrote {path}", file=sys.stderr)
        if reply is not None:
            reply.give(rep)
        return 0
    rep = roofline_report(a.model, a.chip, phase=a.phase, batch=a.batch, context=a.ctx,
                          build=_build_options(a) or None,
                          options={"exclude_terms": list(a.exclude_term)} if a.exclude_term else None,
                          precision=precision or None, chips=a.chips,
                          topology=a.topology, strategy=a.strategy, algorithm=a.algorithm, optimizer=a.optimizer)
    if reply is not None:
        reply.give(rep)
    else:
        print(format_roofline(rep))
    return 0


def _cmd_bundle(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import bundle, bundled
    from vlsr.doctor import preflight

    if a.names:
        if reply is not None:
            reply.give({"experiments": bundle.experiments()})
        else:
            print("\n".join(bundle.experiments()))
        return 0
    if a.check:
        if a.what:
            raise _refuse("--check takes folders; leave out " + " ".join(a.what))
        found = []
        for folder in a.check:
            found.append(bundle.check(folder))
            if reply is None:
                print(bundle.check_text(found[-1]), flush=True)
        same = all(row["same"] for row in found)
        if reply is not None:
            reply.give({"same": same, "bundles": found}, None if same else {"status": "different", "exit_code": 1, "refusal_reason": "a bundle does not come out again"})
        return 0 if same else 1
    if len(a.what) == 1:
        if a.what[0] not in bundle.experiments():
            raise ValueError(f"{a.what[0]!r} is no named experiment: vlsr bundle --list shows them; or give MODEL CHIP")
        name, point = a.what[0], bundle.experiments()[a.what[0]]
    elif len(a.what) == 2:
        name, point = None, {"model": a.what[0], "chip": a.what[1], "phase": a.phase, "batch": a.batch, "context": a.ctx, "reference": a.against}
    else:
        raise ValueError("say what to run: a name of vlsr bundle --list, or MODEL CHIP")
    for chip in filter(None, (point["chip"], point.get("reference"))):
        cli_input.check_chip(bundled.chip(chip))
        preflight(bundled.chip(chip))
    files = bundle.make(point, name=name)
    folder = a.out or str(Path("bundles") / (name or f"{Path(point['chip']).stem}.{Path(point['model']).stem}.{point['phase']}.b{point['batch']}"))
    bundle.write(folder, files)
    if reply is not None:
        reply.give({**json.loads(files["bundle.json"]), "folder": folder})
    else:
        print(files["README.md"])
        print(f"Written to {folder}")
    return 0


def _cmd_compare(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import bundled, compare
    from vlsr.doctor import preflight

    a.chip_a, a.chip_b = bundled.chip(a.chip_a), bundled.chip(a.chip_b)
    for chip in (a.chip_a, a.chip_b):
        cli_input.check_chip(chip)
        preflight(chip)
    a.model = cli_input.check_model(bundled.model(a.model))
    rep = compare.compare(a.model, a.chip_a, a.chip_b, batches=[int(n) for n in str(a.batch).split(",")], context=a.ctx, phase=a.phase, jobs=a.jobs, draws=a.draws)
    if reply is not None:
        reply.give(rep)
    else:
        print(compare.format_report(rep))
    return 0


def _cmd_circuit(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import circuit_answer as c

    given = {o: getattr(a, o) for o in c.OPTIONS if getattr(a, o) is not None}
    if a.rtl:
        from vlsr import rtl_part

        if given or a.error:
            raise ValueError("--rtl measures the numbers: leave out --" + (next(iter(given)).replace("_", "-") if given else "error"))
        seen = rtl_part.measure(a.block or "mac:int8", a.rtl, a.top, ports=a.ports, tie=a.tie, param=a.param, include=a.include or (), zeros=a.zeros, clock_ns=a.clock or rtl_part.PERIOD_NS, spice=a.spice, work=a.work, say=lambda line: print(line, file=sys.stderr, flush=True))
        try:
            found, show = rtl_part.answer(a.block or "mac:int8", seen, chip=a.chip, model=a.model, steps=a.step, name=None if a.name == "your circuit" else a.name), rtl_part.text
        except _INPUT_ERRORS as e:                       # minutes of layout are not lost to a chip it does not fit
            if reply is None:
                print("\n".join(rtl_part.table(seen)), flush=True)
            raise ValueError(f"measured, but not followed to a token on {a.chip}: {e}") from None
        if a.save:
            c.save(found, a.save)
    elif stray := next((o for o in ("top", "ports", "tie", "param", "include", "zeros", "clock", "spice", "work") if getattr(a, o)), None):
        raise ValueError(f"--{stray} goes with --rtl FILE.v")
    elif a.block is None:
        if given:
            raise ValueError("say which block these values are for: " + ", ".join(c.BLOCKS))
        found, show = c.ceilings(a.chip, a.model, a.step), c.ceilings_text
    else:
        found, show = c.answer(a.block, given, chip=a.chip, model=a.model, steps=a.step, name=a.name, source=a.source, error=a.error), c.text
        if a.save:
            c.save(found, a.save)
    if reply is not None:
        reply.give(found)
    else:
        print(show(found))
        if a.block and a.save:
            print(f"  Saved in {a.save}")
    return 0


def _cmd_layer(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    import ast

    from vlsr import layer_answer as la

    def pairs(items, option):
        out = {}
        for item in items:
            name, eq, value = item.partition("=")
            if not eq or not name:
                raise ValueError(f"{option} {item}: give {'NAME=VALUE' if option == '--set' else 'CALL=N'}")
            try:
                out[name] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                out[name] = value
        return out
    counts = {k.removeprefix("aten::"): v for k, v in pairs(a.op, "--op").items()}
    if bad := [k for k, v in counts.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0]:
        raise ValueError(f"--op {bad[0]}: a number of operations, 0 or more")
    found = la.answer(a.layer, a.against, width=a.width, given=pairs(a.set, "--set"), users=a.users, context=a.ctx, tokens=a.tokens, operations=counts, time=a.time)
    if reply is not None:
        reply.give(found)
    else:
        print(la.text(found))
    return 0


def _cmd_follow(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import circuit_answer, follow

    given = {o: getattr(a, o) for o in circuit_answer.OPTIONS if getattr(a, o, None) is not None}
    found = follow.answer(a.what, given, faster=a.faster, model=a.model, chip=a.chip, phase=a.phase, batch=a.batch, context=a.ctx, chips=[int(n) for n in str(a.chips).split(",")],
                          splits=[s.strip() for s in a.split.split(",") if s.strip()], topology=a.topology, source=a.source)
    status = None if follow.ran(found) else _refusal([cli_input.with_hint(why) for why in follow.refusals(found)])
    if reply is not None:
        reply.give(found, status)
        return status["exit_code"] if status else 0
    print(follow.text(found, _follow_options(a)))
    return _say_refusal("follow", status)


def _follow_options(a: argparse.Namespace) -> str:
    """The step, as options, where it is not the one ``vlsr follow`` takes by itself: for the command the answer suggests."""
    import shlex

    stated = (("model", a.model, "qwen3_8b"), ("chip", a.chip, "nw45_vlsr_realistic"), ("phase", a.phase, "forward"), ("batch", a.batch, None), ("ctx", a.ctx, 4096),
              ("chips", a.chips, "8,32,576"), ("split", a.split, "tp,dp"), ("topology", a.topology, "nvl72"))
    return " ".join(f"--{name} {shlex.quote(str(value))}" for name, value, usual in stated if value != usual)


def _cmd_memory(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import memory_tiers

    found = memory_tiers.answer(a.chip, a.model, [int(n) for n in str(a.context).split(",")], a.users, a.tiers)
    if reply is not None:
        reply.give(found)
    else:
        print(memory_tiers.text(found))
    return 0


def _cmd_traffic(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import traffic

    if a.host_ms is not None and not 0 <= a.host_ms < 1e6:
        raise ValueError("--host-ms: give a time in milliseconds, 0 or more")
    found = traffic.answer(a.model, a.chip, source=a.lengths, rate=a.rate, first_token=a.first_token, per_token=a.per_token, share=a.share, requests=a.requests, seed=a.seed, slots=a.slots, tokens=a.step_tokens,
                           vllm=a.vllm, host_ms=a.host_ms, memory_share=a.memory_share, chips=a.chips, split=a.split, link=a.link, say=lambda line: print(line, file=sys.stderr))
    if reply is not None:
        reply.give(found)
    else:
        print(traffic.text(found))
    return 0


def _rack_topology(name: str) -> str:
    from vlsr import rack

    try:
        return rack._topology(name)
    except ValueError:
        near = cli_input.did_you_mean(cli_input.similar(name, rack.TOPOLOGIES, 1))
        raise argparse.ArgumentTypeError(f"no network {name!r}; use one of {', '.join(rack.TOPOLOGIES)}, or a torus such as torus2d:8x8{near}") from None


def _check_rack_options(argv: Sequence[str]) -> List[str]:
    """Refuse a chip count, batch or context below 1, or an unknown format, choice or option, before vlsr.rack, which
    parses its own options, prices it. Gives back MODEL and CHIP, wherever they stand among the options."""
    from vlsr import rack

    counts = _Parser(prog=f"{_prog()} rack", add_help=False,
                     usage="%(prog)s MODEL CHIP [--gpus 1,8,72] [--batch N] [--context N] [options]",
                     epilog=_EXIT_CODES)
    counts.add_argument("--gpus", type=_positive_ints)
    counts.add_argument("--batch", type=_positive_int)
    counts.add_argument("--context", type=_positive_int)
    counts.add_argument("--port-fraction", type=_share)
    counts.add_argument("--phase", choices=rack.PHASES)
    counts.add_argument("--topology", type=_rack_topology)
    counts.add_argument("--strategy", choices=rack.STRATEGIES + rack.RANK_SPLITS)
    counts.add_argument("--formats", choices=("released", "native", "chip"))
    counts.add_argument("--optimizer", choices=("adamw", "muon", "sgdm", "lion"))
    counts.add_argument("--recompute", choices=("layers",))
    counts.add_argument("--zero", action="store_true")
    counts.add_argument("--expert-tokens", choices=("distribution", "busiest_rank"))
    for option in ("--group", "--stages"):
        counts.add_argument(option, type=_positive_int)
    counts.add_argument("--algorithm", choices=rack.ALGORITHMS)
    counts.add_argument("--precision", action="append")
    for option in ("--cache", "--json-out"):
        counts.add_argument(option)
    for option in ("--no-cache", "--json", "--help", "-h"):
        counts.add_argument(option, action="store_true")
    stated, rest = counts.parse_known_args(list(argv))
    if unknown := [word for word in rest if word.startswith("-") and not re.fullmatch(r"-\d.*", word)]:
        if not (stated.help or stated.h):
            counts.error("unrecognized arguments: " + " ".join(unknown))
    if (stated.recompute or stated.zero) and stated.phase != "train":
        counts.error("--recompute and --zero change a whole training step: add --phase train")
    _precision(stated.precision)
    return [word for word in rest if word not in unknown]


def _cmd_rack(argv: Sequence[str], reply: Optional[_Reply] = None) -> int:
    from vlsr import bundled
    from vlsr.doctor import preflight

    if _missing_module("rack", "vlsr.rack"):
        return 1
    argv, places = list(argv), _check_rack_options(argv)
    if len(places) == 2:
        model, chip = places
        resolved_chip = bundled.chip(chip)
        cli_input.check_chip(resolved_chip)
        argv[argv.index(chip)] = resolved_chip
        argv[argv.index(model)] = cli_input.check_local_model(bundled.model(model), "vlsr rack")
        preflight(resolved_chip)
    from vlsr.rack import main as rack

    # vlsr.rack owns its options and writes its rows to --json-out: take them from there, then write the caller's file.
    own = _Parser(prog=f"{_prog()} rack", add_help=False)
    own.add_argument("--json", action="store_true")
    own.add_argument("--json-out")
    ours, rest = own.parse_known_args(argv)
    with tempfile.TemporaryDirectory(prefix="vlsr-rack-") as scratch:
        path = Path(scratch) / "rows.json"
        code = rack([*rest, "--json-out", str(path)])
        rows = json.loads(path.read_text())
    if ours.json_out:
        _write_json(Path(ours.json_out), rows)
    skipped = [row["skipped"] for row in rows if "skipped" in row]
    status = _refusal(skipped) if rows and len(skipped) == len(rows) else None
    if status and _phase_of(argv) == "train" and "each chip needs" in status["refusal_reason"]:
        status["refusal_reason"] += ". A training step needs less with --recompute layers, which makes each layer's inner values again, and, split by data, with --zero"
    if reply is None:
        return _say_refusal("rack", status) or code
    reply.give({"kind": "vlsr.rack/1", "rows": rows}, status)
    return code


def _say_refusal(command: str, status: Optional[Dict[str, Any]]) -> int:
    """Without --json: the reason there is no answer on stderr, and the exit code."""
    if not status or not status["exit_code"]:
        return EXIT_OK
    sys.stdout.flush()      # the report first, where both streams go to one place
    label = "infeasible" if status["status"] == "infeasible" else "error"
    print(f"vlsr {command}: {label}: {cli_input.with_hint(status['refusal_reason'])}", file=sys.stderr)
    return status["exit_code"]


def _write_json(path: Path, obj: Any) -> None:
    from vlsr.rack import write_atomic

    write_atomic(path, _strict_json(obj, indent=1))


def _design_document(result: dict) -> dict:
    from vlsr.chip_names import design_json_aliases
    from vlsr.design import _check_finite_numbers

    _check_finite_numbers(result, "result")
    return design_json_aliases(result)


def _write_design_json(path: Path, result: dict) -> None:
    from vlsr.rack import write_atomic

    write_atomic(path, json.dumps(_design_document(result), indent=1, default=str, allow_nan=False))


def _give_design(a: argparse.Namespace, reply: Optional[_Reply], result: dict,
                 status: Optional[Dict[str, Any]] = None) -> None:
    """Hand a design command's document to --json-out and to --json."""
    if a.json_out:
        _write_design_json(Path(a.json_out), result)
    if reply is not None:
        reply.give(_design_document(result), status)


def _cmd_run(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.asserted import studied

    with studied(a.sensitivity):
        return _run_command(a, reply)


def _run_command(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import bundled
    from vlsr.run import ModelSource, make_scenario, run, safe_name

    _load_mixers(a)
    asked = a.model
    precision = _precision(a.precision, optimizer=True)
    verify = _verify_request(a.verify_mapper)
    cli_input.check_hardware(a.hw)
    a.model = cli_input.check_model(bundled.model(a.model))
    parallelism = {k: getattr(a, k) for k in ("tp", "pp", "ep", "dp") if getattr(a, k)}
    overrides = _kv(a.overrides, "set")
    build = _build_options(a)
    scenario_flags = ([x for x in (a.phase, a.batch, a.seq, a.optimizer) if x is not None] + list(parallelism)
                      + list(precision) + list(build))
    if ModelSource(a.model).is_fixed and scenario_flags:
        raise _refuse("--model is an op-table JSON (a fixed workload): --phase/--batch/--seq/--tp/--precision/"
                         "--optimizer and build options do not apply; rebuild the table for another scenario")
    scenarios = []
    if not ModelSource(a.model).is_fixed:
        missing = [f"--{n}" for n, v in (("phase", a.phase), ("batch", a.batch), ("seq", a.seq)) if v is None]
        if missing:
            raise _refuse(f"--model {a.model} needs a scenario: give {', '.join(missing)} (there is no default)")
        if a.optimizer and a.phase in ("prefill", "decode"):
            raise _refuse(f"--optimizer applies to a training phase, not to --phase {a.phase}")
        if a.phase not in ("prefill", "decode"):
            # The defaults of vlsr roofline and vlsr rack, which refused here before: AdamW, and Muon's five iterations.
            from workloads.optimizers import MUON_STEPS
            a.optimizer = a.optimizer or "adamw"
            if a.optimizer == "muon" and build.get("muon_ns_iterations") is None:
                build["muon_ns_iterations"] = MUON_STEPS
        scenarios = [make_scenario(a.phase, b, s, precision, parallelism, a.optimizer)
                     for b in _csv_ints(a.batch) for s in _csv_ints(a.seq)]
    out = run(a.hw, a.model, scenarios, overrides=overrides, options=_eval_options(a),
              sens=True if a.sensitivity else None, revision=a.revision,
              verify=verify, build=build)
    reports = out.pop("_reports")
    feasible = [report is not None and report.feasible for report in reports]
    reasons = [reason for report, row in zip(reports, out["results"])
               for reason in ([row["error"]] if report is None else report.infeasibility_reasons)]
    status = (None if True in feasible else {**_ANSWERED, "status": "unverified"} if None in feasible
              else _refusal([cli_input.with_hint(reason) for reason in reasons]))
    if reply is not None:
        if a.json_out:
            _write_json(Path(a.json_out), out)
        reply.give(out, status)
        return EXIT_OK
    from vlsr.evaluate import format_report

    for rep, res in zip(reports, out["results"]):
        if rep is None:
            sc = res.get("scenario") or {}
            print(f"{out['hardware']} | {a.model} | {sc.get('phase')} B={sc.get('batch')} S={sc.get('seq_len')}: "
                  f"ERROR {res['error']}\n")
            continue
        print(format_report(rep, top=a.top))
        _print_default_assumptions(rep.default_assumptions)
        _print_scenario_defaults(res)
        _print_asserted(rep.asserted)
        _print_cost(res.get("cost_proxy"))
        _print_cost_missing(res)
        if res.get("mapper_check"):
            _print_mapper_check(res["mapper_check"])
        if res.get("sensitivity"):
            sens = {k: v for k, v in res["sensitivity"].items() if not k.startswith("_")}
            def weight(v):
                return max(abs(v.get("tokens_per_j") or 0), abs(v.get("tokens_per_s") or 0))
            ranked = sorted(sens.items(), key=lambda kv: -weight(kv[1]))[: (a.top or len(sens))]
            w = max(len(k) for k, _ in ranked) if ranked else len("parameter")
            print(f"  {'sensitivity d log(metric) / d log(param)':<{w}}  tokens/J  tokens/s")
            for k, v in ranked:
                if "error" in v:
                    print(f"  {k:<{w}}  error: {v['error']}")
                else:
                    energy = v["tokens_per_j"]
                    text = "—" if energy is None else f"{energy:+.3f}"
                    print(f"  {k:<{w}}  {text:>8}  {v['tokens_per_s']:+8.3f}")
        print()
    # A run that evaluated nothing leaves no default file behind.
    if a.json_out or (not a.no_json and any(report is not None for report in reports)):
        path = Path(a.json_out or f"results/run_{safe_name(out['hardware'])}_{safe_name(asked)}.json")
        _write_json(path, out)
        print(f"wrote {path}")
    return _say_refusal("run", status)


def _print_mapper_check(mc: Dict[str, Any], *, point: Optional[int] = None) -> None:
    ref, m = mc["reference"], mc["mapper"]
    label = f"point {point} " if point is not None else ""
    print(f"  {label}mapper check {ref} vs {m}: {mc.get('status')}"
          + (f"; geomean {m}/{ref} compute cycles {mc['geomean_cycle_ratio']:.3g}"
             if "geomean_cycle_ratio" in mc else ""))
    for role, name in (("reference", ref), ("candidate", m)):
        arm = mc["arms"][role]
        if arm["feasible"] is not None:
            status = "feasible" if arm["feasible"] else "INFEASIBLE (rejected model)"
            print(f"    {role} {name}: {status}")
            for reason in arm["infeasibility_reasons"]:
                print(f"      {reason}")
    for row in mc.get("shapes", []):
        if "error" in row:
            print(f"    {row['op']}: error {row['error']}")
        elif row.get("status") in ("fallback", "infeasible"):
            reasons = [
                f"{name} used {row[name + '_used_mapper']} ({row[name + '_fallback_reason']})"
                for name in (ref, m) if name + "_fallback_reason" in row
            ]
            if row["status"] == "infeasible":
                reasons.insert(0, "comparison skipped for infeasible arm")
            print(f"    {row['op']}: {'; '.join(reasons)}")
        elif row.get("status") == "same mapper":
            print(f"    {row['op']}: both sides used {row[m + '_used_mapper']}")
        elif row.get("cycle_ratio") is not None:
            ref_used = row.get(ref + "_used_mapper", ref)
            mapper_used = row.get(m + "_used_mapper", m)
            print(f"    {row['op']} {row['unit']} {row['shape']} {row['fmt']}: "
                  f"{ref_used} {row[ref + '_compute_cycles']:.4g} compute cycles, "
                  f"{mapper_used} {row[m + '_compute_cycles']:.4g} compute cycles "
                  f"(x{row['cycle_ratio']:.3g})")
        elif row.get("status"):
            print(f"    {row['op']}: {row['status']}")


def _print_records(records: List[Dict[str, Any]], *, show_mapper_checks: bool = False) -> None:
    print(f"{'hardware':<22} {'model':<24} {'phase':<7} {'B':>5} {'S':>6} {'tok/s':>12} {'tok/J':>10} "
          f"{'W/mm2':>7} {'thr':>6}  overrides / error")
    for point, r in enumerate(records, 1):
        sc = r.get("scenario") or {}
        s = r.get("summary") or {}
        ov = ",".join(f"{k}={v}" for k, v in r.get("overrides", {}).items())
        if "error" in r:
            print(f"{r['hardware'][:22]:<22} {str(r['model'])[:24]:<24} {sc.get('phase', ''):<7} "
                  f"{sc.get('batch', ''):>5} {sc.get('seq_len', ''):>6} {'-':>12} {'-':>10} {'-':>7} {'-':>6}  "
                  f"{ov} ERROR {r['error'][:90]}")
            continue
        rate = s.get("tokens_per_s")
        efficiency = s.get("tokens_per_j")
        density = s.get("power_density_w_mm2")
        density_text = f"{density:>7.3f}" if density is not None else f"{'-':>7}"
        status = (" INFEASIBLE" if s.get("feasible") is False else
                  " UNVERIFIED" if "unverified" in (s.get("feasibility_status"), s.get("precision_status")) else "")
        print(f"{r['hardware'][:22]:<22} {str(r['model'])[:24]:<24} {s.get('phase', ''):<7} {s.get('batch', ''):>5} "
              f"{s.get('seq_len', ''):>6} {format(rate, ',.1f') if rate is not None else '-':>12} "
              f"{format(efficiency, ',.2f') if efficiency is not None else '-':>10} "
              f"{density_text} {s['throttle_factor']:>6.3f}  {ov}{status}")
        if show_mapper_checks and (check := r.get("mapper_check")):
            _print_mapper_check(check, point=point if len(records) > 1 else None)


def _sweep_status(records: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The status of a sweep: refused only when every point is."""
    feasible = ["error" not in record and (record.get("summary") or {}).get("feasible", True) for record in records]
    if not records or True in feasible:
        return None
    if None in feasible:
        return {**_ANSWERED, "status": "unverified"}
    return _refusal([reason for record in records for reason in (
        [record["error"]] if "error" in record else (record.get("summary") or {}).get("infeasibility_reasons") or
        ["the design is infeasible at this point"])])


def _cmd_sweep(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.run import sweep

    out, path = sweep(a.experiment, output_dir=a.output_dir, write=reply is None or a.output_dir is not None,
                      verify=_verify_request(a.verify_mapper), build=_build_options(a) or None)
    status = _sweep_status(out["records"])
    if reply is not None:
        reply.give({**out, **({"path": str(path)} if path else {})}, status)
        return EXIT_OK
    if not a.quiet:
        _print_records(out["records"], show_mapper_checks=True)
    n_err = sum(1 for r in out["records"] if "error" in r)
    print(f"{len(out['records'])} points ({n_err} errors) -> {path}")
    return _say_refusal("sweep", status)


def _bounds(a: argparse.Namespace) -> Dict[str, List[Optional[float]]]:
    c: Dict[str, List[Optional[float]]] = {}
    for idx, items in ((0, a.min), (1, a.max)):
        flag = ("min", "max")[idx]
        for k, v in _kv(items, flag).items():
            try:
                bound = float(v)
            except ValueError:
                bound = math.nan
            if math.isnan(bound):       # every comparison with NaN is false: the bound would hold nothing back
                raise _refuse(f"--{flag} {k}: expected a number, got {v!r}")
            c.setdefault(k, [None, None])[idx] = bound
    return c


def _sweep_file(path: Path) -> Dict[str, Any]:
    """A stored sweep: a JSON object with its records."""
    from vlsr.spec import load_mapping_file

    data = load_mapping_file(path)
    if not isinstance(data.get("records"), list) or not all(isinstance(row, dict) for row in data["records"]):
        raise ValueError(f"{path}: not a sweep result (no records); give the JSON that vlsr sweep wrote, or an "
                         "experiment YAML")
    return data


def _cmd_pareto(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.run import MAXIMIZE, MINIMIZE, pareto_front, sweep

    src, bounds = Path(a.source), _bounds(a)
    objectives = [name.strip() for name in a.objectives.split(",") if name.strip()]
    metrics = MAXIMIZE + MINIMIZE
    for name in objectives:     # before a sweep that may take minutes
        if name not in metrics:
            raise _refuse(f"--objectives: unknown metric {name!r}; choose from {', '.join(metrics)}"
                          + cli_input.did_you_mean(cli_input.similar(name, metrics, 1)))
    if not objectives:
        raise _refuse(f"--objectives: name at least one metric of {', '.join(metrics)}")
    if src.suffix in (".yaml", ".yml"):
        data, path = sweep(src, write=reply is None)
        print(f"sweep: {len(data['records'])} points -> {path}")
    else:
        data = _sweep_file(src)
    res = pareto_front(data["records"], objectives=objectives,
                       constraints={k: tuple(v) for k, v in bounds.items()},
                       require_feasible=not a.include_infeasible, allow_mixed_terms=a.allow_mixed_terms)
    if res.get("mixed_terms"):
        print(f"WARNING: these records include different cost terms: {res['mixed_terms']}")
    print(f"Pareto ({', '.join(f'{k} {v}' for k, v in res['objectives'].items())}): {len(res['front'])} of "
          f"{res['n_candidates']} candidates "
          f"(total {res['n_total']}, errors {res['n_errors']}, thermally infeasible {res['n_infeasible']}, "
          f"constraint violations {res['n_constraint_violations']})")
    if res.get("n_unverified"):
        print(f"  Unverified routing points excluded  {res['n_unverified']}")
    _print_records(res["front"])
    document = {"source": str(src), **res, "provenance": data.get("provenance")}
    if a.json_out:
        _write_json(Path(a.json_out), document)
    status = None
    if not res["n_candidates"]:
        errors = [record["error"] for record in data["records"] if "error" in record]
        status = (_refusal(errors) if errors and len(errors) == len(data["records"]) else
                  _refusal([f"no candidate among {res['n_total']} records: {res['n_errors']} errors, "
                            f"{res['n_infeasible']} infeasible, {res.get('n_unverified', 0)} unverified, "
                            f"{res['n_constraint_violations']} outside --min or --max"]))
    if reply is not None:
        reply.give({"kind": "vlsr.pareto/1", **document}, status)
    return _say_refusal("pareto", status) if reply is None else EXIT_OK


def _cmd_calibrate(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr import bundled, calibrate as cal
    from vlsr.run import ModelSource, load_hw, make_scenario

    cli_input.check_hardware(a.hw)
    a.model = cli_input.check_model(bundled.model(a.model))
    hw = load_hw(a.hw)
    build = _build_options(a)
    src = ModelSource(a.model, build=build)
    if src.is_fixed and build:
        raise _refuse("--model is an op-table JSON (a fixed workload): build options do not apply")
    if not src.is_fixed and None in (a.phase, a.batch, a.seq):
        raise _refuse("calibrate with an HF/config model needs --phase, --batch and --seq")
    wl = src.workload(None if src.is_fixed else make_scenario(a.phase, a.batch, a.seq))
    res = cal.calibrate(hw, wl, cal.load_trace(a.trace), cal.load_mapping(a.map), steps=a.steps)
    print(cal.format_calibration(res))
    if a.out:
        cal.write_calibrated_yaml(a.hw, res, a.out)
        print(f"wrote {a.out}")
    if a.json_out:
        _write_json(Path(a.json_out), res.to_dict())
    if reply is not None:
        reply.give({"kind": "vlsr.calibration/1", **res.to_dict()})
    return 0


def _public_label(key, tiers, roles=None):
    kind, _, name = key.partition(":")
    label = {
        "on_die": "on-die wire", "interposer_25d": "silicon interposer", "board_serdes": "board SerDes",
        "fabric_within": "intra-package link", "fabric_between": "inter-package link",
        "within": "intra-package link", "between": "inter-package link", "static": "idle power",
        "static:clock_tree": "clock tree",
        "grid_loss": "load-dependent on-die grid loss", "static:grid_loss": "standby on-die grid loss",
    }
    if kind == "memory":
        return f"{_friendly_name(tiers.get(name, {}).get('technology', name))} ({name})"
    if kind == "link":
        return label.get(name, _friendly_name(name))
    if kind == "grid_loss" and name:
        return f"{label[kind]} ({name})"
    if kind == "static" and name.startswith("grid_loss:"):
        return f"{label['static:grid_loss']} ({name.split(':', 1)[1]})"
    roles = roles or {}
    if kind == "logic_ingress":
        return f"{roles.get(name, _friendly_name(name))} operand intake"
    if kind == "clock":
        return f"{roles.get(name, _friendly_name(name))} clock"
    if kind == "compute":
        unit, _, op = name.partition(":")
        operation = "exponential" if op == "exp" else _friendly_name(op)
        role = roles.get(unit)
        return (role or _friendly_name(unit)) + (f" ({operation})" if operation else "")
    return label.get(key, _friendly_name(key))


def _friendly_name(value):
    return str(value).replace("_", " ").replace(":", " ").strip()


def _format_quantity(value, digits=None):
    if digits is None:
        digits = 2
    if 0 < abs(value) < 10 ** -digits:
        return f"{value:.4g}"
    return f"{value:,.{digits}f}"


def _bandwidth(rate):
    return _format_quantity(rate / 1e9, 1) if rate is not None else "—"


def _print_reference_classes(result):
    for title, systems, prefix in (("Reference classes", result["reference_systems"], ""),
                                   ("Exploratory examples", result["exploratory_examples"], "Template ")):
        print(title)
        for name, config in systems.items():
            tiers = ", ".join(dict.fromkeys(tier["technology"] for tier in config["tiers"]))
            label = prefix + name
            print(f"  {label:<39} {tiers}")
    print("Rate hardware presets")
    for name, preset in result.get("rate_presets", {}).items():
        print(f"  {name:<27} {preset['scope']}")


def _reference_sensitivity_metrics(row):
    if row["feasible"] is False:
        return "infeasible"
    rate, efficiency = row.get("tokens_per_s"), row.get("tokens_per_j")
    if row["feasible"] is None or rate is None or efficiency is None:
        return "unverified"
    return f"{rate:.4g} tokens/s, {efficiency:.4g} tokens/J"


def _print_catalog(result):
    print("Process nodes")
    for name, node in result["process_nodes"].items():
        print(f"  {name} ({node['technology']}, {node['openroad_platform']}): fabric {node['fabric_profile']}")
        for gap in node["unavailable"]:
            print(f"    Unavailable: {gap}")
        for component, evidence in node["components"].items():
            print(f"    {component.replace('_', ' ')}: {evidence['status']}. {evidence['scope']}")
            route = evidence.get("route")
            if route:
                period = route.get("period_ns")
                if period is None:
                    period = 1 / evidence["operating_point"]["clock_ghz"]
                print(f"      {period:g} ns, setup {route['setup_slack_ns']:g} ns, "
                      f"hold {route['hold_slack_ns']:g} ns")
            if route and isinstance(evidence.get("activity"), list):
                for window in evidence["activity"]:
                    if "bits_checked" in window:
                        print(f"      {window['pattern']} {window['dynamic_pj_per_useful_bit']:.6g} pJ/useful bit")
                    elif "incremental_energy_pj_per_mac" in window:
                        print(f"      {window['operand_source']} {window['incremental_energy_pj_per_mac']:.6g} pJ/useful MAC")
    print("Memory technology and supported attachments")
    for name, device in result["memory"].items():
        print(f"  {name:<27} {', '.join(device['attachments'])}")
    print("DRAM timing profiles include command timings, organization and the source of each device assumption.")
    print("Attachment and physical medium")
    media = {"wire_2d": "on-die wire", "interposer_25d": "silicon interposer",
             "hybrid_bond_3d": "vertical hybrid bond", "microbump_3d": "vertical microbump",
             "serdes": "board SerDes", "offchip": "off-chip link"}
    for name, attachment in result["attachments"].items():
        print(f"  {name:<27} {media.get(attachment['kind'], _friendly_name(attachment['kind']))}")
    print("Logic profile")
    for name, logic in result["logic"].items():
        print(f"  {name:<27} {logic['description']}")
    print("Routed Nangate45 Gemmini meshes")
    for mesh in result["matrix"]["banks"]:
        print(f"  {mesh['rows']}×{mesh['columns']} {mesh['format'].upper()}, "
              f"{mesh['tile_rows']}×{mesh['tile_columns']} PE tiles, tile latency {mesh['tile_latency']}, "
              f"output delay {mesh['output_delay']}, MAC pipeline {mesh['mac_pipeline_stages']}, "
              f"{mesh['fmax_ghz']:.4g} GHz, {mesh['area_mm2']:.4g} mm², "
              f"{mesh['energy_pj_per_mac']:.4g} pJ/MAC above idle, "
              f"{mesh['peak_gmac_per_s_at_routed_clock']:.4g} GMAC/s ideal")
    print(f"Routed Nangate45 Gemmini blocks ({result['matrix']['block_library']}); larger meshes are assembled "
          "from them analytically at evaluation time")
    for block in result["matrix"]["blocks"]:
        print(f"  {block['rows']}×{block['columns']} {block['format'].upper()} block, tile latency "
              f"{block['tile_latency']}, MAC pipeline {block['mac_pipeline_stages']}, "
              f"{1000 / block['certified_period_ps']:.4g} GHz with port constraints, "
              f"{1000 / block['internal_min_period_ps']:.4g} GHz internal, {block['core_area_mm2']:.4g} mm², "
              f"{block['energy_pj_per_mac']:.4g} pJ/MAC above idle")
    print(f"  Characterize a new block design once (minutes to an hour): {result['matrix']['characterize_block']}")
    defaults = result["matrix"]["defaults"].get("mac_pipeline_stages_by_rows", {})
    if defaults:
        print("  Default BF16 MAC pipeline by row count  " +
              ", ".join(f"{rows} rows with {stages} internal stages" for rows, stages in defaults.items()))
    if result["matrix"]["reference_sensitivity"]:
        print("Reference workload sensitivity by Gemmini geometry and MAC stages (shared clock)")
        for row in result["matrix"]["reference_sensitivity"]:
            name = Path(row["configuration"]).stem.replace("_", " ")
            geometry = row["geometry"]
            formats = "+".join(geometry.get("formats", ("int8", "bf16"))).upper()
            choice = (f"{geometry['matrix_rows']} rows, {formats}, "
                      f"{geometry['matrix_tile_rows']}×{geometry['matrix_tile_columns']} tiles, "
                      f"{geometry['matrix_tile_latency']} tile registers, "
                      f"{geometry['matrix_output_delay']} output registers, "
                      f"{geometry['mac_pipeline_stages']} MAC stages")
            metrics = _reference_sensitivity_metrics(row)
            print(f"  {name:<25} {choice}  {metrics}")
    print("Routed Nangate45 vector banks")
    vector = result["vector"]
    for bank in vector["banks"]:
        default = " (default)" if all(bank[name] == value for name, value in vector["defaults"].items()) else ""
        print(f"  {bank['vector_lanes']} arithmetic lanes, {bank['vector_dividers']} div/sqrt ports, "
              f"{bank['vector_pipeline_registers']} FPnew pipeline registers, {bank['vector_arithmetic']} arithmetic, "
              f"{1000 / bank['certified_period_ps']:.4g} GHz, {bank['core_area_um2'] / 1e6:.4g} mm²{default}")
    print(f"  {vector['source']}")
    if vector["reference_sensitivity"]:
        print("Reference workload sensitivity by lane, divider and pipeline-register count, and arithmetic format "
              "(shared clock)")
        for row in vector["reference_sensitivity"]:
            geometry = row["geometry"]
            choice = f"{geometry['vector_lanes']}/{geometry['vector_dividers']}/{geometry['vector_pipeline_registers']}"
            if "matrix_rows" in geometry:
                choice += f" with {geometry['matrix_rows']}-row matrix and {geometry['mac_pipeline_stages']} MAC stages"
            metrics = _reference_sensitivity_metrics(row)
            name = Path(row["configuration"]).stem.replace("_", " ")
            print(f"  {name:<25} {choice:<8} {geometry.get('vector_arithmetic', 'fp32'):<10} {metrics}")
    print("Editable fields include logic.array_count, logic.formats, logic.matrix_rows, logic.matrix_columns, "
          "logic.matrix_energy, logic.matrix_clock, logic.matrix_area, logic.mac_pipeline_stages, "
          "logic.matrix_tile_rows, logic.matrix_tile_columns, logic.matrix_tile_latency, logic.matrix_output_delay, "
          "logic.vector_lanes, "
          "logic.vector_dividers, logic.vector_pipeline_registers, logic.vector_arithmetic, "
          "tiers[].instances, tiers[].size and system.packages.")
    print("Use --show SYSTEM for copyable hardware. In an extends overlay, null removes an inherited field.")
    _print_input_evidence(result, full=True)


def _print_inspection(result):
    if result.get("kind") == "serving_graph":
        for name, inspection in result["pools"].items():
            print(f"Pool {name}")
            _print_inspection(inspection)
        for name, link in result["links"].items():
            if chips := link.get("chip_links"):
                print(f"  {name}  {_bandwidth(link['bandwidth_bytes_per_s'])} GB/s installed, "
                      f"{_bandwidth(link['aggregate_capacity_bytes_per_s'])} GB/s aggregate path capacity")
                for chip in chips:
                    price = chip["energy_pj_per_bit"]
                    energy = f"{price:g} pJ/bit" if price is not None else "energy unavailable"
                    print(f"    Chip {chip['chip']}  {chip['length_mm']:g} mm, "
                          f"{_bandwidth(chip['bandwidth_bytes_per_s'])} GB/s installed, "
                          f"{_bandwidth(chip['effective_bandwidth_bytes_per_s'])} GB/s path ceiling, {energy}")
                    for pool, adapter in chip["endpoints"].items():
                        _print_adapter_clock_model(adapter, pool)
                continue
            price = link["energy_pj_per_bit"]
            energy = f"{price:g} pJ/bit" if price is not None else "energy unavailable"
            print(f"  {name}  {_bandwidth(link['effective_bandwidth_bytes_per_s'])} GB/s, {energy}")
            for pool, path in link["endpoints"].items():
                effective = path.get("effective_bandwidth_bytes_per_s")
                external = path.get("external_clock_ghz")
                bounds = (f", {_bandwidth(effective)} GB/s effective" if effective is not None else "")
                if external is not None:
                    bounds += f", external clock {external:g} GHz"
                print(f"    {pool} on {path['host']}  {_bandwidth(path['bandwidth_bytes_per_s'])} GB/s at "
                      f"{path['clock_ghz']:g} GHz{bounds}, {path['energy_pj_per_bit']:g} pJ/bit")
                _print_adapter_clock_model(path, pool)
            if link.get("length_source"):
                print(f"  Serving link {name}  {link['length_mm']:.1f} mm ({link['length_source']})")
            if circuits := link.get("link_circuits"):
                _print_link_circuits({name: circuits})
        return
    fabric = result["fabric"]
    _print_rate_limits(fabric)
    _print_input_evidence(fabric, full=True)
    _print_asserted(fabric.get("asserted", {}))
    _print_carrier_interface(fabric.get("carrier_link"))

    print("Weight-delivery ceilings per chip (GB/s)")
    print(f"  {'Tier':<14} {'Pin peak':>10} {'Stream':>10} {'Attach':>10} {'Controller':>11} "
          f"{'Staging':>10} {'Intake':>10} {'Effective':>10}  Binding limit")
    for name, tier in fabric["memory"].items():
        band = tier.get("bandwidth")
        if band is None:
            continue
        cells = [_bandwidth(band.get(label + "_bytes_per_s")) for label in
                 ("device_peak", "device_stream", "attachment", "controller_path", "staging",
                  "weight_port", "effective_weight")]
        binding = _friendly_name(band.get("binding") or "tier does not hold weights")
        print(f"  {name:<14} {cells[0]:>10} {cells[1]:>10} {cells[2]:>10} {cells[3]:>11} "
              f"{cells[4]:>10} {cells[5]:>10} {cells[6]:>10}  {binding}")
        phy = tier.get("phy")
        if phy and phy.get("lanes") is not None:
            scope = phy.get("scope", "chip").replace("per rank", "per chip")
            print(f"    {phy['lanes']:,} lanes at {phy['lane_rate_gbps']:g} Gb/s per lane "
                  f"({scope})")
        if band.get("supply_exceeds_weight_ports"):
            print(f"    {name} supply exceeds logic intake. Weight delivery is capped at {_bandwidth(band['effective_weight_bytes_per_s'])} GB/s.")
        if tier.get("port_ceilings_bytes_per_s"):
            print("    Port ceilings: " + ", ".join(
                f"{direction} {_bandwidth(rate)} GB/s" for direction, rate in tier["port_ceilings_bytes_per_s"].items()))
        if tier.get("dram_timing"):
            _print_dram_timing(name, tier["dram_timing"])
            print("      Stream rate uses a pure-read, bank-striped pattern.")
    _print_memory_controllers(fabric)
    ports = fabric.get("logic", {}).get("ingress", {}).get("peak_bytes_per_s", {})
    if ports:
        print("  Peak array weight ports  " + ", ".join(f"{fmt} {_bandwidth(rate)} GB/s" for fmt, rate in ports.items()))
    _print_characterized_compute(fabric, detail=True)
    print("  Stream rates follow each tier's input evidence. Workload mixes are priced during evaluation.")
    _print_proxy_inputs(fabric)
    _print_link_circuits(fabric.get("link_circuits", {}))
    _print_cost(result.get("cost_proxy"))
    _print_cost_missing(result)

    _print_floorplan(fabric, inspect=True)
    if delivery := fabric.get("power_delivery"):
        _print_first_droop(delivery)
    if domains := result.get("clock_domains"):
        from vlsr.clock_domains import format_domains

        for line in format_domains(domains):
            print(line)


def _print_first_droop(delivery, *, file=None):
    if droop := delivery.get("first_droop"):
        print(f"    First droop | {droop['inductance_ph']:.6g} pH asserted | "
              f"{droop['first_peak_drop_v'] * 1e3:.6g} mV peak / {droop['droop_budget_v'] * 1e3:.6g} mV budget | "
              f"{droop['decap_nf']:.6g} nF in {droop['decap_area_mm2']:.6g} mm² | "
              f"first peak at {droop['first_peak_ns']:.6g} ns ({droop['resonance_ghz']:.6g} GHz LC resonance)", file=file)
    else:
        print(f"    {delivery['dynamic_droop_status']}", file=file)


def _print_carrier_interface(carrier):
    """Carrier bond opt-ins: the power-delivery payload pad share and the ESD cell on each pad."""
    if not carrier or not ({"esd", "data_fraction_source"} & set(carrier)):
        return
    print(f"  Carrier bond      {carrier['active_lanes']} lanes at {carrier['pitch_um']:g} µm pitch, "
          f"{carrier['used_pad_area_mm2']:.3f} mm² of the {carrier['window_mm2']:g} mm² window")
    if "data_fraction_source" in carrier:
        print(f"    Payload pad share  {carrier['data_fraction']:.4f} ({carrier['data_fraction_source']})")
    if "esd" in carrier:
        print(f"    Bond energy with ESD setting  {carrier['esd']['energy_pj_per_bit']:.4g} pJ/bit; "
              f"{carrier['esd']['statement']}")


def _print_floorplan(fabric, *, file=None, inspect=False):
    _print_package_network(fabric, file=file)
    plan = fabric.get("floorplan")
    if not plan:
        return
    print("  Floorplan placement-distance estimate", file=file)
    bus = plan["bus"]
    print(f"    Controller bus {', '.join(bus['layers'])} | {bus['track_share'] * 100:.4g}% track share | "
          f"{bus['clock_ghz']:g} GHz", file=file)
    for field, row in plan.get("default_assumptions", {}).items():
        value = ", ".join(row["value"]) if isinstance(row["value"], list) else f"{row['value']:g}"
        print(f"    {field} = {value} ({row['classification']}). {row['basis']} {row['sensitivity']}", file=file)
    if plan["package"]:
        package = plan["package"]
        print(f"    Package {package['width_mm']:.1f} × {package['height_mm']:.1f} mm", file=file)
    for host, die in plan["dies"].items():
        print(f"    {host} die {die['width_mm']:.1f} × {die['height_mm']:.1f} mm", file=file)
    print("    Route components per template (length min/mean/max, nominal component cost mean)", file=file)

    def route_energy(value, scope=None):
        if value is not None:
            return f"{value:.3g} pJ/bit"
        if scope:
            return f"energy in {', '.join([scope] if isinstance(scope, str) else scope)}"
        return "energy unavailable"

    for family, row in plan["route_families"].items():
        label = {"collective package": "collective package trace",
                 "collective external": "collective external trace", "controller": "controller (balanced)"}.get(family, family)
        lengths = "/".join(f"{length:.1f}" for length in row["length_mm"])
        print(f"    {label:<20} {row['count']:>3}  {lengths} mm | {route_energy(row['energy_pj_per_bit'], row.get('energy_scope'))} | "
              f"{row['latency_ns']:.3g} ns | {_bandwidth(row['installed_bytes_per_s'])} installed / "
              f"{_bandwidth(row['effective_bytes_per_s'])} effective GB/s | {', '.join(row['binding'])}", file=file)
    if overheads := plan.get("chip_overheads"):
        clock = overheads["clock_tree"]
        print(f"    Chip clock tree  {clock['sinks']} banks, {clock['wire_mm']:.3g} mm {clock['layer']}, "
              f"{clock['dynamic_w'] * 1e3:.3g} mW at {clock['clock_ghz']:.4g} GHz, "
              f"{clock['leakage_w'] * 1e3:.3g} mW leakage, insertion {clock['insertion_delay_ns']:.3g} ns, "
              f"skew {clock['skew_ns']:.3g} ns ({overheads['scope']})", file=file)
        print(f"    Power grid  IR drop {overheads['power_grid']['status']}", file=file)
    for name, network in fabric["networks"].items():
        bandwidth = network["delivery_bandwidth"]
        scope = "per hop" if network["equivalent_edges"] else "slowest active hop"
        print(f"    Collective {name} end-to-end, {scope}  "
              f"{_bandwidth(bandwidth['installed_external_bytes_per_s'])} installed / "
              f"{_bandwidth(bandwidth['effective_bytes_per_s'])} effective GB/s ({bandwidth['binding']})", file=file)
        if inspect and network["directed_edges"]:
            print(f"      {network['hop_scope']}", file=file)
            for edge in network["directed_edges"]:
                print(f"      Chip {edge['from_rank']} port {edge['from_port']} → "
                      f"chip {edge['to_rank']} port {edge['to_port']}  "
                      f"{route_energy(edge['energy_pj_per_bit'])} | {edge['latency_ns']:.3g} ns", file=file)
    if inspect:
        for route in plan["routes"]:
            length, energy, latency = (route[k] for k in ("length_mm", "energy_pj_per_bit", "latency_ns"))
            rate = _bandwidth(route.get("effective_bytes_per_s"))
            print(f"    {route['host']} {route['family']} {route['from']} → {route['to']}  "
                  f"{length:.1f} mm | {route_energy(energy, route.get('energy_scope'))} | {latency:.3g} ns | {rate} GB/s "
                  f"({route['length_source']}, {route['binding']})", file=file)
        for row in plan["track_limits"]:
            print(f"    {row['host']} {row['layer']} {row['limit']}  "
                  f"{row['used']:.1f} / {row['capacity']:.1f} {row['unit']}", file=file)


def _print_proxy_inputs(fabric):
    if fabric.get("classification") == "exploratory":
        print("  Design classification  exploratory")
    proxies = list(fabric.get("proxy_inputs", {}).items())
    for name, tier in fabric["memory"].items():
        proxies.extend((f"{name} {label}", record) for label, record in tier.get("proxy_inputs", {}).items())
    for name, proxy in proxies:
        print(f"  Model proxy | {_friendly_name(name)}")
        print(f"    Source  {proxy['source']}")
        print(f"    Scope   {proxy['scope']}")


def _print_link_circuits(links, *, file=None):
    for name, circuit in links.items():
        ethernet = circuit.get("ethernet")
        phy_detail = ethernet if isinstance(ethernet, dict) else circuit
        if alignment := phy_detail.get("pcs_alignment"):
            print(f"  PCS {name} | {alignment['blocks_between_markers_per_lane']:,} "
                  f"66-bit blocks between alignment markers per PCS lane | {alignment['source']}", file=file)
        if isinstance(ethernet, dict):
            minimum, maximum = ethernet["fiber_range_mm"]
            print(f"  PHY {name} | {ethernet['phy']} | {ethernet['standard']} | "
                  f"{ethernet['lanes_per_direction']} optical lanes per direction, "
                  f"{ethernet['strands_per_port']} strands per port", file=file)
            print(f"    Nominal per direction | {ethernet['optical_line_gbps_per_direction']:g} Gb/s optical line | "
                  f"{ethernet['mac_gbps_per_direction']:g} Gb/s MAC | "
                  f"{ethernet['client_gbps_per_direction']:.6f} Gb/s MAC client full-frame service", file=file)
            print(f"    MAC client frame payload | {ethernet['minimum_payload_octets']}–{ethernet['payload_octets']} octets "
                  f"| {ethernet['channel_status']}", file=file)
            print(f"    Fiber {ethernet['fiber_length_mm'] / 1000:g} m | modeled range "
                  f"{minimum / 1000:g}–{maximum / 1000:g} m", file=file)
            loss_min, loss_max = ethernet["normative_channel_insertion_loss_db"]
            if "nominal_wavelengths_nm" in ethernet:
                wavelengths = ", ".join(f"{wavelength:g}" for wavelength in ethernet["nominal_wavelengths_nm"])
                print(f"    Optical signaling | {ethernet['fiber_type']} WDM | "
                      f"{ethernet['signaling_gbaud_per_lane']:g} GBd {ethernet['modulation']} | "
                      f"{ethernet['pcs_encoding']} | FEC {ethernet['fec']}", file=file)
            else:
                wavelengths = f"{ethernet['wavelength_nm']:g}"
            print(f"    Optical channel | nominal {wavelengths} nm | MDI loss "
                  f"{loss_min:g}–{loss_max:g} dB | design loss budget "
                  f"{ethernet['channel_insertion_loss_budget_db']:g} dB | {ethernet['channel_condition']}", file=file)
            for key in ("optical_power_limits", "optical_receive_power_limits"):
                if limits := ethernet.get(key):
                    print(f"    {limits['scope']} | {limits['source']}", file=file)
                    for field, value in limits["values"].items():
                        label = field.removesuffix("_dbm").replace("_", " ")
                        print(f"      {label} {value:g} dBm", file=file)
            if budget := ethernet.get("module_power_budget"):
                print(f"    Default QSFP+ module power budget | {budget['maximum_w_per_module']:g} W maximum "
                      f"per module | SFF-8636 class {budget['power_class']} | {budget['part_number']}", file=file)
                print(f"      {budget['scope']} | {budget['source']} | {budget['class_source']}", file=file)
            if reference := ethernet.get("laser_component_reference"):
                print(f"    {reference['scope']} | {reference['source']}", file=file)
                for reading in reference["values"]:
                    print(f"      {reading['label']} {reading['value']:g} {reading['unit']}", file=file)
            print(f"    One-way design budget {ethernet['one_way_service_budget_ns']:.6f} ns | "
                  f"endpoint allowance {ethernet['endpoint_budget_ns']:.6f} ns | "
                  f"nominal fiber flight {ethernet['nominal_flight_ns']:.6f} ns", file=file)
            print(f"    Scope  {ethernet['scope']}", file=file)
            if basis := ethernet.get("applied_latency_basis"):
                print(f"    Applied latency | {basis}", file=file)
            for field, item in ethernet.get("characterized_inputs", {}).items():
                print(f"    {field} {item['value']:g} | {item['scope']} | {item['source']}", file=file)
            for field, reason in ethernet["unresolved_reasons"].items():
                print(f"    Unresolved {field} | {reason}", file=file)
            continue
        if ethernet:
            phy = circuit["requirements"]
            print(f"  PHY {name} | {ethernet} | {phy['lanes']} lanes at {phy['symbol_rate_gbaud']:g} GBd "
                  f"{phy['modulation']} | FEC {phy['fec']} | "
                  f"{circuit['channel_status']}", file=file)
            print(f"    Per direction  {circuit['raw_signaling_bytes_per_s'] * 8e-9:g} Gb/s signaling, "
                  f"{circuit['mac_bytes_per_s'] * 8e-9:g} Gb/s MAC, "
                  f"{circuit['full_frame_payload_bytes_per_s'] * 1e-9:.3f} GB/s full-frame payload", file=file)
            print(f"    Modeled one-way design maximum {circuit['fixed_latency_budget_ns']:.6f} ns | "
                  f"endpoint allowance {circuit['endpoint_budget_ns']:.6f} ns | "
                  f"modeled channel flight {circuit['modeled_channel_flight_ns']:.6f} ns", file=file)
            print(f"    Matched-link IEEE maximum {circuit['matched_link_standard_max_ns']:.6f} ns | "
                  f"{circuit['timing_scope']}", file=file)
            if basis := circuit.get("applied_latency_basis"):
                print(f"    Applied latency | {basis}", file=file)
            for field, item in circuit.get("characterized_inputs", {}).items():
                if item.get("basis") == "registered_design":
                    reading = f"Modeled endpoint delay {item['value']:g} ns"
                elif item.get("basis") == "paired_analog_idle":
                    reading = f"Directly terminated analog idle {item['value'] * 1e3:.6f} mW per paired lane"
                else:
                    reading = f"{field} {item['value']:g}"
                print(f"    {reading} | {item['scope']} | {item['source']}", file=file)
            if pilot := circuit.get("analog_idle_pilot"):
                print(f"    {pilot['scope']} | {pilot['source']}", file=file)
                for lane, watts in enumerate(pilot["watts_by_lane"]):
                    print(f"      Lane {lane} analog idle {watts * 1e3:.9f} mW", file=file)
            if scrambler := circuit.get("scrambler_power"):
                print(f"    KR4 scrambler and descrambler | "
                      f"{scrambler['idle_w_per_port'] * 1e3:.3f} mW idle per port | "
                      f"{scrambler['incremental_pj_per_mac_bit']:.4f} pJ/MAC bit above idle | "
                      f"{scrambler['source']}", file=file)
            for field, reason in circuit.get("unresolved_reasons", {}).items():
                print(f"    Unresolved {field} | {reason}", file=file)
            continue
        if boundary := circuit.get("clock_boundary"):
            print(f"  PHY {name} | {boundary['medium']} | {boundary['modeled_latency_ns']:g} ns modeled"
                  f" | {boundary['modeled_scope']}", file=file)
            if "missing_stage" in boundary:
                print(f"    Unresolved {boundary['missing_stage']} | {boundary['required_inputs']}", file=file)
        for field, item in circuit.get("characterized_inputs", {}).items():
            print(f"    {field} {item['value']:g} | {item['scope']} | {item['source']}", file=file)
        if reference := circuit.get("single_lane_reference"):
            print(f"  PHY {name} | {reference['classification']} | "
                  f"{reference['energy_pj_per_bit']:.6g} pJ/bit at {reference['clock_ghz']:g} GHz, "
                  f"{reference['load_ff']:g} fF and {reference['toggle_fraction']:g} toggle fraction | "
                  f"{reference['corner']} | {reference['source']} | {reference['scope']}", file=file)
            if "tx_pj_per_transfer" in reference:
                print(f"    Gross TX rail {reference['tx_pj_per_transfer']:.6g} and RX rail "
                      f"{reference['rx_pj_per_transfer']:.6g} pJ/transfer", file=file)
            if standby := reference.get("standby_default"):
                print(f"    Default nominal standby {standby['value']:.6g} W per installed payload lane "
                      f"| {standby['source']}", file=file)
            print(f"    Launch to wire {reference['launch_to_wire_ns']:.6g} ns | "
                  f"strobe to capture {reference['strobe_to_capture_ns']:.6g} ns", file=file)
            for field, reason in reference.get("unresolved_reasons", {}).items():
                print(f"    Unresolved {_friendly_name(field)} | {reason}", file=file)
            if "installed_interface_supply_work" not in reference.get("unresolved_reasons", {}):
                print(f"    {reference['idle_power_status']}", file=file)
        if lane := circuit.get("routed_lane"):
            print(f"  PHY {name} | analytical {lane['modeled_rate_gbps']:g} Gb/s per lane at "
                  f"{lane['bump_pitch_um']:g} µm bump pitch | {lane['installed_lane_gbps']:g} Gb/s declared", file=file)
        if "per_port_per_direction" not in circuit:
            continue
        lanes = circuit["per_port_per_direction"]
        print(f"  PHY {name} | {lanes['payload_lanes']} payload / {lanes['signal_lanes']} signal lanes "
              f"per port and direction | {circuit['status']}", file=file)
        if status := circuit.get("lane_rate_status"):
            print(f"    Data lane | {status}", file=file)
        terms = [f"{_friendly_name(term)} +{value:.4g} pJ/payload bit"
                 for term, value in circuit["energy_increment_pj_per_payload_bit"].items()]
        terms.extend(f"{_friendly_name(term)} +{value:.4g} ns"
                     for term, value in circuit["latency_increment_ns"].items())
        print("    " + " | ".join(terms), file=file)


def _print_dram_timing(name, timing):
    rated = timing["rated_per_instance_bytes_per_s"] / 1e9
    effective = timing["effective_per_instance_bytes_per_s"]
    if effective is None:
        print(f"    {name} DRAM  pin peak {rated:,.2f} GB/s per instance | no transfers in this call")
        return
    print(f"    {name} DRAM ({timing['instances']} instances)  pin peak {rated:,.2f} GB/s per instance | "
          f"deliverable {effective / 1e9:,.2f} GB/s per instance")
    if record := timing.get("device_record"):
        print(f"      Device timing  recorded table {record['name']} ({record['classification']}). {record['basis']}")
        for field, basis in record.get("field_classification", {}).items():
            print(f"      {field} {basis}  ({timing['timings_ns'][field]:g} ns)")
    if provenance := timing.get("timing_record_provenance"):
        print(f"      Timing source  {provenance}")
    if commands := timing.get("jesd238a_commands"):
        times = timing["timings_ns"]
        clock = commands["clock_ns"]
        fields = ("tCCD_S", "tCCD_L", "tCCD_write_S", "tCCD_write_L", "tPPD", "tRTW")
        schedule = ", ".join(f"{field} {times[field]:g}" for field in fields)
        print(f"      HBM3 modeled command schedule (ns)  tCK {clock:g}, {schedule}")
        print(f"      Command relationships  {commands['source']}")
        print(f"      Default column schedule  {commands['default_column_schedule_source']}")
        print(f"      Modeled all-bank refresh (ns)  tREFI {times['tREFI']:g}, tRFCab {times['tRFC_all']:g}. "
              f"{commands['refresh_recovery_source']}")
        print(f"      Device-defined schedule inputs (ns)  tWR {times['tWR']:g}, tRP {times['tRP']:g}")
        print(f"      Default device array timing  {commands['default_device_array_budget_source']}")
        print(f"      HBM3 read row close  {commands['read_row_close']}, programmed RL {times['tCL'] / clock:g}, "
              f"WL {times['tCWL'] / clock:g}, RTP {times['tRTP'] / clock:g} CK")
        print(f"      Default mode registers  {commands['default_mode_register_source']}")
        print("      Device-defined minima  " + ", ".join(commands["device_defined_minima"]))
    if timing.get("charged_service_s") is not None:
        terms = timing["loss_seconds"]
        print(f"      Charged device service {timing['charged_service_s'] * 1e3:,.3f} ms/chip | {timing['binding']}")
        wire_bytes = timing["wire_bytes"]
        if wire_bytes:
            print(f"      Read share {timing['wire_read_bytes'] / wire_bytes:.1%} of "
                  f"{wire_bytes / 2**20:,.2f} MiB on device wires")
        loss_terms = dict.fromkeys((*_DRAM_LOSS_TERMS, *terms))
        print("      Extra service (µs/chip)  " + ", ".join(
            f"{term} {terms.get(term, float()) * 1e6:,.3f}" for term in loss_terms))
        if addressed := timing.get("addressed_commands"):
            actions = ", ".join(f"{name} {count:,}" for name, count in addressed["counts"].items())
            print(f"      Addressed commands  {actions} | {addressed['scope']}")
    else:
        org = timing["organization"]
        print(f"      {org['channels_per_instance']} channels / {org['pseudochannels_per_instance']} pseudochannels"
              f" | {timing['refresh_mode'].replace('_', ' ')} refresh "
              f"({timing['refresh_blocked_fraction']:.1%} busy) | {timing['binding']}")
        terms = timing["ns_per_burst"]
        labels = ("DQ burst", "DQ turnaround", "column cadence", "command bus", "activation spacing", "bank row cycle",
                  "refresh", "controller command issue", "controller column issue", "controller burst port",
                  "simulated HBM envelope", "simulated HBM scheduler", "total")
        print("      Timing constraints (ns/burst)  " + ", ".join(
            f"{term} {terms[term]:.3f}" for term in labels if term in terms))


def _print_thermal_policy(result, *, file=None):
    policy = result.get("comparison_scope", {}).get("power_thermal_policy")
    if not policy:
        return
    constraints = result["constraints"]
    thermal = constraints.get("thermal") or {}
    if thermal.get("status") == "unchecked":
        # No screen ran: name the missing input rather than a model that did not apply.
        reason = thermal["reason"]
        reason = reason if reason.startswith("thermal unchecked:") else f"thermal unchecked: {reason}"
        print(f"  Thermal policy    {policy['thermal']} | {reason}", file=file)
        return
    model = policy["thermal_model"] or "w_per_mm2 (no thermal model stated)"
    reasons = [text for text in (*constraints.get("infeasibility_reasons", ()), *constraints.get("warnings", ()))
               if "thermal budget" in text]
    print(f"  Thermal policy    {policy['thermal']} | model {model}"
          + "".join(f" | {text}" for text in reasons), file=file)


def _print_assumed_boundary(thermal, *, file=None):
    if not thermal.get("assumed"):
        return
    print(f"    Thermal boundary [assumed] {thermal['scope']}", file=file)
    for name, text in thermal["conditions"].items():
        print(f"      {name}: {text}", file=file)
    if (margin := thermal.get("min_stage_margin_c")) is not None:
        print(f"      Smallest stage junction margin {margin:.4g} C", file=file)
    for reason in thermal.get("unsolved_package_reasons", ()):
        print(f"      Stage package heat not solved: {reason}", file=file)
    if unsolved := thermal.get("unsolved_stage_status"):
        print(f"      Unsolved stage thermal status: {', '.join(map(str, unsolved))}", file=file)
    for field, row in thermal.get("default_assumptions", {}).items():
        change = (f" | margin change {row['margin_change_c']:+.3g} C for "
                  + (f"{row['change_c']:+g} C" if "change_c" in row else f"{row['relative_change']:+.0%}")
                  if "margin_change_c" in row else "")
        print(f"      {field} {row['value']:g} [assumed]{change}", file=file)
    print(f"      Effect of changing: {thermal['effect']}", file=file)
    for reference in thermal["references"]:
        print(f"      {reference}", file=file)


def _print_thermal_constraints(constraints, *, file=None, prints_limits=False):
    thermal = constraints.get("thermal") or {}
    _print_assumed_boundary(thermal, file=file)
    loads = constraints.get("grid_transport_bounds", ())
    if not loads and thermal.get("grid_transport_bound"):
        loads = (thermal["grid_transport_bound"],)
    for load in loads:
        stage = f"Stage {load['stage']} " if "stage" in load else ""
        print(f"    {stage}Grid loss includes transport [{load['classification']}] "
              f"{load['w_per_rank']:.6g} W per rank applied before calculating loss.", file=file)
        print(f"      {load['basis']}", file=file)
    for die, row in thermal.get("pdn_grid_loss", {}).items():
        print(f"    Derived on-die grid on {die} | {row['active_grid_loss_w_per_rank']:.6g} W mean loss per active chip | "
              f"{row['installed_idle_grid_loss_w']:.6g} W installed idle loss", file=file)
    if pdn_status := thermal.get("pdn_grid_status"):
        print(f"    Derived on-die grid | {pdn_status['reason']}", file=file)
    if delivery := thermal.get("power_delivery"):
        line = f"    On-die grid on {delivery['die']}"
        if delivery.get("status") == "unqualified":
            print(f"{line} | {delivery['reason']}", file=file)
        else:
            print(f"{line} | {delivery['active_grid_loss_w_per_rank']:.6g} W mean loss per active chip | "
                  f"{delivery['installed_idle_grid_loss_w']:.6g} W installed idle loss | "
                  f"{delivery['worst_grid_peak_drop_v'] * 1e3:.6g} mV worst grid drop", file=file)
            print(f"    DC drop check {delivery['dc_drop_check_v'] * 1e3:.6g} / "
                  f"{delivery['max_dc_drop_v'] * 1e3:.6g} mV | "
                  f"map for a package with {delivery['representative_package_active_ranks']} active chips", file=file)
        _print_first_droop(delivery, file=file)
    if not thermal.get("status"):
        for stage in constraints.get("stage_constraints", ()):
            _print_thermal_constraints(stage["constraints"], file=file)
        return
    label = "HotSpot thermal" if thermal.get("model", "hotspot") == "hotspot" else "Thermal basis"
    duplicate_status = False
    if prints_limits:
        from vlsr.hardware_coverage import active_constraints

        limit = active_constraints(constraints).get("thermal_constraint", {})
        duplicate_status = (thermal["status"] == limit.get("status") == "unchecked"
                            and thermal.get("model") == limit.get("model")
                            and thermal.get("missing") == limit.get("missing"))
    if not duplicate_status:
        print(f"  {label}   {thermal['status']}", file=file)
    if logic_energy := thermal.get("logic_energy_status"):
        print(f"    Temperature-dependent logic energy   {logic_energy}", file=file)
    from vlsr.thermal_characterization import clock_tree_energy_lines, energy_basis_lines

    for line in clock_tree_energy_lines(thermal.get("clock_tree_energy")):
        print(f"    {line}", file=file)
    for line in energy_basis_lines(thermal.get("logic_energy_basis", {})):
        print(f"    Energy basis   {line}", file=file)
    if reason := thermal.get("reason"):
        if not duplicate_status or reason != (
            f"missing {', '.join(limit['missing'])}" if limit["missing"] else limit.get("reason")
        ):
            print(f"    {reason}", file=file)
    if stop := thermal.get("clock_search_stop"):
        domain = thermal["clock_domain"]
        trials = ", ".join(f"x{factor:.5g}" for factor in thermal["clock_search"]["tested_factors"])
        print(f"    {stop} | {domain['name']} domain tested {trials}", file=file)
        for trial in thermal["clock_search"]["trials"]:
            if trial["status"] == stop and (reason := trial.get("reason")) and reason != thermal.get("reason"):
                print(f"    Clock x{trial['factor']:.5g}   {reason}", file=file)
    if pricing := (thermal.get("clock_search") or {}).get("rejected_trial_pricing"):
        print(f"    Clock search   {pricing}", file=file)
    if "reticle_temperature_upper_c" in thermal:
        print(f"    Reticle node upper envelope {thermal['reticle_temperature_upper_c']:.2f} C", file=file)
    if "junction_temperature_upper_c" in thermal:
        print(f"    Modeled wafer junction upper envelope {thermal['junction_temperature_upper_c']:.2f} C", file=file)
    for name, row in thermal.get("dram_temperature", {}).items():
        temperature = f" at {row['temperature_c']:.2f} C" if "temperature_c" in row else ""
        standard = f" | {row['standard']}" if "standard" in row else ""
        print(f"    DRAM {name}   {row['status']}{temperature}{standard}", file=file)
        if "band_basis" in row:
            print(f"      {row['band_basis']}", file=file)
        priced = row["priced_refresh_rate_multiplier"]
        priced_mode = row["priced_refresh_mode"].replace("_", " ")
        code = f" | {row['code_field']} {row['code']}" if "code" in row else ""
        if "refresh_rate_multiplier" in row and "standard" in row:
            print(f"      Band requires refresh x{row['refresh_rate_multiplier']:.4g}{code}", file=file)
        if "attempted_refresh_rate_multiplier" in row:
            attempted_mode = row["attempted_refresh_mode"].replace("_", " ")
            print(f"      Attempted x{row['attempted_refresh_rate_multiplier']:.4g} {attempted_mode} refresh "
                  f"at {row['attempted_refresh_command_interval_ns']:.4g} ns per command", file=file)
        if "applied_refresh_rate_multiplier" in row:
            target_rate = row["applied_refresh_rate_multiplier"]
            print(f"      Target x{target_rate:.4g} refresh"
                  f" | {row['refresh_mode'].replace('_', ' ')}"
                  f" | {row['refresh_blocked_fraction']:.3%} required bank occupancy", file=file)
            if row["timing_offsets_ns"]:
                print("      Row timing derating " + ", ".join(f"{key} +{value:g} ns"
                      for key, value in row["timing_offsets_ns"].items()), file=file)
            if "refresh_energy_j_per_rank" in row:
                print(f"      Refresh {row['refresh_energy_j_per_rank']:.6g} J per chip", file=file)
        print(f"      Priced x{priced:.4g} {priced_mode} refresh", file=file)
        for key in ("reason", "refresh_mode_reason", "energy_reason"):
            if row.get(key):
                print(f"      {row[key]}", file=file)
    if service := thermal.get("component_service_feedback"):
        residual = service["residual_c"]
        residual_text = f"{residual:.3g} C" if residual is not None else "unavailable"
        print(f"    Component service temperature {service['status']} after {service['trials']} trials"
              f" | residual {residual_text} / tolerance {service['tolerance_c']:.3g} C", file=file)
        pricing = "priced for diagnostic map" if thermal.get("sram_temperature_failures") else "priced"
        for name, temperature in service["used_temperature_c"].items():
            print(f"      {name} {pricing} at {temperature:.2f} C", file=file)
    if "margin_c" not in thermal:
        return
    print(f"    Margin {thermal['margin_c']:.2f} C at {thermal['limiting']} | ambient {thermal['ambient_c']:g} C"
          f" | clock x{thermal['operating_clock_factor']:.4g}", file=file)
    for name, row in thermal.get("junctions_by_die", {}).items():
        where = row["hotspot"]
        budget = thermal["tj_max_c"][name]
        print(f"    {name}   peak {row['peak_c']:.2f} C / limit {budget:g} C, mean {row['mean_c']:.2f} C, "
              f"hotspot ({where['x_mm']:.3g}, {where['y_mm']:.3g}) mm on {where['layer']}", file=file)
    for name, row in thermal.get("junctions_by_layer", {}).items():
        limit = thermal["tj_max_c"].get(name)
        limit_text = f" / limit {limit:g} C" if limit is not None else ""
        print(f"    {name}   peak {row['peak_c']:.2f} C{limit_text}, mean {row['mean_c']:.2f} C", file=file)
    if "operating_junction_margin_c" in thermal:
        print(f"    Combined steady and transient junction margin {thermal['operating_junction_margin_c']:.2f} C", file=file)
    for trace in thermal.get("transient_packages", ()):
        print(f"    Transient peak {trace['peak_c']:.2f} C at {trace['peak_time_s']:.6g} s on {trace['peak_junction']} "
              f"| {len(trace['samples'])} intervals | {trace['packages']} packages with "
              f"{trace['active_ranks_per_package']} active chips", file=file)
        if "grid_energy_j" in trace:
            print(f"      Scheduled grid loss {trace['grid_energy_j']:.6g} J per package", file=file)
        if envelope := trace.get("hbm_rail_envelope"):
            print(f"      HBM rail envelope margin {envelope['junction_margin_c']:.2f} C at {envelope['limiting']} "
                  f"| {envelope['limiting_time_s']:.6g} s", file=file)
        for row in trace["samples"]:
            peaks = ", ".join(f"{name} {value:.2f} C" for name, value in row["junction_peak_c"].items())
            print(f"      {row['time_s']:.6g} s | {peaks}", file=file)
    if law := thermal.get("conductivity"):
        print(f"    Conductivity converged in {law['iterations']} solves "
              f"| relative residual {law['relative_residuals'][-1]:.3g}", file=file)
        if constant := law.get("constant_conductivity"):
            change = max(constant["temperature_change_c"].values(), key=abs)
            print(f"    Temperature-dependent conductivity moves material means by up to {change:+.3g} C "
                  "against the ambient-conductivity solve", file=file)
    if wires := thermal.get("copper_links"):
        print(f"    Copper link temperature residual {wires['residuals_c'][-1]:.3g} C "
              f"across {len(wires['routes'])} routes", file=file)
        if "status" in wires:
            print(f"    Copper link lane rate ({wires['policy']}): {wires['status']}", file=file)
        for name in dict.fromkeys(row["link"] for row in wires["routes"]):
            rows = [row for row in wires["routes"] if row["link"] == name]
            fields = (("resistance_ohm", "ohm"), ("latency_ns", "ns"), ("energy_pj_per_bit", "pJ/bit"))
            quantities = " | ".join(f"{min(row[key] for row in rows):.4g} to {max(row[key] for row in rows):.4g} {unit}"
                                    for key, unit in fields)
            print(f"      {name} | {quantities}", file=file)
    feedback = thermal["leakage_feedback"]
    print(f"    Leakage {feedback['status']} | heat {sum(thermal['power_on_stack_w'].values()):.4g} W in package, "
          f"{sum(thermal['power_off_stack_w'].values()):.4g} W outside", file=file)
    clock_limits = thermal.get("characterized_clock_limits", {})
    for name, row in thermal.get("component_characterization", {}).items():
        description = (row["status"] if "status" in row else
                       f"routed period {row['clock_period_s'] * 1e9:.4g} ns"
                       if "clock_period_s" in row else
                       f"SRAM read {row['read_delay_ns']:.4g} ns, cycle {row['min_period_ns']:.4g} ns, "
                       f"read/write {row['read_pj']:.4g}/{row['write_pj']:.4g} pJ")
        if macro := row.get("physical_macro"):
            geometry = macro["geometry"]
            description += (f" | {macro['top']} {geometry['width_um']:g} × {geometry['height_um']:g} µm"
                            f" | SPICE SHA-256 {macro['artifacts_sha256']['spice']}")
            if "leakage_w" in row:
                description += f" | {row['leakage_w']:.4g} W idle per macro"
        if stock := row.get("stock_liberty"):
            area = stock["area_source"] if stock["area_um2"] is None else f"{stock['area_um2']:g} µm²"
            description += f" | {row['source']} | {stock['top']} {area} | record SHA-256 {row['sha256']}"
            if "access_energy_basis" in stock:
                description += f" | access window: {stock['access_energy_basis']}; charged: {stock['charged_access_basis']}"
                description += f" | idle: {stock['idle_power_basis']}"
            if "leakage_w" in row:
                description += f" | {row['leakage_w']:.4g} W idle per macro"
        check = clock_limits.get(name)
        if check:
            description += f" | clock {check['tested_ghz']:.4g} / limit {check['maximum_ghz']:.4g} GHz"
        print(f"    {name}   sampled at {row['temperature_c']:.2f} C | {description}", file=file)
        if row.get("physical_macro") and not thermal.get("sram_temperature_failures"):
            for corner in row["failed_corners"]:
                print(f"      Failed qualification at {corner['temperature_c']:g} °C. {corner['reason']}", file=file)
        if nominal := row.get("nominal_timing"):
            errors = ", ".join(f"{metric} {values['max_absolute_error_s'] * 1e12:.4g} ps "
                               f"({values['samples']} points)" for metric, values in nominal["errors"].items())
            print(f"      25 C nominal Liberty maximum absolute errors | {errors}", file=file)
    for field, row in thermal["default_assumptions"].items():
        delta = row.get("sensitivity")
        sensitivity = (f" | margin change {delta['margin_change_c']:+.3g} C "
                       f"for {delta['change_c']:+g} C" if delta and "change_c" in delta else
                       f" | margin change {delta['margin_change_c']:+.3g} C "
                       f"for {delta['relative_change']:+.0%}" if delta else "")
        print(f"    {field} {row['value']:g} ({row['status']}) {row['basis']}{sensitivity}", file=file)
        for case in row.get("sensitivity_cases", ()):
            outcome = f"      Replay {case['value']:g} | {case['status']}"
            if case.get("component_cost_basis"):
                outcome += f" | {case['component_cost_basis']}"
            if case.get("margin_change_c") is not None:
                outcome += f" | margin {case['margin_change_c']:+.3g} C"
            if case.get("rate_change_fraction") is not None:
                outcome += f" | throughput {case['rate_change_fraction']:+.2%}"
            if case.get("installed_stage_energy_j") is not None:
                outcome += f" | installed stage energy {case['installed_stage_energy_j']:.4g} J"
            print(outcome, file=file)
    if density := thermal.get("density_prefilter"):
        print(f"    Advisory density screen {density['w_per_mm2']:.3g}/{density['budget_w_per_mm2']:g} W/mm²", file=file)


def _print_infeasibility(reasons, *, unverified_search=False):
    verdict = "operating point unverified after clock search" if unverified_search else "infeasible"
    print(f"vlsr design: {verdict}", file=sys.stderr)
    for reason in reasons or ["no feasible power or thermal operating point"]:
        print(f"  {reason}", file=sys.stderr)


def _print_cost(cost, *, title="Installed cost proxy"):
    if not cost:
        return
    interval = cost["total_usd"]
    kind = cost.get("token_kind")
    density = cost.get(f"{kind or 'output'}_tokens_per_s_per_usd")
    text = (f"  {title}  {interval['central']:,.2f} USD "
            f"(range {interval['low']:,.2f}–{interval['high']:,.2f} USD)")
    if density is not None:
        noun = f"{kind} tokens/s" if kind in {"prompt", "query", "training"} else "tokens/s"
        text += f" | {density['central']:,.4g} {noun} per USD"
    if "switch_capital_cost_usd" in cost:
        text += f" | {cost['scope']}"
    print(text)
    for line in cost["lines"]:
        if scope := line["details"].get("scope"):
            print(f"    {line['name']}: {scope}")
    if cost.get("inventory_boundary"):
        print(f"    {cost['inventory_boundary']}")


def _print_rate_limits(hardware, metrics=None):
    from vlsr.unpublished import disclosure_lines

    if (rating := hardware.get("board_power_rating_w")) is not None:
        line = f"  Board power rating {rating:g} W per module/card"
        if basis := hardware.get("board_power_rating_basis"):
            line += f" | {basis}"
        print(line)
        if source := hardware.get("board_power_rating_source"):
            print(f"    {source}")
    for line in disclosure_lines(hardware.get("unpublished_inputs", {})):
        print(f"    {line}")
    if geometry := hardware.get("installed_hbm"):
        count = geometry.get("stack_count")
        if count is None:
            print("  Installed HBM stack count unavailable")
            if explanation := geometry.get("vendor_unpublished"):
                print(f"    {explanation}")
        else:
            line = f"  Installed HBM stacks {count}"
            if source := geometry.get("stack_count_source"):
                line += f" | {source}"
            print(line)
        if (rate := geometry.get("connected_phy_bytes_per_s")) is not None:
            print(f"    Connected HBM PHY payload ceiling {rate:g} B/s")
        if (rate := geometry.get("published_per_stack_rate_times_count_bytes_per_s")) is not None:
            line = f"    Published per-stack peak × stack count {rate:g} B/s"
            if (supply := geometry.get("rated_chip_supply_bytes_per_s")) is not None:
                line += f" | published chip rating {supply:g} B/s"
            if source := geometry.get("per_stack_rate_source"):
                line += f" | {source}"
            print(line)
    _print_dynamic_energy(metrics or {})
    coverage = (metrics or {}).get("metric_coverage", {})
    if coverage.get("step_energy") and not metrics.get("sram_temperature_failures"):
        print("  Nominal timing at stated service ceilings | energy unavailable")
        print("    Missing energy inputs: " + ", ".join(coverage["step_energy"]))
    for limitation in hardware.get("limitations", ()):
        print(f"    {limitation}")


def _print_cost_missing(result):
    from vlsr.unpublished import disclosure_lines

    unpublished = result.get("cost_unpublished", {})
    for line in disclosure_lines(unpublished):
        print(f"  Installed cost | {line}")
    missing = result.get("cost_missing", ())
    if missing:
        print("  Installed cost unavailable. Supply " + ", ".join(missing))


def _print_input_evidence(hardware, *, full=False):
    from vlsr.rate_evidence import is_estimate

    evidence = hardware.get("input_evidence", {})
    fields = evidence.get("fields", {})
    groups = {}
    estimates = []
    manifests = {}
    for path, record in fields.items():
        kind = record["kind"]
        if manifest := record.get("manifest"):
            manifests[manifest["unit"]] = manifest
        if full:
            explanation = record.get("source") or record.get("reason") or record.get("basis") or ""
            if isinstance(explanation, dict):
                explanation = f"{explanation['document']}, {explanation['location']}"
            if record.get("scope"):
                explanation += " | scope " + record["scope"]
            if record.get("inputs"):
                explanation += " | inputs " + ", ".join(record["inputs"])
            print(f"    {path} = {record['value']} [{kind.replace('_', ' ')}] {explanation}")
        material = any(path.startswith(prefix + ".") for prefix in evidence.get("material_non_characterized", ()))
        if kind in {"published", "asserted"} and material:
            group = ".".join(path.split(".")[:2])
            if group.startswith("compute."):
                group = _public_label("compute:" + group.split(".", 1)[1], {}, hardware.get("compute_labels"))
            groups.setdefault(kind, set()).add(group)
        elif is_estimate(record) and material:
            estimates.append(f"{path} = {record['value']:.6g}" if isinstance(record["value"], (int, float))
                             else f"{path} = {record['value']}")
    for kind, paths in groups.items():
        print(f"  {kind.capitalize()} hardware inputs: " + ", ".join(sorted(paths)))
    if estimates:
        print("  Estimated hardware inputs [engineering estimate]: " + ", ".join(sorted(estimates)))
    for unit, manifest in sorted(manifests.items()):
        print(f"  compute.{unit} routed capture")
        for key, value in sorted(manifest.items()):
            print(f"    {key} = {json.dumps(value, sort_keys=True)}")


def _print_default_assumptions(rows, *, file=None):
    for row in rows:
        impact = row["sensitivity"]
        if trials := impact.get("trials"):
            print(f"  {row['path']} = {row['value']} [default assumption] {row['basis']}")
            for label, case in trials.items():
                effect = case.get("error")
                if effect is None:
                    effect = f"step change {case['step_time_change_s'] * 1e6:+.6g} µs"
                    if case["tokens_per_s_change_fraction"] is not None:
                        effect += f" | tokens/s {case['tokens_per_s_change_fraction']:+.5%}"
                    kernel = case["largest_kernel_change"]
                    if kernel["time_change_s"] is not None:
                        effect += f" | largest kernel change {kernel['time_change_s'] * 1e6:+.6g} µs ({kernel['name']})"
                print(f"    {label} | {effect}")
            continue
        changes = impact.get("tokens_per_s_change_fraction", {})
        text = ", ".join(f"{label} {changes[side]:+.1%}" for label, side in (
            ("−50%", "lower"), ("+50%", "upper")) if changes.get(side) is not None)
        effect = f"tokens/s change at {text}" if text else impact.get("error", impact.get("note", "unavailable"))
        efficiency = impact.get("tokens_per_j_change_fraction", {})
        if efficiency:
            labels = (("−50%", "lower"), ("+50%", "upper"))
            effect += " | tokens/J change at " + ", ".join(
                f"{label} {efficiency[side]:+.1%}" for label, side in labels if efficiency.get(side) is not None)
        print(f"  {row['path']} = {row['value']} [default assumption] {row['basis']} | {effect}", file=file)


def _print_asserted(rows):
    for path, row in rows.items():
        print(f"  {path} = {row['value']} [{row['classification']}] "
              f"{row['source']} | scope {row['scope']}")
        if "derived_value" in row:
            print(f"    Derived value {row['derived_value']}")
        if "effect_fraction" in row:
            changes = ", ".join(f"{key} {value:+.1%}" for key, value in row["effect_fraction"].items()
                                if value is not None)
            if changes:
                print(f"    Sensitivity relative to derivation  {changes}")
        if row.get("sensitivity"):
            outcome = row["sensitivity"]
            if explanation := outcome.get("error") or outcome.get("note"):
                print(f"    Sensitivity note  {explanation}")
            elif "tokens_per_s" in outcome:
                efficiency = outcome["tokens_per_j"]
                energy = f"{efficiency:+.3f}" if efficiency is not None else "unavailable"
                print(f"    Sensitivity d log(metric) / d log(value)  "
                      f"tokens/s {outcome['tokens_per_s']:+.3f}, tokens/J {energy}")


def _print_service_latency(result):
    latency = result.get("latency") or {}
    if latency.get("call_seconds") is not None:
        print(f"  Call duration {latency['call_seconds'] * 1e3:.3f} ms")
    if latency.get("ttft_s") is not None:
        print(f"  TTFT {latency['ttft_s'] * 1e3:.3f} ms", end="")
        if latency.get("tpot_s") is not None:
            print(f" | TPOT {latency['tpot_s'] * 1e3:.3f} ms", end="")
        basis = latency.get("ttft_basis")
        if basis:
            print(f" ({basis})", end="")
        basis = (" | conditional service with incomplete timing" if latency.get("timing_status") == "incomplete"
                 else " | conditional routing estimate" if latency.get("precision_status") == "unverified" else "")
        print(basis)
    if latency.get("slo") is not None:
        if latency.get("slo_status"):
            print(f"  SLO status  {latency['slo_status']}")
            return
        unit = "prompt tokens/s" if latency.get("slo_token_kind") == "prompt" else "tokens/s"
        rate = latency["slo_tokens_per_s"]
        line = ("  SLO-constrained throughput unverified" if rate is None else
                f"  SLO-constrained throughput {_format_quantity(rate)} {unit}")
        attainment = latency.get("slo_attainment")
        if attainment is not None:
            scope = ("of isolated requests pass the service screen" if "precision_status" in latency
                     else "of requests meet latency targets")
            line += f" | {attainment:.1%} {scope}"
        if latency.get("slo_output_fraction") is not None:
            line += f" | {latency['slo_output_fraction']:.1%} of output tokens qualify"
        if latency.get("metrics_scope") == "nominal counterfactual":
            line += " | nominal counterfactual"
        print(line)
        ttft_margin = latency.get("ttft_slo_service_margin_s", latency.get("slo_service_margin_s"))
        if ttft_margin:
            tpot_margin = latency.get("tpot_slo_service_margin_s", latency.get("slo_service_margin_s"))
            print(f"  SLO screen adds {ttft_margin * 1e3:.6g} ms to TTFT"
                  + (f" and {tpot_margin * 1e3:.6g} ms to TPOT" if tpot_margin and latency.get("tpot_s") else ""))


def _print_weight_delivery(tiers):
    for name, tier in tiers.items():
        band = tier.get("bandwidth")
        if not band:
            continue
        device = _bandwidth(band["device_peak_bytes_per_s"])
        stream = _bandwidth(band["device_stream_bytes_per_s"])
        intake = band["weight_port_bytes_per_s"]
        effective = band["effective_weight_bytes_per_s"]
        binding = band["binding"]
        ineligible = binding == "tier does not hold weights" or "weight placement is ineligible" in band.get("scope", "")
        scope = "tier delivery" if ineligible else "weight delivery"
        logic = "weight placement ineligible" if ineligible else "logic intake unavailable"
        if intake is not None:
            logic = f"logic intake {_bandwidth(intake)} GB/s"
        limit = "effective rate unavailable" if effective is None else f"effective {_bandwidth(effective)} GB/s"
        print(f"    {name} {scope} per chip  installed {device} GB/s, stream {stream} GB/s, "
              f"{logic}, {limit} | binding constraint: {binding}")
        if handoff := band.get("clock_handoff"):
            print(f"      Clock crossing up to {_bandwidth(handoff['effective_bytes_per_s'])} GB/s · "
                  f"{handoff['first_read_crossing_s'] * 1e9:.6g} ns first-read crossing")
        if band.get("supply_exceeds_weight_ports"):
            print(f"      {name} supply exceeds logic intake. Weight delivery is capped at {_bandwidth(band['effective_weight_bytes_per_s'])} GB/s.")


def _print_characterized_compute(fabric, *, detail=False, effective=None, file=None):
    logic = fabric.get("logic", {})
    matrix = logic.get("matrix")
    clock_label = "compute clock" if matrix and "domain" in matrix else "shared clock"
    if matrix:
        meshes = [f"{mesh['rows']}×{mesh['columns']} {fmt.upper()} "
                  f"({mesh['mac_pipeline_stages']} internal MAC stages)" for fmt, mesh in matrix["meshes"].items()]
        print(f"  Gemmini matrix  {' and '.join(meshes)} per bank × {matrix['banks_per_rank']} banks, "
              f"{matrix['clock_ghz']:.4g} GHz nominal {clock_label}", file=file)
        if matrix.get("clock_assertion"):
            print(f"    Shared clock is {matrix['clock_assertion']}. Routed ceiling from "
                  f"{' and '.join(matrix['clock_binding'])}.", file=file)
        elif "domain" in matrix:
            print(f"    Common characterized ceiling comes from {' and '.join(matrix['clock_binding'])}.", file=file)
        else:
            print(f"    Shared clock ceiling comes from {' and '.join(matrix['clock_binding'])}.", file=file)
        print(f"    {matrix['design_dependence']}", file=file)
        for fmt, mesh in matrix["meshes"].items():
            if mesh.get("composed"):
                block, grid = mesh["library_block"], mesh["assembly"]["grid"]
                print(f"    {fmt.upper()} mesh estimated from {grid[0]}×{grid[1]} copies of the routed "
                      f"{block['rows']}×{block['columns']} block in {block['file']}, with analytical ceiling limited by the "
                      f"{mesh['assembly']['clock_binding']}; power-grid IR drop is not modelled. "
                      f"Characterize a new block design once with: {mesh['assembly_command']}", file=file)
                if cap := mesh.get("reference_clock"):
                    print(f"      Clock {mesh['fmax_ghz']:.4g} GHz: compact estimate "
                          f"{cap['estimated_compact_fmax_ghz']:.4g} GHz (not signed off) capped at the "
                          f"{cap['reference_period_ps']:,} ps period a matching implementation was signed off at "
                          f"on its {cap['floorplan']['name']} floorplan ({cap['file']})."
                          + (f" It did not close at {cap['signoff']['failing_period_ps']:,} ps."
                             if "failing_period_ps" in cap["signoff"] else ""), file=file)
                if area := mesh.get("characterized_area"):
                    how = "estimated from the measured cells of" if area["estimate"] else "measured on"
                    die = (f" The implemented die is {area['implemented_die_mm2']:.4g} mm²."
                           if "implemented_die_mm2" in area else "")
                    print(f"      Core area {area['value_mm2']:.4g} mm² {how} a separately implemented mesh of this "
                          f"geometry on a {area['floorplan']['name']} floorplan, in place of the composed "
                          f"{area['composed_area_mm2']:.4g} mm² ({area['file']}).{die} Scope: {area['scope']}", file=file)
                if measured := mesh.get("characterized_energy"):
                    print(f"      Energy per MAC, weight write and idle cycle and leakage from post-layout simulation "
                          f"of a separately implemented mesh of this geometry on a {measured['floorplan']['name']} "
                          f"floorplan ({measured['file']}). "
                          f"Limits: {' '.join(measured['limitations'])}", file=file)
                if validation := mesh.get("assembly_validation"):
                    errors = validation["relative_error"]
                    values = (("core area", "area_mm2"), ("period", "period_ps"), ("active power", "active_power_w"))
                    labels = [f"{label} {errors[key]:+.4%}" for label, key in values if errors[key] is not None]
                    print(f"      Signed error against matched flat route  {', '.join(labels)}", file=file)
        if detail:
            for fmt, mesh in matrix["meshes"].items():
                print(f"    {fmt.upper()}: {mesh['area_mm2']:.4g} mm², {mesh['fmax_ghz']:.4g} GHz ceiling, "
                      f"{mesh['energy_pj_per_mac']:.4g} pJ/MAC, {mesh['weight_shift_pj_per_write']:.4g} pJ/shift write, "
                      f"{mesh['idle_pj_per_cycle']:.4g} pJ/idle cycle, {mesh['leakage_w']:.4g} W leakage per mesh, "
                      f"{mesh['fill_drain_cycles']} fill/drain cycles", file=file)
    if routed := logic.get("routed_compute_clock"):
        source = " and ".join(routed["binding"])
        suffix = (f"{routed['clock_assertion']} with routed ceiling from {source}" if routed.get("clock_assertion")
                  else f"{source} ceiling")
        print(f"  Shared compute clock  {routed['clock_ghz']:.4g} GHz ({suffix}), "
              f"{routed['mac_pipeline_stages']} internal MAC stages", file=file)
    if detail and (arithmetic := logic.get("routed_vector_arithmetic")):
        print(f"  Native vector arithmetic  {arithmetic['source']}", file=file)
        for fmt, capture in arithmetic["precisions"].items():
            entries = [f"{op} ({row['opcode']}) {row['incremental_pj_per_op']:.4g} pJ/op at "
                       f"{row['operations_per_cycle_per_bank']:.4g} op/bank-cycle"
                       for op, row in capture["instructions"].items()]
            print(f"    {fmt.upper()} above idle  {', '.join(entries)}. "
                  f"{capture['incremental_pj_per_flop']:.4g} pJ/FLOP for plain FLOP counts.", file=file)
    bank = logic.get("vector")
    if bank:
        from vlsr.evaluate import HZ_PER_GHZ

        rate = bank["operations_per_s_per_rank"]["exp"] / HZ_PER_GHZ
        print(f"  Vector bank  {bank['vector_lanes']} arithmetic / "
              f"{bank['vector_dividers']} div/sqrt ports per bank × {bank['banks_per_rank']} banks, "
              f"{bank['vector_pipeline_registers']} FPnew pipeline registers, {bank['vector_arithmetic']} arithmetic, "
              f"{bank['clock_ghz']:.4g} GHz nominal {clock_label} ({bank['routed_ceiling_ghz']:.4g} GHz routed ceiling), "
              f"{rate:.4g} Gexp/s/rank ideal issue ceiling", file=file)
        print(f"    {bank['installed_area_mm2']:.4g} mm², {bank['installed_leakage_w']:.4g} W leakage per rank. "
              f"{bank['source']}", file=file)
        matrix_fraction = bank["matrix_peak_rate_fraction"]
        if matrix_fraction < 1 and matrix and not matrix.get("clock_assertion"):
            print(f"    Vector timing lowers the matrix clock from {bank['matrix_clock_limit_ghz']:.4g} GHz "
                  f"to {matrix['clock_ghz']:.4g} GHz and reduces nominal matrix throughput by "
                  f"{(1 - matrix_fraction):.2%}.", file=file)
        actual = (effective or {}).get(bank.get("unit"))
        if actual and actual < bank["clock_ghz"]:
            print(f"    Effective {clock_label} {actual:.4g} GHz", file=file)
        print(f"    {bank['design_dependence']}", file=file)
        if detail:
            print(f"    Clocked idle {bank['idle_pj_per_cycle']:.4g} pJ/bank-cycle", file=file)
            print(f"    {'Instruction':<20} {'Issue cycles':>13} {'Latency cycles':>15} {'pJ above idle':>15}",
                  file=file)
            for op, entry in bank["instructions"].items():
                print(f"    {op:<20} {entry['issue_cycles']:>13g} {entry['result_latency_cycles']:>15g} "
                      f"{entry['dynamic_pj']:>15.4g}", file=file)
            for op, recipe in bank["recipes"].items():
                print(f"    {op:<20} {sum(recipe['instructions'].values()):g} instructions, "
                      f"{recipe['dependency_cycles']} dependent cycles, {recipe['dynamic_pj']:.4g} pJ above idle",
                      file=file)


def _format_speculative_summary(metrics, schedule):
    committed = _format_quantity(metrics["tokens_per_request"], 4)
    catchup = _format_quantity(100 * schedule["catchup_probability"], 4)
    return (f"  Expected committed output  {committed} tokens/round "
            f"across {schedule['sequences_per_round']} sequences | full-batch catch-up probability {catchup}%")


def _print_scenario_defaults(result, *, file=None):
    assumptions = result.get("default_assumptions")
    if not assumptions:
        return
    if any(record["conditional"] for record in assumptions.values()):
        print("  Conditional estimate based on uncharacterized design budgets.", file=file)

    def amount(value):
        return "/".join(amount(item) for item in value) if isinstance(value, (list, tuple)) else f"{value:g}"

    labels = {"tokens_per_s": "tokens/s", "tokens_per_j": "tokens/J", "ttft_s": "TTFT", "tpot_s": "TPOT",
              "slo_tokens_per_s": "SLO tokens/s", "installed_usd": "installed cost"}
    for field, assumption in assumptions.items():
        print(f"  Default assumption {field} = {amount(assumption['value'])} "
              f"{assumption['unit']}. {assumption['basis']}", file=file)
        if limitation := assumption.get("replay_limitation"):
            print(f"    Fixed-plan replay unavailable. {limitation}", file=file)
        if values := assumption.get("sensitivity_values"):
            lower, upper = map(amount, values)
            print(f"    Sensitivity inputs {lower} and {upper} {assumption['unit']} (--sensitivity to price them)", file=file)
        for trial in assumption["sensitivity"]:
            prefix = f"    Fixed-plan replay at {amount(trial['value'])} {assumption['unit']}"
            if trial["status"] == "unavailable":
                print(f"{prefix} unavailable ({trial['reason']})", file=file)
                continue
            changes = ", ".join(f"{change:+.3g}% {labels[key]}" for key, change in trial["change_percent"].items())
            status = changes or "no comparable nominal metric"
            if not trial["feasible"]:
                status += ", infeasible"
            print(f"{prefix} {status}", file=file)
            for tier, service in trial.get("dram_service", {}).items():
                print(f"      {tier} charged DRAM {service['charged_service_s'] * 1e6:.6g} µs | "
                      f"{service['binding']}", file=file)


def _print_range(result, *, file=None):
    from vlsr.fixed_operation_time import print_fixed_operation

    if estimate := result.get("estimate_range"):
        from vlsr.range_output import print_estimate_range

        print_estimate_range(estimate, file=file or sys.stdout)
    print_fixed_operation(result.get("fixed_operation_time"), file=file)
    if software := result.get("software_control"):
        print(f"  Software/control  {software['step_time_s'] * 1e3:.4g} ms | "
              f"host busy {software['host_busy_s'] * 1e6:.4g} µs | {software['launch_mode']}", file=file)

def _print_unchecked_constraints(result, prefix="  ", *, file=None):
    from vlsr.hardware_coverage import active_constraints, board_cap_basis_line

    decisions = active_constraints(result)
    for label, row in decisions.items():
        if label == "board_power_constraint":
            watts = row["limit_w_per_rank"]
            limit = f"{watts:g} W/chip" if watts is not None else "unavailable"
        elif label == "thermal_constraint":
            density = row.get("limit_w_per_mm2")
            limit = f"{density:g} W/mm²" if density is not None else row["model"]
        else:
            print(f"{prefix}{label}", file=file)
            _print_unchecked_constraints({"unchecked_constraints": row}, prefix + "  ", file=file)
            continue
        missing = ", ".join(row["missing"])
        reason = f"Missing: {missing}" if missing else row.get("reason", "")
        heading = "Clock limits" if label == "board_power_constraint" else "Thermal limit"
        print(f"{prefix}{heading}      {row['field']} ({limit}) unchecked. {reason}", file=file)
        if label == "board_power_constraint" and (basis := board_cap_basis_line(row)):
            print(f"{prefix}{basis}", file=file)
    return bool(decisions)


def _print_unbounded_thermal_scale(constraints, prefix="  ", *, file=None):
    reason = constraints.get("thermal", {}).get("allowed_power_scale_reason")
    if reason and "thermal_constraint" not in constraints:
        print(f"{prefix}Thermal power scale unbounded at nominal service: {reason}", file=file)


def _print_dynamic_energy(metrics, *, file=None):
    from vlsr.unpublished import energy_lines

    if scoped := metrics.get("dynamic_energy"):
        for line in energy_lines(scoped):
            print(f"  {line}", file=file)


def _print_power_coverage(constraints, prefix="  ", *, file=None):
    from vlsr.hardware_coverage import power_coverage_lines

    for line in power_coverage_lines(constraints.get("metric_coverage", {}), constraints.get("power_coverage")):
        print(f"{prefix}{line}", file=file)


def _print_design_limits(constraints, *, file=None):
    unchecked = _print_unchecked_constraints(constraints, file=file)
    _print_power_coverage(constraints, file=file)
    evaluated = constraints.get("evaluated_limits", {})
    if board := evaluated.get("package.power_limit_w"):
        print(f"  Board power limit package.power_limit_w ({board['limit_w_per_rank']:g} W/chip) evaluated", file=file)
    if thermal := evaluated.get("thermal.max_w_per_mm2"):
        print(f"  Thermal limit thermal.max_w_per_mm2 ({thermal['limit_w_per_mm2']:g} W/mm²) evaluated | "
              f"die power density {thermal['die_power_density_w_mm2']:.6g} W/mm²", file=file)
    if limits := constraints["clock_limited_by"]:
        print("  Clock limits      " + ", ".join(limits), file=file)
    elif not unchecked and not evaluated and file is None:
        print("  Clock limits      none in the evaluated model")


def _print_adapter_clock_model(adapter, label, *, visits=()):
    from vlsr.clock_domains import format_fifo_estimate

    priced = {tuple(visit["endpoints"]): visit for visit in visits}
    for handoff in adapter.get("handoffs", ()):
        port = " ↔ ".join(handoff["endpoints"])
        width = " · extrapolated width" if handoff["width_extrapolated"] else ""
        print(f"    {label} clock crossing {port} · {handoff['source_ghz']:g} ↔ "
              f"{handoff['destination_ghz']:g} GHz · {handoff['word_bytes']} B/word{width}")
        limit = handoff["cell_clock_limit_ghz"]
        print(f"      [default assumption] {handoff['scope']} {handoff['source']} "
              + (f"async FIFO {handoff['fifo_depth']} deep, {handoff['synchronizer_stages']} synchronizer flops, "
                 f"{handoff['fill_latency_s'] * 1e9:g} ns fill." if "fifo_depth" in handoff else
                 f"{handoff['service_cycles_each_side']} cycles per side.")
              + (f" Mapped cell-clock limit {limit:g} GHz." if limit is not None else ""))
        if basis := handoff.get("enabled_power_basis"):
            print(f"      {handoff['enabled_dynamic_w']:g} W estimated enabled dynamic · "
                  f"{handoff['leakage_w']:g} W estimated leakage. {basis}")
            for line in format_fifo_estimate(handoff):
                print(f"      {line}")
        for endpoint, clock in handoff["unqualified_endpoint_clocks"].items():
            print(f"      {endpoint} at {clock:g} GHz is an unqualified protocol cadence.")
        if visit := priced.get(tuple(handoff["endpoints"])):
            print(f"      {visit['words']} words/call · {visit['seconds_per_call'] * 1e6:g} µs/call · "
                  f"{visit['dynamic_j_per_call'] * 1e9:g} nJ/call")


def _print_adapter_clock_sensitivity(model):
    print(f"    Adapter clock sensitivity. {model['scope']}")
    for row in model["default_assumptions"]:
        print(f"      {row['path']} [default assumption] {row['basis']}")
        for arm in row["sensitivity"].values():
            energy = arm["energy_j_per_call_change_fraction"]
            energy_text = f", energy {energy:+.2%}" if energy is not None else ""
            print(f"        {arm['input_change_fraction']:+.0%} · transfer time "
                  f"{arm['seconds_per_call_change_fraction']:+.2%}{energy_text} · "
                  f"installed standby {arm['installed_standby_w_change']:+g} W")


def _print_cycle_energy(thermal, *, file=None):
    if cycle := thermal.get("request_energy"):
        print(f"    Request energy [{cycle['classification']}] {cycle['energy_j_per_request']:.6g} J/request",
              file=file)
        print(f"      {cycle['basis']}", file=file)
        if (upper := cycle.get("upper_bound_j")) is not None:
            print(f"      Scheduled heat upper bound {upper:.6g} J/request", file=file)


def _print_serving_result(result, *, detail=False):
    metrics = result["results"]
    _print_sram_temperature_status(metrics)
    _print_crossing_sizing_status(metrics, file=sys.stderr if metrics["feasible"] is False else None)
    if missing := metrics.get("metric_coverage", {}).get("request_energy"):
        print("  Missing request energy inputs: " + ", ".join(missing),
              file=sys.stderr if metrics["feasible"] is False else None)
    transport_circuits = {row["link"]: row["link_circuits"] for row in result["transfers"] if "link_circuits" in row}
    for name, cost in result.get("range_port_costs", {}).items():
        print(f"  Installed serving port {name} | {cost['installed_w']:.6g} W standby | "
              f"{cost['local_added_j']:.6g} J/request over the throughput interval",
              file=sys.stderr if metrics["feasible"] is False else None)
    if thermal := result.get("thermal"):
        stream = sys.stderr if metrics["feasible"] is False else None
        print(f"  HotSpot thermal   {thermal['scope']}", file=stream)
        if thermal.get("sram_temperature_failures") and (margin := thermal.get("min_stage_margin_c")) is not None:
            print(f"    Smallest stage junction margin {margin:.4g} C", file=stream)
        _print_assumed_boundary(thermal, file=stream)
        if envelope := thermal.get("envelope"):
            if "active_package_ranks" in envelope:
                print(f"    Governing package occupancy: {envelope['active_package_ranks']} active chips.", file=stream)
            for note in envelope.get("coverage", ()):
                print(f"    {note}", file=stream)
        for tier, row in thermal.get("dram_temperature", {}).items():
            print(f"    {tier}: {row['status']}. {row['reason']}", file=stream)
        _print_cycle_energy(thermal, file=stream)
        if reason := thermal.get("request_energy_unavailable_reason"):
            print(f"    {reason}", file=stream)
    if metrics["feasible"] is False:
        _print_infeasibility(metrics["infeasibility_reasons"])
        for pool in result.get("hardware", {}).get("pools", {}).values():
            _print_characterized_compute(pool["fabric"], file=sys.stderr)
        _print_range(result, file=sys.stderr)
        _print_scenario_defaults(result, file=sys.stderr)
        for stage in result["stages"]:
            _print_kv_pages(stage["constraints"], file=sys.stderr)
            if "layer_pipeline" in stage:
                pipeline = stage["layer_pipeline"]
                _print_layer_pipeline(pipeline, stage["constraints"], pipeline["tokens_per_step_system"],
                                      file=sys.stderr)
            if stage["calls_per_request"]:
                _print_unchecked_constraints(stage["constraints"], file=sys.stderr)
                _print_unbounded_thermal_scale(stage["constraints"], file=sys.stderr)
                _print_thermal_constraints(stage["constraints"], file=sys.stderr)
            _print_mapper_constraints(stage["constraints"], show_search="detail" in result, file=sys.stderr)
            _print_floor_constraints(stage["constraints"], file=sys.stderr)
            _print_cache_constraints(stage["constraints"], file=sys.stderr)
            _print_memory_completion(stage["constraints"], file=sys.stderr)
            _print_collective_schedules(stage["constraints"], file=sys.stderr)
        for pool in result.get("hardware", {}).get("pools", {}).values():
            _print_memory_controllers(pool["fabric"], file=sys.stderr)
            _print_floorplan(pool["fabric"], file=sys.stderr)
            _print_link_circuits(pool["fabric"].get("link_circuits", {}), file=sys.stderr)
        _print_link_circuits(transport_circuits, file=sys.stderr)
        return
    _print_scenario_defaults(result)
    schedule = result["schedule"]
    print(f"Serving graph | {_friendly_name(schedule['policy'])}")
    _print_asserted(metrics.get("asserted", {}))
    token_kind = f"{metrics['token_kind']} tokens"
    rate = metrics["tokens_per_s"]
    efficiency = metrics["tokens_per_j"]
    unverified = metrics["feasible"] is None or metrics.get("precision_status") == "unverified"
    if unverified:
        throughput, energy = "Throughput unverified", "energy efficiency unverified"
    else:
        throughput = f"{_format_quantity(rate)} tokens/s ({token_kind})" if rate is not None else "throughput unavailable"
        energy = f"{_format_quantity(efficiency)} tokens/J" if efficiency is not None else "energy unavailable"
    print(f"  {throughput} | {energy}")
    if (nominal_rate := metrics.get("nominal_tokens_per_s")) is not None:
        print(f"  Nominal throughput {_format_quantity(nominal_rate)} tokens/s ({token_kind})")
    if (nominal_efficiency := metrics.get("nominal_tokens_per_j")) is not None:
        print(f"  Nominal energy {1 / nominal_efficiency:.6g} J/token")
    for reason in dict.fromkeys(reason for transfer in result["transfers"]
                                for reason in transfer.get("power_unverified_reasons", ())):
        print(f"  {reason}")
    if metrics.get("metrics_scope") == "conditional package-network estimate":
        print("  Conditional package-network estimate. Scheduled stage energy includes installed network standby.")
    for name, pool in result.get("hardware", {}).get("pools", {}).items():
        print(f"  Pool {name} (replicas: {pool['replicas']})")
        fabric = pool["fabric"]
        _print_rate_limits(fabric)
        _print_input_evidence(fabric)
        _print_carrier_interface(fabric.get("carrier_link"))
        _print_weight_delivery(fabric["memory"])
        _print_memory_controllers(fabric)
        _print_characterized_compute(fabric, detail=detail)
        _print_proxy_inputs(fabric)
        _print_link_circuits(fabric.get("link_circuits", {}))
        _print_floorplan(fabric)
    _print_link_circuits(transport_circuits)
    if metrics.get("sram_temperature_failures"):
        print("  Schedule timing describes the attempted operating point.")
    elif schedule["policy"] == "speculative":
        print(_format_speculative_summary(metrics, schedule))
        print(f"  Round latency estimate  {schedule['expected_request_latency_s'] * 1e3:.3f} ms")
    elif metrics["token_kind"] != "query":
        label = ("Request latency" if "request_distribution" not in schedule
                 and schedule["mean_requests_per_batch"] == 1 else "Arrival response")
        if unverified and "precision_status" in metrics:
            label = f"Conditional {label.lower()}"
        print(f"  {label} estimate  {schedule['expected_response_latency_s_per_arrival'] * 1e3:.3f} ms")
    print(f"  Binding resource          {result['binding']}")
    for pool, idle in result.get("placed_adapter_idle", {}).items():
        print(f"  Pool {pool} placed adapter idle  {idle['watts_per_rank']:.6g} W/chip | "
              f"{idle['energy_j_per_request'] * 1e6:.6g} µJ/request")
    _print_service_latency(result)
    _print_range(result)

    def context_lines(trajectory):
        profile_kind = "estimator" if trajectory["method"] == "piecewise linear estimate" else "exact"
        print(f"  Growing decode  {trajectory['method']} | {trajectory['decode_calls']} calls, "
              f"{trajectory['profile_count']} {profile_kind} contexts, "
              f"{trajectory['evaluated_contexts']} total evaluated contexts")
        if trajectory.get("exact_reason"):
            print(f"    {trajectory['exact_reason']}")
        if trajectory.get("feasibility_status"):
            print(f"    Feasibility {trajectory['feasibility_status']}")
        if trajectory.get("estimator_transition_coverage"):
            print("    Estimator transition coverage is partial.")
        if trajectory.get("energy_basis"):
            print(f"    Profile energy basis: {trajectory['energy_basis']}")
        for check in trajectory.get("validation", ()):
            energy = check.get("signed_energy_error_j")
            energy_text = f", {energy * 1e3:+.4g} mJ" if energy is not None else ""
            print(f"    {check['scope'].capitalize()} [{check['step_start']}, {check['step_stop']}) | "
                  f"sum error {check['signed_seconds_error'] * 1e3:+.4g} ms{energy_text}")
        if verification := trajectory.get("exact_sum_validation"):
            basis = "cohort" if "cohort" in verification else "request"
            full_sum = verification[basis]
            label = f"cohort sum (width {full_sum['width']})" if basis == "cohort" else "request sum"
            unit = "J/cohort" if basis == "cohort" else "J"
            joules = full_sum["exact_energy_j"]
            energy_text = (f" | {joules:.6g} {unit} exact, {full_sum['signed_energy_error_j']:+.4g} {unit} error"
                           if joules is not None else "")
            print(f"    Full {label} across {verification['profile_count']} decode calls | "
                  f"{full_sum['exact_seconds'] * 1e3:.6g} ms exact, "
                  f"{full_sum['signed_seconds_error'] * 1e3:+.4g} ms error{energy_text}")
            for segment in verification["segments"]:
                energy = segment["exact_energy_j"]
                energy_text = (f" | {energy:.6g} J exact, {segment['signed_energy_error_j']:+.4g} J error"
                               if energy is not None else "")
                print(f"      Decode steps [{segment['step_start']}, {segment['step_stop']}) | "
                      f"{segment['exact_seconds'] * 1e3:.6g} ms exact, "
                      f"{segment['signed_seconds_error'] * 1e3:+.4g} ms error{energy_text}")
    if trajectory := schedule.get("decode_trajectory"):
        context_lines(trajectory)
    distribution = schedule.get("request_distribution")
    if distribution:
        print(f"  Analytical batches  {distribution['cohort_source']}, {distribution['pricing']}")
        print(f"    {distribution['mean_requests_per_batch']:.4g} requests/batch | "
              f"{distribution['mean_output_tokens_per_arrival']:.4g} output tokens/request")
        if metrics["energy_j_per_arrival"] is not None:
            print(f"    {metrics['energy_j_per_batch'] * 1e3:.3f} mJ/batch | "
                  f"{metrics['energy_j_per_arrival'] * 1e3:.3f} mJ/arrival")
        for batch in distribution["cohorts"]:
            counts = ", ".join(f"{count} × {name}" for name, count in batch["counts"].items())
            print(f"    {batch['weight_per_batch']:.2%} of batches | width {batch['width']} | "
                  f"{counts} | {batch['output_tokens']} output tokens")
            if trajectory := batch.get("decode_trajectory"):
                context_lines(trajectory)
        for resource, classes in distribution["busy_fraction_by_class"].items():
            shares = [f"{name} {share:.1%}" for name, share in classes.items()]
            if padding := distribution["padding_busy_fraction"].get(resource):
                shares.append(f"inactive padding {padding:.1%}")
            shares = ", ".join(shares)
            print(f"    {resource} busy-time shares  {shares}")
        _print_cost(result.get("isolated_slo_cost_proxy"), title="Installed cost at isolated SLO goodput")
    tokenizer = schedule.get("tokenizer", {})
    if tokenizer.get("status") == "asserted":
        print("  Conditional estimate: tokenizer compatibility was asserted and could not be verified.")
    if cost := result.get("cost_proxy"):
        _print_cost(cost)
    if unverified:
        print("  Throughput per USD unverified")
    _print_cost_missing(result)
    simulation = result.get("simulation")
    if simulation and "admission" in simulation:
        candidates = simulation["candidates"] or simulation.get("nominal_candidates", ())
        print(f"  Simulated SLO search  {len(candidates)} offered loads")
        print(f"    {simulation['call_execution']}, {simulation['priority']} priority | "
              f"first output at {simulation['first_output_milestone']}")
        print(f"    {simulation['analytical_comparison']}")
        if cache := simulation.get("pipeline_program_cache"):
            print(f"    Layer visit programs  {cache['hits']} cache hits | {cache['misses']} misses | "
                  f"{cache['resident']}/{cache['limit']} retained")
        slots = simulation["admission"]["slots_per_replica"]
        print("    KV slots per replica  " + ", ".join(f"{name} {count}" for name, count in slots.items()))
        if joint := simulation.get("joint_thermal"):
            print(f"    Joint serving heat  {joint['status']}")
            _print_cycle_energy(joint)
            if reason := joint.get("request_energy_unavailable_reason"):
                print(f"      {reason}")
        for pool, tiers in simulation.get("pipeline_pool_peak_capacity", {}).items():
            for tier, capacity in tiers.items():
                print(f"    {pool} {tier} bytes/chip  {capacity['persistent_bytes']:g} persistent + "
                      f"{capacity['workspace_bytes']:g} workspace / {capacity['capacity_bytes']:g} installed")
        for pool, chips in simulation.get("endpoint_thermal", {}).items():
            for chip, row in chips.items():
                if row.get("margin_c") is not None:
                    print(f"    {pool} chip {chip} combined endpoint and call junction margin  {row['margin_c']:.3f} °C")
                elif "w_per_mm2" in row:
                    print(f"    {pool} chip {chip} combined endpoint and call density  "
                          f"{row['w_per_mm2']:.4g} / {row['max_w_per_mm2']:.4g} W/mm²")
        if handoff := simulation["admission"].get("handoff"):
            endpoints = ", ".join(handoff["wire_holds"]) or "channel only"
            print(f"    {handoff['source']} → {handoff['destination']} over {handoff['link']} | wire holds {endpoints}")
            print(f"      Reserve destination at {handoff['destination_reserved_at']} | "
                  f"release source when {handoff['source_released_at_completion_of']} completes")

        def quantity(value, unit):
            return f"{_format_quantity(value)} {unit}" if value is not None else "unavailable"

        print(f"    {simulation['cohort_source']} | width counts use call starts in the measurement window")
        for candidate in candidates:
            print(f"    {candidate['arrival_rate_rps']:g} requests/s | {candidate['arrivals']} arrivals | "
                  f"{candidate['censored_requests']} censored | {candidate['emitted_output_tokens']} emissions "
                  f"in {candidate['measurement_s']:g} s")
            if "nominal_energy_j" in candidate:
                energy = quantity(candidate["nominal_energy_j"], "J")
                efficiency = quantity(candidate["nominal_output_tokens_per_j"], "tokens/J")
                rate = quantity(candidate.get("output_tokens_per_s"), "tokens/s")
                print(f"      Nominal scheduler throughput {rate} | energy {energy} | output efficiency {efficiency}")
            nominal = "nominal_slo_output_tokens_per_s" in candidate
            prefix = "nominal_" if nominal else ""
            ttft = quantity(candidate["ttft"]["mean_s"], "s")
            tpot = quantity(candidate["tpot"]["mean_s"], "s")
            goodput = quantity(candidate[prefix + "slo_output_tokens_per_s"], "tokens/s")
            attainment = candidate[prefix + "slo_attainment"]
            coverage = f" | SLO attainment {attainment:.1%}" if attainment is not None else ""
            label = "Nominal" if nominal else "Simulated"
            print(f"      {label} mean TTFT {ttft} | mean TPOT {tpot} | SLO goodput {goodput}{coverage}")
            for name, seconds in candidate["resource_busy_seconds"].items():
                availability = candidate.get("pipeline_replica_availability", {}).get(name)
                if availability is None:
                    print(f"      {name}  {seconds:.6g} occupied replica-seconds | "
                          f"{candidate['resource_utilization'][name]:.2%} utilization")
                else:
                    print(f"      {name} (admission)  {availability['pipeline_call_replica_seconds']:.6g} pipeline "
                          f"replica-seconds including {availability['cooldown_replica_seconds']:.6g} cooldown | "
                          f"{seconds:.6g} endpoint replica-seconds | "
                          f"{availability['no_call_or_endpoint_fraction']:.2%} time with no call or endpoint visit")
            for name, leg in candidate.get("transfer_service_by_stage", {}).items():
                energy = leg["service_energy_j"]
                service = f"{_format_quantity(energy)} J service" if energy is not None else "service energy unavailable"
                print(f"      {name}  {leg['started_payload_bytes']:g} B started | "
                      f"{leg['occupied_seconds']:.6g} s occupied | {service}")
            for name, counts in candidate["batch_width_counts_by_stage"].items():
                widths = ", ".join(f"{width} → {count}" for width, count in counts.items())
                print(f"      {name} ({candidate['batch_calls_by_stage'][name]} calls)  {widths}")
                padding = candidate["inactive_positions_by_stage"][name]
                if padding:
                    print(f"        {padding} inactive positions")
    if simulation:
        best = simulation["best"]
        if "unverified" in (simulation.get("feasibility_status"), simulation.get("precision_status")):
            print("  Simulated SLO goodput unverified")
            # Incomplete timing alone leaves precision unverified without a feasibility verdict.
            _print_sram_temperature_status({**simulation,
                                            "feasible": simulation.get("feasibility_status") != "infeasible"})
            for reason in (*simulation.get("infeasibility_reasons", ()), *simulation.get("unverified_reasons", ()),
                           *simulation.get("precision_reasons", ())):
                print(f"    {reason}")
            if simulation.get("objective_unavailable_reason"):
                print("  Simulated SLO selection by tokens/J is unavailable.")
            if scope := simulation.get("energy_scope"):
                print(f"    {scope}")
            print("  Installed cost and SLO throughput per USD unverified")
        elif best:
            print(f"  Best SLO goodput  {_format_quantity(best['slo_output_tokens_per_s'])} tokens/s | "
                  f"{best['slo_attainment']:.1%} of arrivals meet latency targets")
            _print_cost(result.get("slo_cost_proxy"), title="Installed cost at selected SLO load")
        else:
            print("  No offered load met the requested SLO attainment.")
        if simulation.get("routing_service_scope"):
            print(f"  Simulated routing service  {simulation['routing_service_scope']}")
        for pool, tiers in simulation.get("expert_pool_peak_bytes_per_rank", {}).items():
            usage = ", ".join(f"{tier} {value / 2**20:.3f}" for tier, value in tiers.items())
            print(f"  Simulated peak in {pool} (MiB/rank)  {usage}")
    unit, basis = "batch", "batch"
    if schedule["policy"] == "speculative":
        unit, basis = "round", "request"
    elif metrics["token_kind"] == "query":
        unit = "call"
    elif distribution is None and schedule["mean_requests_per_batch"] == 1:
        unit = "request"
    for stage in result["stages"]:
        energy = stage[f"energy_j_per_{basis}"]
        energy_text = f", {energy * 1e3:.3f} mJ/{unit}" if energy is not None else ""
        conditional = (" (conditional estimate)" if stage.get("precision_status") == "unverified"
                       or stage["feasible"] is None else "")
        print(f"  {stage['name']} on {stage['pool']} ({stage['active_ranks']}/"
              f"{stage['installed_ranks_per_replica']} ranks per replica, {stage['replicas']} replicas)  "
              f"{stage[f'service_seconds_per_{basis}'] * 1e3:.3f} ms/{unit}{energy_text}{conditional}")
        _print_representative_cohort(stage)
        _print_stage_clock_limits(stage)
        if storage := stage.get("vector_parameter_storage"):
            print(f"    Vector parameter storage  {storage['value']}")
        missing = stage["constraints"].get("metric_coverage", {}).get("step_energy")
        if missing:
            print("    Missing energy inputs: " + ", ".join(missing))
        _print_power_coverage(stage["constraints"], "    ")
        if stage["calls_per_request"]:
            _print_unchecked_constraints(stage["constraints"], "    ")
            _print_unbounded_thermal_scale(stage["constraints"], "    ")
        _print_default_assumptions(stage["constraints"].get("default_assumptions", ()))
        _print_asserted(stage["constraints"].get("asserted", {}))
        _print_sampling(stage)
        if "layer_pipeline" in stage:
            pipeline = stage["layer_pipeline"]
            _print_layer_pipeline(pipeline, stage["constraints"],
                                  pipeline["tokens_per_step_system"])
        _print_expert_routing(stage["constraints"].get("expert_routing"),
                              stage["constraints"].get("expert_routing_layers"))
        times = stage["constraints"]["critical_path_seconds"]
        if times:
            limit, seconds = next(iter(times.items()))
            if limit.startswith("compute:") and limit.endswith(":exp"):
                print(f"    Largest schedule component  {_public_label(limit, {})} "
                      f"({seconds * 1e3:.3f} ms attributed kernel time)")
        _print_thermal_constraints(stage["constraints"])
        _print_mapper_constraints(stage["constraints"], show_search="detail" in result)
        _print_kv_pages(stage["constraints"])
        roles = result["hardware"]["pools"][stage["pool"]]["fabric"].get("compute_labels")
        _print_floor_constraints(stage["constraints"], mapped_seconds=stage.get("seconds_per_call"), roles=roles)
        _print_dram_constraints(stage["constraints"])
        if stage["constraints"].get("hardware_cache"):
            from vlsr.cache_traffic import cache_lines

            state = stage.get("cache_call_state")
            if state:
                first = state["first_call"]
                print(f"    Cache call state: first call {first['seconds']:g} s, then {state['repeated_calls']} "
                      f"repeated calls at {stage['seconds_per_call']:g} s each. {state['basis']}")
                print("    First call cache counts per rank")
                for line in cache_lines(first["hardware_cache"]):
                    print("  " + line)
                print("    Repeated call cache counts per rank, per call")
            else:
                print("    Stage cache counts per rank, per call")
            _print_cache_constraints(stage["constraints"])
        _print_memory_completion(stage["constraints"])
        _print_detailed_memory(result.get("detail", {}).get(stage["name"], {}).get("ops", ()))
        _print_collective_schedules(stage["constraints"])
    if result.get("hardware_cache"):
        print(f"  Pool cache totals. {result['hardware_cache_scope']}")
        for pool, tiers in result["hardware_cache"].items():
            for tier, classes in tiers.items():
                for name, row in classes.items():
                    print(f"    {pool}/{tier} {name}   read hits {row['read_hits']:g}/{row['read_requests']:g}, "
                          f"write hits {row['write_hits']:g}/{row['write_requests']:g}")
    for transfer in result["transfers"]:
        energy = transfer[f"energy_j_per_{basis}"]
        energy_text = f"{energy * 1e3:.3f} mJ/{unit}" if energy is not None else "energy unavailable"
        print(f"  {transfer['from']} → {transfer['to']} over {transfer['link']} "
              f"({_friendly_name(transfer['tensor'])}, {transfer['bytes_per_call'] / 2**20:.3f} MiB/call)  "
              f"{transfer[f'seconds_per_{basis}'] * 1e3:.3f} ms/{unit}, "
              f"{energy_text}")
        _print_representative_cohort(transfer)
        if "stream_bandwidth_bytes_per_s" in transfer:
            print(f"    Charged stream {transfer['stream_bandwidth_bytes_per_s']:g} B/s · installed bottleneck "
                  f"{transfer['effective_bandwidth_bytes_per_s']:g} B/s")
        for side, paths in transfer.get("missing_energy", {}).items():
            print(f"    Missing {side} energy inputs: " + ", ".join(paths))
        if shards := transfer.get("placed_shards"):
            print(f"    {_bandwidth(transfer['bandwidth_bytes_per_s'])} GB/s installed, "
                  f"{_bandwidth(transfer['aggregate_capacity_bytes_per_s'])} GB/s aggregate path capacity, "
                  f"{_bandwidth(transfer['effective_bandwidth_bytes_per_s'])} GB/s over the complete call")
            for shard in shards:
                joules = shard["wire_j_per_call"]
                energy = f"{joules * 1e9:g} nJ on wire" if joules is not None else "wire energy unavailable"
                print(f"    Chip {shard['chip']}  {shard['bytes_per_call']:g} B, {shard['length_mm']:g} mm, "
                      f"{shard['installed_bytes_per_s']:g} B/s installed, "
                      f"{shard['effective_bytes_per_s']:g} B/s path ceiling, {energy}")
                print(f"      Wire hold {shard['wire_hold_s_per_call'] * 1e9:g} ns, "
                      f"completion {shard['wire_completion_s_per_call'] * 1e9:g} ns")
                clock = shard.get("adapter_clock_handoff", {})
                for side, template in transfer["adapter_templates"].items():
                    visit = shard[f"{side}_adapter"]
                    print(f"      {side.title()} adapter {visit['seconds'] * 1e9:g} ns, {visit['energy_j'] * 1e9:g} nJ")
                    _print_adapter_clock_model(template, side.title(), visits=clock.get("visits", {}).get(side, ()))
                if clock:
                    _print_adapter_clock_sensitivity(clock)
        elif transfer.get("length_source"):
            print(f"    External path  {transfer['length_mm']:.1f} mm ({transfer['length_source']})")
        if transfer.get("hardware_cache_boundary"):
            print(f"    {transfer['hardware_cache_boundary']}")
        model = transfer.get("adapter_clock_handoff", {})
        for side in ("source", "target"):
            adapter = transfer.get(f"{side}_adapter", {})
            _print_adapter_clock_model(adapter, side.title(), visits=model.get("visits", {}).get(side, ()))
            if adapter.get("handoffs"):
                print(f"    {side.title()} adapter clock and wire limit "
                      f"{adapter['effective_bandwidth_bytes_per_s']:g} B/s")
        if model:
            _print_adapter_clock_sensitivity(model)
        for phase in transfer.get("power_pacing", ()):
            print(f"    {phase['phase']} adds {phase['added_s_per_call'] * 1e6:.3f} µs/call "
                  f"under the {phase['cap_w_per_rank']:g} W/chip limit")
        _print_floor_constraints(transfer)
        _print_memory_completion(transfer)
    for name, memory in schedule.get("shared_pool_capacity", {}).items():
        print(f"  Shared capacity in {name} (MiB/rank)")
        for tier, sizes in memory.items():
            reticle = (f" | busiest reticle {sizes['busiest_reticle_bytes'] / 2**20:.2f} / "
                       f"{sizes['reticle_capacity_bytes'] / 2**20:.2f}" if "busiest_reticle_bytes" in sizes else "")
            label = f"{tier} (rank {sizes['rank']})" if "rank" in sizes else tier
            print(f"    {label}  {sizes['persistent_bytes'] / 2**20:.2f} resident + "
                  f"{sizes['workspace_bytes'] / 2**20:.2f} workspace / {sizes['capacity_bytes'] / 2**20:.2f}{reticle}")


def _print_representative_cohort(row):
    if counts := row.get("representative_cohort"):
        print("    Call profile for " + ", ".join(f"{count} × {name}" for name, count in counts.items()))


def _print_stage_clock_limits(stage):
    profiles = stage.get("clock_profiles_by_cohort", stage.get("clock_profiles", ()))
    for profile in profiles:
        cohort = ", ".join(f"{count} × {name}" for name, count in profile.get("counts", {}).items())
        scope = f" [{cohort}]" if cohort else ""
        if "pipeline_stage" in profile:
            scope += f" [pipeline stage {profile['pipeline_stage']}]"
        limits = ", ".join(profile["limited_by"])
        clocks = ", ".join(f"{name} {ghz:.4g} GHz" for name, ghz in profile["effective_clock_ghz"].items())
        print(f"    Clock limits at context {profile['context']}{scope}  {limits} | {clocks} "
              f"(thermal policy {profile['thermal_policy']})")


def _print_model_source(workload):
    source = workload.get("model_source")
    if not source:
        return
    repo = source.get("repo_id")
    where = repo or "local configuration"
    if revision := source.get("revision"):
        where += f" @ {revision}" if repo else f", revision {revision}"
    config_label = "config.json" if repo else "config"
    digest = f", {config_label} sha256 {source['config_file_sha256']}" if source.get("config_file_sha256") else ""
    print(f"  Model source      {where}{digest} ({source['copy']})")


def _print_loop(workload):
    loop = workload.get("loop")
    if not loop:
        return
    parts = []
    for kind in ("dense", "experts"):
        if kind in loop:
            part = loop[kind]
            reads = ", ".join(f"{level} {value / 1e6}" for level, value in part["read_bytes_by_level"].items())
            traffic = ", ".join(f"{level} {value / 1e6}" for level, value in part.get("traffic_bytes_by_level", {}).items())
            text = (f"{kind} {part['bytes_per_rank'] / 1e6} MB/rank stored once, "
                    f"{part['read_bytes_per_step'] / 1e6} MB read per step ({reads})")
            if "traffic_bytes_per_step" in part:
                text += f", {part['traffic_bytes_per_step'] / 1e6} MB read + write per step ({traffic})"
            parts.append(text)
    print(f"  Loop              layers {loop['layers'][0]}-{loop['layers'][1] - 1} x {loop['passes']} passes, shared "
          f"weights: " + "; ".join(parts))


def _print_sampling(workload):
    sampler = workload.get("sampling")
    if not sampler:
        return
    detail = f"{sampler['implementation']} {sampler['policy']}, {sampler['rows_per_rank']} rows/rank"
    if sampler["implementation"] == "streaming":
        detail += (f", {sampler['passes']} score passes, {sampler['tiles_per_pass']} tiles/pass, "
                   f"{sampler['tile_bytes_per_rank']} B/tile per rank")
    print(f"    Token selection  {detail}")


def _print_package_network(fabric, *, file=None):
    levels = fabric.get("network_levels", {})
    if not levels:
        return
    from silicon.esd import protection_label

    statuses = sorted({row.get("channel_status", "conditional envelope") for row in levels.values()})
    endpoint = fabric.get("network_endpoint") or {}
    derived = endpoint.get("derived") or ()
    endpoint_text = (f"endpoint derived ({', '.join(derived)})" if derived else "declared endpoint budgets")
    if statuses == ["conditional envelope"] and not derived:
        print("  Package network | conditional channel and endpoint budgets", file=file)
    else:
        print(f"  Package network | {', '.join(statuses)} | {endpoint_text}", file=file)
    for name, row in levels.items():
        print(f"    {name} {row['topology']}, {row['children']} child groups, {row['stripes']} chip positions/child, "
              f"{row['ports']} ports/chip, {row['length_mm']:g}/{row['max_reach_mm']:g} mm route/reach | "
              f"{_bandwidth(row['link_payload_bytes_per_s'])} GB/s payload per direction/port", file=file)
        if row.get("operating_mode"):
            print(f"      Channel mode {row['operating_mode']}", file=file)
        if channel := row.get("derived_channel"):
            esd = channel.get("esd")
            escape = row.get("edge_escape")
            print(f"      Derived {channel['kind']} channel, ESD {protection_label(esd)}"
                  f" | {row['line_gbps_per_mm']:,.1f} Gb/s per mm of edge"
                  f"{' (' + escape['binding'] + ' binds)' if escape else ''}"
                  f" | {row['coupling_scope']} coupling, PHY clock handoff "
                  f"{'unpriced' if 'phy_clock_handoff' in row.get('timing_unknown', ()) else 'at a labeled estimate'}",
                  file=file)
        _print_channel_timing(row, file=file)
        if row.get("switch"):
            switch = row["switch"]
            print(f"      {row['switches_per_group']} switches/group, radix {switch['radix']}, "
                  f"{switch['forwarding_gbps']:g} Gb/s aggregate forwarding per switch", file=file)
        if row.get("uplink"):
            up = row["uplink_channel"]
            print(f"      {row['uplinks']} uplinks/leaf, {up['attachment']} {up['length_mm']:g}/{up['max_reach_mm']:g} mm | "
                  f"{_bandwidth(row['uplink_payload_bytes_per_s'])} GB/s payload per direction/uplink", file=file)
            print(f"      Spine radix {row['spine']['radix']}, "
                  f"{row['spine']['forwarding_gbps']:g} Gb/s aggregate forwarding per spine", file=file)
            _print_channel_timing(up, file=file, label="Uplink channel")


def _print_channel_timing(channel, *, file=None, label="Channel"):
    """State the basis of a declared channel's charged endpoint and flight timing."""
    basis = channel.get("timing_basis")
    if basis is None:
        if "physical_channel_closure" in channel.get("timing_unknown", ()):
            print(f"      {label} timing unresolved: no timing_evidence for {channel['attachment']}", file=file)
        return
    stated = basis.get("basis") or basis["source"]
    terms = basis["charged_terms"]
    print(f"      {label} timing {basis['kind'].replace('_', ' ')}"
          f"{' (' + basis['source_class'].replace('_', ' ') + ')' if 'source_class' in basis else ''}"
          f" covers {', '.join(basis['covers'])} | endpoint {terms['endpoint_latency_ns']:g} ns + flight "
          f"{terms['flight_ns']:g} ns | scope {basis['max_line_gbps_per_lane']:g} Gb/s, {basis['max_reach_mm']:g} mm",
          file=file)
    print(f"        Basis: {stated}", file=file)
    print(f"        Scope: {basis['scope']}", file=file)
    if basis["unresolved"]:
        print(f"        Still open: {', '.join(basis['unresolved'])}", file=file)
    print(f"        Physical channel qualification {basis['physical_qualification']}", file=file)


def _print_collective_schedules(constraints, *, file=None):
    schedules = constraints.get("collective_schedules", {})
    if not schedules:
        return
    counts = {}
    for row in schedules.values():
        key = row["kind"], row["selected_policy"]
        counts[key] = counts.get(key, 0) + 1
    scope = constraints.get("accounting_scope", {})
    branches = constraints.get("branches", {})
    branch = (" (catch-up branch when executed)" if "with_catchup" in branches else
              " (branch without catch-up)" if branches else "")
    print(f"  Collective schedules{branch}  " + ", ".join(f"{kind} {policy} ×{count}"
                                                 for (kind, policy), count in counts.items()), file=file)
    if branch:
        print(f"    {scope['costs']}", file=file)
    for name, path in constraints["collective_path_per_rank"].items():
        print(f"    {name} per active rank  {path['wire_bytes']:g} hop B, "
              f"{path['seconds'] * 1e6:.3f} µs, {path['energy_j'] * 1e9:.3f} nJ", file=file)
    for operation, row in schedules.items():
        if "trace" not in row:
            continue
        alternatives = ", ".join(f"{name} {seconds * 1e6:.6g} µs"
                                 for name, seconds in row["nominal_candidate_seconds"].items())
        print(f"    {operation} nominal alternatives {alternatives}", file=file)
        for link, demand in row["links"].items():
            binding = demand["binding_resource"]
            print(f"      {link} {demand['encoded_line_bits']:g} system line bits | binding "
                  f"{binding['role']} {binding['physical_resource']} at "
                  f"{_bandwidth(binding['payload_ceiling_bytes_per_s'])} GB/s payload", file=file)

def _print_layer_pipeline(pipeline, constraints, tokens, *, file=None):
    if not pipeline or "schedule" not in pipeline:
        return
    print(f"  Pipeline {pipeline['schedule']} | {pipeline['pp']} stages | {pipeline['microbatches']} microbatches | "
          f"{pipeline['batch_per_microbatch']} sequences per system microbatch | {tokens:g} tokens per step", file=file)
    step_label = ("Diagnostic step" if constraints.get("sram_temperature_failures") else
                  "Nominal counterfactual step" if constraints["feasible"] is False else "Step")
    print(f"    {step_label} {pipeline['step_time_s'] * 1e3:.6g} ms | bubble factor {pipeline['bubble_factor']:.6g} | "
          f"stage idle {pipeline['stage_idle_fraction']:.2%} | fabric busy {pipeline['fabric_busy_s'] * 1e3:.6g} ms",
          file=file)
    if "first_microbatch_s" in pipeline:
        print(f"    First microbatch completes at {pipeline['first_microbatch_s'] * 1e3:.6g} ms", file=file)
    if pipeline.get("cooldown_s"):
        print(f"    Power and thermal cooldown {pipeline['cooldown_s'] * 1e3:.6g} ms per step", file=file)
    paced = pipeline.get("transport_power_pacing", ())
    if paced:
        print(f"    Board power paces {len(paced)} mapped transport operations", file=file)
    show_ranks = any(path.get("kind") == "rank_move" for path in constraints["path_costs"].values())
    for stage in constraints["stage_constraints"]:
        caps = stage["constraints"]["capacity_bytes"]
        memory = ", ".join(f"{tier} {cap['required']:g}/{cap['total']:g} B" for tier, cap in caps.items())
        rank_names = f" ({', '.join(stage['ranks'])})" if show_ranks else ""
        print(f"    {stage['name']} | {stage['layers']} layer applications | {len(stage['ranks'])} ranks{rank_names} | "
              f"{memory} per rank | {stage['saved_microbatches']} saved microbatches", file=file)
    for transfer in pipeline["transfers"]:
        print(f"    {transfer['kind']} {transfer['source']} to {transfer['destination']} | "
              f"{transfer['bytes_per_rank_per_microbatch']:g} B per rank per microbatch | "
              f"{transfer['logical_bytes_per_step']:g} B logical per step", file=file)
    for path in constraints["path_costs"].values():
        if path["wire_bytes"]:
            rate = path["effective_bytes_per_s"]
            installed = path.get("installed_bytes_per_s", rate)
            intake = path.get("endpoint_bytes_per_s")
            intake_text = "unstated" if intake is None else f"{intake / 1e9:.6g}"
            joules = path["energy_j"]
            energy = "energy unavailable" if joules is None else f"{joules:.6g} J"
            label = f"Rank move {path['level']}" if path.get("kind") == "rank_move" else path["level"]
            print(f"    {label} {path['from']} to {path['to']} | {path['wire_bytes']:g} B on wire | "
                  f"{path['seconds'] * 1e6:.6g} µs occupied | {energy} | "
                  f"installed {installed / 1e9:.6g}, intake {intake_text}, "
                  f"effective {rate / 1e9:.6g} GB/s | {path.get('binding', 'directed stitch')}", file=file)
    for row in constraints.get("forwarding", {}).values():
        joules = row["energy_j"]
        energy = "energy unavailable" if joules is None else f"{joules:.6g} J"
        print(f"    {row['binding']} {row['owner']} | {row['forwarded_bytes_per_step']:g} B forwarded | "
              f"{row['service_seconds'] * 1e6:.6g} µs | {energy} | "
              f"installed {row['installed_supply_bytes_per_s'] / 1e9:.6g}, "
              f"intake {row['consuming_intake_bytes_per_s'] / 1e9:.6g}, "
              f"effective {row['effective_bytes_per_s'] / 1e9:.6g} GB/s | "
              f"{row['buffer_bytes']:g}/{row['capacity_bytes']:g} B",
              file=file)
    for relay in constraints.get("relay_ranks", ()):
        print(f"    Forwarding-only chip {relay['rank']} | {relay['idle_w']:.6g} W idle | "
              f"{relay['idle_energy_j_per_step']:.6g} J idle per step", file=file)
    for key, row in constraints["physical_floor"]["resources"].items():
        if key.startswith("collective port:"):
            print(f"    {key} | {row['required_work']:g} B | "
                  f"{row['ceiling_per_s'] / 1e9:.6g} GB/s branch ceiling | "
                  f"{row['seconds'] * 1e6:.6g} µs minimum service", file=file)
    for name, receipt in constraints.get("asserted", {}).items():
        print(f"    {name} {receipt['classification']} | {receipt['value']} | "
              f"{receipt['scope']} | {receipt['source']}", file=file)
    if constraints.get("clock_limited_by"):
        print(f"    Clock limits {', '.join(constraints['clock_limited_by'])}", file=file)
    if constraints.get("rank_power"):
        rank, power = max(constraints["rank_power"].items(), key=lambda pair: pair[1]["board_power_upper_w"])
        print(f"    Chip {rank} has the highest board power bound at {power['board_power_upper_w']:.6g} W", file=file)
        if cap := constraints.get("evaluated_limits", {}).get("package.power_limit_w"):
            print(f"    Board power limit package.power_limit_w ({cap['limit_w_per_rank']:g} W/chip) evaluated "
                  f"across {cap['evaluated_ranks']} ranks ({cap['scope']} scope)", file=file)


def _print_expert_routing(joint, marginal=None):
    if joint:
        print(f"  Expert schedule   {joint['scope']}")
        print(f"  Expert capacity   {joint['capacity_scope']}")
        print(f"  Expert feasibility {joint['feasibility_status']} | {joint['feasibility_scope']}")
        print(f"  Expert precision   {joint['precision_status']}")
        for reason in joint["unverified_reasons"]:
            print(f"    {reason}")
        for reason in joint["precision_reasons"]:
            print(f"    {reason}")
        for name, link in joint["links"].items():
            split = link["endpoint_energy_split"]
            if split is not None:
                print(f"  Expert {name} link energy  {split['tx_fraction']:.1%} transmitter | {split['source']}")
        energy = joint["system_energy_j"]
        energy_text = "energy unavailable" if energy is None else f"{energy * 1e3:.3f} mJ/call"
        conditional = (" (conditional estimate)" if joint["precision_status"] == "unverified"
                       or joint["feasibility_status"] == "unverified" else "")
        print(f"  System energy     {energy_text}{conditional}")
        if missing := joint.get("missing_evidence", {}).get("energy"):
            print("    Missing energy: " + ", ".join(missing))
        if switch := joint["external_switch_energy_j"]:
            print(f"  Switch energy     {switch * 1e3:.6g} mJ/call included in system energy")
        print(f"  Routing time standard error  {joint['expected_step_standard_error_s'] * 1e3:.6g} ms")
        if any(r['estimate']['method'] != 'exact' for r in joint['layers'].values()):
            print(f"  Sample diagnostics  {joint['sample_diagnostics_scope']}")
            mean = joint["mean_step_time_interval_s"]
            if mean is not None:
                print(f"  Routing mean service interval  [{mean[0] * 1e3:.6g}, {mean[1] * 1e3:.6g}] ms/call")
            mean_energy = joint["mean_system_energy_interval_j"]
            if mean_energy is not None:
                print(f"  Mean system energy interval  [{mean_energy[0] * 1e3:.6g}, {mean_energy[1] * 1e3:.6g}] mJ/call")
        if joint["slo_service_margin_s"] or joint["precision_status"] == "unverified":
            upper = joint["step_time_upper_bound_s"]
            if upper is not None:
                print(f"  Routing service upper bound  {upper * 1e3:.6g} ms/call")
        for assumption in joint.get("default_assumptions", ()):
            print(f"  {assumption['status'].capitalize()}  {assumption['name']} = {assumption['value']} | "
                  f"{assumption['basis']}")
            effect = assumption.get("effect", {})
            for point in effect.get("points", ()):
                changes = point.get("change_percent", {})
                terms = ", ".join(f"{metric} {change:+.4g}%" if change is not None else f"{metric} unavailable"
                                  for metric, change in changes.items())
                print(f"    {point['factor']:g}×  {terms or point.get('unavailable', '')}")
            if "wire_bytes_per_extra_id_byte" in effect:
                total = sum(effect["wire_bytes_per_extra_id_byte"].values())
                print(f"    One extra ID byte adds {total:g} dispatch B across layer applications per microbatch")
        for rank in joint["ranks"]:
            capacity = ", ".join(f"{tier} {usage['required_bytes'] / 2**20:.3f}/{usage['capacity_bytes'] / 2**20:.3f}"
                                 for tier, usage in rank["capacity_by_tier"].items())
            print(f"    Rank {rank['rank']} capacity (MiB)  {capacity}")
        for name, layer in joint["layers"].items():
            estimate = layer["estimate"]
            ranks = layer["rank_layout"]
            traffic = []
            for phase, network in layer["network"].items():
                wire = sum(network["expected_wire_bytes_by_fabric"].values())
                payload = network["expected_payload_bytes"]
                detail = f" ({payload:.0f} B payload)" if not math.isclose(wire, payload) else ""
                traffic.append(f"{phase} {wire:.0f} B wire{detail}")
            count_kind = "outcomes" if estimate["method"] == "exact" else "draws"
            print(f"    {name} ({layer['law']}, {estimate['method']}, {estimate['outcomes']} {count_kind}"
                  f"{'' if estimate['converged'] else ', precision target unmet'})  "
                  f"peak {layer['expected_peak_assignments']:.3f} rows  "
                  f"{', '.join(traffic)}  "
                  f"{layer['expected_seconds'] * 1e3:.4f} ms/microbatch")
            placement = layer["placement_estimate"]
            if placement["groups"]:
                print(f"      Placement from {placement['groups']} sampled groups"
                      f" | distinct expert standard error {layer['placement_distinct_standard_error']:.6g}"
                      f" | {placement['scope']}")
            for phase, exchange in layer["network"].items():
                delivery = exchange.get("endpoint_delivery")
                if delivery and exchange["expected_payload_bytes"]:
                    print(f"      {phase} endpoint storage  {sum(delivery['expected_storage_read_bytes_by_rank']):.0f} B read, "
                          f"{sum(delivery['expected_storage_write_bytes_by_rank']):.0f} B written | "
                          f"{delivery['expected_on_die_service_s'] * 1e9:.6g} ns on-die delivery")
                for switch, buffer in exchange["switch_forwarding"].items():
                    print(f"      {phase} {switch}  {buffer['expected_bytes']:.0f} B forwarded | "
                          f"buffer bound {buffer['buffer_required_bytes_bound']:.0f}/{buffer['buffer_capacity_bytes']:.0f} B")
            for rank in ranks:
                i = rank["rank"]
                dispatch = layer["network"]["dispatch"]
                returned = layer["network"]["return"]
                resident = ", ".join(f"{tier} {amount / 2**20:.3f} MiB"
                                     for tier, amount in rank["expert_resident_bytes_by_tier"].items())
                traffic = ", ".join(f"{tier} {amount:.0f} B"
                                    for tier, amount in rank["expected_bytes_by_tier"].items())
                print(f"      Rank {i}  {rank['expected_assignments']:.3f} rows, "
                      f"{rank['expected_distinct_experts']:.3f} distinct experts  {resident}")
                print(f"        Dispatch {dispatch['expected_injected_bytes_by_rank'][i]:.0f} B out / "
                      f"{dispatch['expected_ejected_bytes_by_rank'][i]:.0f} B in, "
                      f"return {returned['expected_injected_bytes_by_rank'][i]:.0f} B out / "
                      f"{returned['expected_ejected_bytes_by_rank'][i]:.0f} B in  |  tier traffic {traffic}")
                coverage = defaultdict(float)
                for row in rank.get("operation_coverage", {}).values():
                    for variant in row["variants"]:
                        coverage[variant["mode"]] += variant["expected_instances_per_microbatch"]
                if coverage:
                    counts = ", ".join(f"{value:.4g} {mode}" for mode, value in sorted(coverage.items()))
                    print(f"        Expected operation instances per microbatch  {counts}")
                for operation, decision in rank.get("expert_mapping", {}).items():
                    target = decision.get("array") or ", ".join(decision["units"])
                    print(f"        {operation} {decision['decision']} on {target} ({decision['outcome']})")
    elif marginal:
        for name, layer in marginal.items():
            lo, hi = layer["expected_peak_assignments_bounds"]
            means = ", ".join(f"{value:.3f}" for value in layer["expected_assignments_by_ep_rank"])
            print(f"    {name}  mean rows by rank [{means}], expected peak in [{lo:.3f}, {hi:.3f}]  "
                  f"({layer['mapping']})")
            if "peak_bounds_basis" in layer:
                print(f"      Peak bounds use {layer['peak_bounds_basis']}")

def _print_workload_capacity(workload, scope, *, file=None):
    def sizes(key):
        return "/".join(f"{size:,}" for size in workload[key])

    embeddings = "tied" if workload["tie_word_embeddings"] else "untied"
    print(f"  Workload dimensions  vocabulary {workload['vocab_size']:,} | "
          f"hidden {workload['hidden_size']:,} | {workload['num_layers']:,} layers | {embeddings} embeddings",
          file=file)
    if workload["score_vocab_size"] != workload["vocab_size"]:
        print(f"    Scored vocabulary {workload['score_vocab_size']:,}", file=file)
    for key, label in (("intermediate_sizes", "FFN width"), ("attention_heads", "query heads"),
                       ("kv_heads", "KV heads"), ("head_sizes", "head width")):
        if workload[key]:
            print(f"    {label} {sizes(key)}", file=file)
    for tier, cap in scope["on_die_per_rank"].items():
        print(f"  On-die residency per chip  {tier} {cap['resident_bytes'] / 1e6:.2f} MB required "
              f"+ {cap['reserved_bytes'] / 1e6:.2f} MB reserved / {cap['available_bytes'] / 1e6:.2f} MB available",
              file=file)
    for probe in scope["vocabulary_probes"]:
        print(f"  Larger vocabulary {probe['vocab_size']:,} {probe['status']} with the other dimensions fixed",
              file=file)
        if probe.get("tensor"):
            print(f"    First refused tensor {probe['tensor']}", file=file)
        if (required := probe.get("required_resident_bytes")) is not None:
            available = ", ".join(f"{value / 1e6:.2f} MB available in {tier}"
                                  for tier, value in probe["eligible_tiers"].items())
            tail = f" / {available}" if available else ""
            print(f"    {required / 1e6:.2f} MB resident required per chip{tail}", file=file)
        elif probe.get("reason"):
            print(f"    {probe['reason']}", file=file)


def _print_declared_attachments(hardware, file=None):
    """One line per design-declared attachment, from the same record the JSON carries."""
    attachments = hardware.get("attachments")
    if not attachments:
        return
    from silicon.esd import protection_label

    for name, row in attachments.items():
        derive = row["derive"]
        esd = derive.get("esd")
        protection = f"ESD {protection_label(esd)}"
        shape = (f"{row['pitch_um']:g} µm pitch, {row['data_fraction']:.1%} payload sites" if row["geometry"] == "area"
                 else f"{row['gbps_per_mm']:,.1f} Gb/s per mm of edge")
        escape = row.get("edge_escape")
        binding = f" ({escape['binding']} binds)" if escape else ""
        print(f"  Declared attachment {name}  {row['kind']} from {row['extends']} | derived link at "
              f"{derive['clock_ghz']:g} GHz, {protection} | {row['gbps_per_lane']:g} Gb/s per lane | {shape}{binding}",
              file=file)


def _print_crossing_sizing_status(metrics, *, file=None):
    if reason := metrics.get("crossing_sizing_status"):
        print(f"UNVERIFIED {reason}", file=file)


def _print_sram_temperature_status(metrics):
    failures = metrics.get("sram_temperature_failures")
    if not failures:
        return
    file = sys.stderr if metrics["feasible"] is False else None
    print("UNQUALIFIED SRAM temperature", file=file)
    for reason in dict.fromkeys(row["reason"] for row in failures):
        print(f"  {reason}", file=file)
    receipts = {(row["component"], corner["temperature_c"], corner["reason"])
                for row in failures for corner in row["failed_corners"]}
    for component, temperature, reason in sorted(receipts):
        print(f"  {component.removeprefix('memory:')} failed qualification at {temperature:g} °C. {reason}", file=file)


def _print_design_result(result):
    metrics = result["results"]
    constraints = result["constraints"]
    _print_sram_temperature_status(metrics)
    _print_crossing_sizing_status(metrics, file=sys.stderr if metrics["feasible"] is False else None)
    _print_default_assumptions(metrics.get("default_assumptions", ()),
                               file=sys.stderr if metrics["feasible"] is False else None)
    _print_asserted(metrics.get("asserted", {}))
    if bounded := metrics.get("bounded_inputs"):
        from vlsr.lookup_bound import lines

        for text in lines(bounded):
            print(f"  {text}")
    if metrics["feasible"] is False:
        thermal = constraints.get("thermal") or {}
        _print_infeasibility(constraints["infeasibility_reasons"] or constraints["warnings"],
                             unverified_search=bool(thermal.get("clock_search_stop"))
                             and thermal.get("status") != "qualification budget exhausted")
        _print_thermal_policy(result, file=sys.stderr)
        _print_thermal_constraints(constraints, file=sys.stderr, prints_limits=True)
        _print_characterized_compute(result.get("hardware", {}), file=sys.stderr)
        _print_range(result, file=sys.stderr)
        _print_scenario_defaults(result, file=sys.stderr)
        _print_kv_pages(constraints, file=sys.stderr)
        if "capacity_scope" in constraints:
            _print_workload_capacity(result["workload"], constraints["capacity_scope"], file=sys.stderr)
        _print_layer_pipeline(metrics.get("pipeline"), constraints, metrics["tokens_per_step_system"], file=sys.stderr)
        _print_mapper_constraints(constraints, show_search="report" in result, file=sys.stderr)
        _print_dynamic_energy(metrics, file=sys.stderr)
        _print_design_limits(constraints, file=sys.stderr)
        _print_unbounded_thermal_scale(constraints, file=sys.stderr)
        _print_floor_constraints(constraints, file=sys.stderr)
        _print_cache_constraints(constraints, file=sys.stderr)
        _print_memory_completion(constraints, file=sys.stderr)
        _print_memory_controllers(result["hardware"], file=sys.stderr)
        _print_floorplan(result["hardware"], file=sys.stderr)
        _print_link_circuits(result["hardware"].get("link_circuits", {}), file=sys.stderr)

        _print_collective_schedules(constraints, file=sys.stderr)
        return
    _print_scenario_defaults(result)
    workload = result["workload"]
    formats = ", ".join(f"{_friendly_name(name)} {fmt}" for name, fmt in workload["precision"].items())
    print(f"{workload['model']} | {workload['phase']} | batch {workload['batch']} | context {workload['context']} "
          f"| {workload['active_ranks']}/{workload['installed_ranks']} ranks")
    if call := workload.get("call"):
        scored = call["scored_positions_per_sequence"]
        print(f"  Cached prefix {call['cached_prefix']} tokens | {call['query_tokens']} queries at positions "
              f"[{call['position_start']}, {call['position_stop']}) | {scored} scored positions/sequence")
    elif "scored_positions_per_sequence" in workload:
        print(f"  Scored positions/sequence  {workload['scored_positions_per_sequence']}")
    _print_model_source(workload)
    print(f"  Precision         {formats}")
    _print_loop(workload)
    if "capacity_scope" in constraints:
        _print_workload_capacity(workload, constraints["capacity_scope"])
    _print_sampling(workload)
    _print_kv_pages(constraints)
    _print_expert_routing(metrics.get("expert_routing"), workload.get("expert_routing_layers"))
    _print_proxy_inputs(result["hardware"])
    _print_link_circuits(result["hardware"].get("link_circuits", {}))
    token_kind = f"{metrics['token_kind']} tokens"
    if result["kind"] == "training" and "schedule" in result:
        optimizer = workload.get("optimizer")
        basis = f" | optimizer {optimizer}" if optimizer else ""
        schedule = result["schedule"]
        optimizer_only = workload["phase"] == "optimizer"
        count_label = "associated training tokens per update" if optimizer_only else "tokens processed across active ranks"
        unit = "ms/update" if optimizer_only else "ms"
        if bounds := metrics.get("step_time_range_s"):
            elapsed = f"{bounds['low'] * 1e3:.3f}–{bounds['high'] * 1e3:.3f} {unit} ({bounds['scope']})"
        else:
            elapsed = f"{metrics['step_time_s'] * 1e3:.3f} {unit}"
        training_label = "Diagnostic training step" if metrics.get("sram_temperature_failures") else "Training"
        print(f"  {training_label:<16} {elapsed} | {metrics['tokens_per_step_system']:,} {count_label}{basis}")
        if optimizer_only:
            token_kind = "associated training tokens"
        print(f"  Timing boundary  {schedule['time_boundary']}")
        print(f"  Hardware evidence  {schedule['hardware_evidence']['status']}")
        if unresolved := schedule["hardware_evidence"].get("unqualified"):
            print(f"  Unqualified hardware  {', '.join(unresolved)}")
        if attention := schedule.get("attention_execution"):
            print(f"  Attention workload  {attention['launch_boundary']}. {attention['measurement_scope']}")
        for role, formats in schedule["parameter_storage_formats"].items():
            if formats:
                print(f"  {role.capitalize()} parameter storage  {', '.join(formats)}")
        if "pool" in schedule:
            print(f"  Stage and pool   {schedule['order'][0]} in {schedule['pool']}")
        print(f"  Schedule         {schedule['microbatches']} microbatches | "
              f"{schedule['data_parallel_ranks']} data-parallel ranks")
        if schedule["loss_tokens_per_system_step"] is not None:
            print(f"  Loss tokens      {schedule['loss_tokens_per_system_step']:,} per system step")
        for phase, service in schedule["phase_service"].items():
            print(f"  {_friendly_name(phase):16} {service['kernel_seconds'] * 1e3:.3f} ms of kernel service "
                  f"across {service['kernels']} scheduled kernels per rank")
    unverified = metrics["feasible"] is None or metrics.get("precision_status") == "unverified"
    if unverified:
        print("Throughput unverified | energy efficiency unverified")
    else:
        token_label = token_kind if metrics.get("metrics_scope") != "nominal counterfactual" else f"{token_kind}, nominal counterfactual"
        rate = f"{_format_quantity(metrics['tokens_per_s'])} tokens/s ({token_label})"
        efficiency = metrics["tokens_per_j"]
        print(f"{rate} | energy unavailable" if efficiency is None else
              f"{rate} | {_format_quantity(efficiency)} tokens/J")
    _print_floorplan(result["hardware"])
    _print_declared_attachments(result["hardware"])
    if unverified:
        print("  Installed cost and throughput per USD unverified")
    else:
        title = "Installed cost proxy, nominal counterfactual" if metrics.get("metrics_scope") == "nominal counterfactual" else "Installed cost proxy"
        _print_cost(result.get("cost_proxy"), title=title)
    _print_service_latency(result)
    _print_range(result)
    _print_cost_missing(result)
    _print_rate_limits(result["hardware"], metrics)
    _print_input_evidence(result["hardware"])
    _print_layer_pipeline(metrics.get("pipeline"), constraints, metrics["tokens_per_step_system"])
    _print_carrier_interface(result["hardware"].get("carrier_link"))
    tiers = result["hardware"]["memory"]
    print("  Capacity per active rank (MiB)")
    for level, cap in constraints["capacity_bytes"].items():
        tier = tiers.get(level, {})
        reserved = cap["required"] - cap["used"]
        physical = f"{_friendly_name(tier.get('technology', level))}, {_friendly_name(tier.get('attachment', 'local'))}"
        reticle = (f" | busiest reticle {cap['busiest_reticle'] / 2**20:.2f} / {cap['reticle_total'] / 2**20:.2f}"
                   if "busiest_reticle" in cap else "")
        print(f"    {level} ({physical})  {cap['used'] / 2**20:.2f} resident + {reserved / 2**20:.2f} reserved "
              f"/ {cap['total'] / 2**20:.2f}{reticle}")
    for role, levels in constraints["resident_bytes_by_role"].items():
        for tier, classes in levels.items():
            print(f"    {role} in {tier}  " + ", ".join(f"{_friendly_name(cls)} {value / 2**20:.2f} MiB"
                                                         for cls, value in sorted(classes.items())))
    if constraints.get("expert_layer_assignments_by_tier"):
        counts = constraints["expert_layer_assignments_by_tier"]
        print("  Routed layer-expert placements  " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
        print(f"  Routing inputs     {workload['expert_routing']}")
    times = constraints["critical_path_seconds"]
    roles = result["hardware"].get("compute_labels")
    schedule_label = "Diagnostic schedule limits" if metrics.get("sram_temperature_failures") else "Schedule limits"
    energy_label = "Mean chip energy" if metrics.get("expert_routing") else "Energy per chip"
    print(f"  {schedule_label}   " + ", ".join(
        f"{_public_label(label, tiers, roles)} ({time * 1e3:.3f} ms)" for label, time in list(times.items())[:4]))
    if "marginal_value" in result:
        print("  Schedule limits credit each kernel's full time to its largest timing term. "
              "Marginal gain measures how one rate changes the scheduled step time.")
    energy = constraints["energy_j_per_rank"]
    if energy is not None:
        print(f"  {energy_label}  " + ", ".join(
            f"{_public_label(label, tiers, roles)} ({value * 1e3:.3f} mJ)"
            for label, value in sorted(energy.items(), key=lambda x: -x[1]) if value))
    if constraints.get("collective_schedules"):
        _print_collective_schedules(constraints)
    else:
        for name, path in constraints["collective_path_per_rank"].items():
            joules = path["energy_j"]
            energy_text = f"{joules * 1e3:.4f} mJ" if joules is not None else "energy unavailable"
            print(f"  {_public_label(name, tiers)} per rank  {path['seconds'] * 1e3:.3f} ms, {energy_text}")
    _print_thermal_policy(result)
    _print_thermal_constraints(constraints, prints_limits=True)
    _print_weight_delivery(tiers)
    _print_characterized_compute(result["hardware"], detail="report" in result,
                                 effective=metrics.get("effective_clock_ghz"))
    _print_mapper_constraints(constraints, show_search="report" in result)
    _print_floor_constraints(constraints, mapped_seconds=metrics["step_time_s"], roles=roles)
    _print_dram_constraints(constraints)
    _print_memory_controllers(result["hardware"])
    _print_cache_constraints(constraints)
    _print_memory_completion(constraints)
    _print_detailed_memory(result.get("report", {}).get("ops", ()))
    _print_design_limits(constraints)
    _print_unbounded_thermal_scale(constraints)


def _print_hbm3_pins(pins, *, file):
    ca, read, write = (pins[direction] for direction in ("ca", "read", "write"))
    alignment = pins["wdqs_to_ck"]
    print(f"    HBM3 {pins['pin_rate_gbps']:g} Gb/s at the stack bumps ({pins['qualification']}). "
          f"{pins['source']}. {pins['scope']}", file=file)
    print(f"      Nominal CA setup/hold/pulse {ca['selected_setup_ns']:.9g}/{ca['selected_hold_ns']:.9g}/"
          f"{ca['selected_pulse_ns']:.9g} ns, {ca['setup_min_ns']:.9g}/{ca['hold_min_ns']:.9g}/"
          f"{ca['pulse_min_ns']:.9g} ns minimum. CK and WDQS duty "
          f"{pins['ck_and_wdqs_selected_duty_fraction']:.0%}.", file=file)
    print(f"      Nominal WDQS/2 to CK {alignment['selected_ns']:.9g} ns with device limits "
          f"[{alignment['min_ns']:+.9g}, {alignment['max_ns']:+.9g}] ns.", file=file)
    print(f"      Read WDQS to RDQS [{read['wdqs_to_rdqs_min_ns']:.9g}, {read['wdqs_to_rdqs_max_ns']:.9g}] ns "
          f"with {read['wdqs_to_rdqs_budget_ns']:.9g} ns budgeted. "
          f"DQ window [{read['dq_window_opens_after_rdqs_ns']:.9g}, "
          f"{read['dq_window_closes_after_rdqs_ns']:.9g}] ns after RDQS. "
          f"Valid by RL + {read['valid_by_after_rl_ns']:.9g} ns, sample at RL + {read['sample_after_rl_ns']:.9g} ns.",
          file=file)
    write_open, write_close = write["selected_dq_window_about_trained_sample_ns"]
    print(f"      Write DQ reference at WL + {write['first_dq_reference_after_wl_ns']:.9g} ns, "
          f"first WDQS at WL {write['first_wdqs_after_wl_ns']:+.9g} ns. "
          f"DQ pulse ≥ {write['dq_pulse_min_ns']:.9g} ns and trained input window ≥ {write['dq_valid_min_ns']:.9g} ns. "
          f"Nominal interval [{write_open:.9g}, {write_close:.9g}] ns about the trained sample. "
          f"WDQS-to-DQ device offset [{write['wdqs_to_dq_min_ns']:.9g}, {write['wdqs_to_dq_max_ns']:.9g}] ns.",
          file=file)
    for name, strobe in pins["strobes"].items():
        print(f"      {name.replace('_', ' ')} preamble/postamble "
              f"{strobe['preamble_ns']:.9g}/{strobe['postamble_ns']:.9g} ns.", file=file)
    print(f"      Ideal CA setup/hold/pulse margin {ca['setup_margin_ns']:.9g}/"
          f"{ca['hold_margin_ns']:.9g}/{ca['pulse_margin_ns']:.9g} ns. "
          f"Centered read window margin {read['centered_window_margin_ns']:.9g} ns per side.", file=file)
    if route := pins.get("routed_dq"):
        print(f"      Write DQ ({route['qualification']}) across {route['length_mm']:.9g} mm. "
              f"R {route['resistance_ohm']:.9g} ohm, ground/coupling C "
              f"{route['ground_ff']:.9g}/{route['coupling_ff']:.9g} fF, "
              f"stack load {route['stack_load_ff']:.9g} fF, ideal swing {route['ideal_swing_v']:.9g} V.", file=file)
        for name, case in route["aggressor_cases"].items():
            print(f"      {name.replace('_', ' ')} neighbors: Elmore moment {case['write_elmore_ps']:.9g} ps, "
                  f"ideal supply energy {case['write_ideal_rise_supply_pj']:.9g} pJ per rise.", file=file)
        print(f"      {route['scope']} {route['route_source']} {route['load_source']} {route['swing_source']}", file=file)
    if installed := pins.get("installed_timing"):
        evidence = installed["evidence"]
        stack = evidence["stack_ns"]
        print(f"      Installed timing evidence. {evidence['source']}", file=file)
        print(f"      Installed WDQS/2 to CK [{stack['wdqs_to_ck_min']:+.9g}, "
              f"{stack['wdqs_to_ck_max']:+.9g}] ns.", file=file)
        for label, group in (("Host", "host_ns"), ("Route", "route_ns")):
            terms = ", ".join(f"{field} {value:.9g} ns" for field, value in evidence[group].items())
            print(f"      {label} timing {terms}.", file=file)
        for field, value in installed["edge_delays_ns"].items():
            print(f"      {field} {value:.9g} ns.", file=file)
        for field, value in installed["margins"].items():
            print(f"      {field} margin {value:.9g}.", file=file)
    for name, scope in pins["unresolved"].items():
        print(f"      Unresolved {name}. {scope}", file=file)


def _print_memory_controllers(fabric, *, file=None):
    for name, tier in fabric.get("memory", {}).items():
        for path, reason in tier.get("unresolved_reasons", {}).items():
            print(f"  {path} unavailable | {reason}", file=file)
        for field in ("dq_device_pin_timing", "dq_pin_leakage_limit", "dq_termination_calibration",
                      "hbm3_pin_leakage_limit", "hbm3_dq_energy_reference",
                      "hbm3_logic_endpoint_energy", "hbm3_logic_endpoint_idle_power"):
            if statement := tier.get("assumptions", {}).get(field):
                print(f"  {name} {_friendly_name(field)} | {statement}", file=file)
        if device_class := tier.get("device_class"):
            print(f"  {name} device class | {device_class}", file=file)
        if energy := tier.get("dram_energy"):
            print(f"  {name} DRAM energy ({energy['status']}). {energy['scope']}", file=file)
            if energy["missing"]:
                print(f"    Missing {', '.join(energy['missing'])}", file=file)
            for field, label, unit in (
                ("read_pj_per_dq_bit", "Array read", "pJ/DQ bit"),
                ("write_pj_per_dq_bit", "Array write", "pJ/DQ bit"),
                ("activation_precharge_pj_per_page", "ACT/PRE", "pJ/opened page"),
                ("standby_w_per_instance", "Standby", "W per instance"),
                ("refresh_w_per_instance", "Refresh", "W per instance"),
            ):
                provenance = energy.get("quantities", {}).get(field, {}).get("label")
                suffix = f" | {provenance}" if provenance else ""
                if (value := energy[field]) is not None:
                    print(f"    {label} {value:.6g} {unit}{suffix}", file=file)
                elif provenance:
                    print(f"    {label} {provenance}", file=file)
            standby = energy.get("quantities", {}).get("standby_w_per_instance", {})
            if "reference_die_equivalents" in standby:
                print(f"      {standby['scope']} {standby['derivation']}", file=file)
                print(f"      {standby['table_and_conditions']} {standby['test_method']} | "
                      f"{standby['document']}", file=file)
            if reference := energy.get("published_current_reference"):
                print(f"    Current reference | {reference['source']} | {reference['table_and_conditions']}", file=file)
                for key, observation in reference["observations"].items():
                    print(f"      {key} {observation['value']:g} {reference['unit']} | {observation['mode']}", file=file)
                print(f"      {reference['scope']} {reference['provenance_note']}", file=file)
                print(f"      {reference['document']}", file=file)
            if energy["rails_v"]:
                rails = ", ".join(f"{rail} {volts:g} V" for rail, volts in energy["rails_v"].items())
                print(f"    Supply rails {rails}", file=file)
            if source := energy.get("circuit_source"):
                print(f"    Circuit inputs {source}", file=file)
            if (coefficient := energy.get("dq_attachment_pj_per_bit")) is not None:
                print(f"    DQ attachment {coefficient:.6g} pJ/bit at its sourced conditions. "
                      f"{energy['dq_attachment_source']}", file=file)
            for direction, dq in energy.get("dq_energy", {}).items():
                print(f"    DQ {direction} {dq['fixed_pj_per_bit']:.6g} pJ/bit fixed, "
                      f"{dq['pj_per_rise']:.6g} pJ/rise at rise fraction {dq['rise_fraction']:.6g}", file=file)
            if capture := energy.get("dq_transition_characterization"):
                for direction in ("read", "write"):
                    dq = capture[direction]
                    print(f"    DQ {direction} {dq['total_pj_per_active_bit']:.12g} pJ/active DQ bit "
                          f"at measured activity {capture['activity']:g} in the characterized pattern.", file=file)
            if capture := energy.get("clocked_hbm_characterization"):
                for direction in ("read", "write"):
                    if direction not in capture:
                        continue
                    observation = capture[direction]
                    latch_count = sum(observation["valid_latch_samples"].values())
                    print(f"    Clocked HBM coupon {direction} at {capture['temperature_c']:g} °C | "
                          f"{latch_count} valid latch samples.", file=file)
                    if work := observation.get("coupon_work_pj_per_delivered_dq_bit"):
                        print(f"      {work['active_minus_held_total']:.12g} pJ per delivered DQ bit above held | "
                              f"{observation['dq_transitions']} DQ transitions in "
                              f"{observation['valid_latch_samples']['dq']} delivered bits.", file=file)
                    if aperture := observation.get("receiving_bump_aperture"):
                        mask_count = sum(group["mask_pass_samples"] for group in aperture.values())
                        dq = aperture["dq"]
                        print(f"      {mask_count} receiving bump mask checks passed | DQ bounded minima "
                              f"{dq['minimum_bounded_setup_ps']:.6g} ps setup, "
                              f"{dq['minimum_bounded_hold_ps']:.6g} ps hold.", file=file)
        if port := tier.get("port_timing"):
            read = "unavailable" if port["read_ns"] is None else f"{port['read_ns']:.6g} ns"
            write = "unavailable" if port["write_ns"] is None else f"{port['write_ns']:.6g} ns"
            print(f"  {name} port timing | read {read} | write {write} | "
                  f"granule {port['access_granularity_bytes']} B", file=file)
        pipe = tier.get("controller_pipeline")
        phase = tier.get("memory_interface")
        pins = (phase or {}).get("hbm3_pins", {})
        if not pipe or ("qualification" not in pipe and "installed_timing" not in pins):
            continue
        qualification = f" ({pipe['qualification']})" if "qualification" in pipe else ""
        print(f"  {name} memory controller{qualification} at {pipe['clock_ghz']:g} GHz. "
              f"{pipe['request_cycles']} request cycles, {pipe['response_cycles']} response cycles.", file=file)
        if crossing := pipe.get("clock_crossing"):
            print(f"    FIFO crossing {crossing['receiving_cycles']:g} receiving cycles. {crossing['source']}",
                  file=file)
            print(f"    FIFO receiving clocks | request and write payload {pipe['clock_ghz']:g} GHz | "
                  f"read response {crossing['host_clock_ghz']:g} GHz", file=file)
        if phase:
            if phase["qualification"] == "unresolved":
                print(f"    Device command phase unresolved at {phase['controller_ratio']:g} CK per controller cycle. "
                      f"{phase['scope']}", file=file)
            else:
                signals = phase["signals"]
                print(f"    Device command phase ({phase['qualification']}) at {phase['controller_ratio']} CK per "
                      f"controller cycle, {signals['dfi_beat_bits']} data bits per interface beat. {phase['scope']}",
                      file=file)
                print(f"    Command-to-data phase | first read DQ {phase['first_dq_read_ns']:g} ns | "
                      f"first write DQ {phase['first_dq_write_ns']:g} ns | "
                      f"controller read valid {phase['read_valid_ns']:g} ns. {phase['source']}", file=file)
            if pins:
                _print_hbm3_pins(pins, file=file)
        if geometry := tier.get("dq_geometry"):
            candidates = ", ".join(f"{row['active_dq_bits']:,} DQ at {row['lane_rate_gbps']:g} Gb/s"
                                   for row in geometry["alternatives"])
            print(f"    Active DQ geometry unresolved. Selected {geometry['selected_bits']:,} DQ. "
                  f"Alternatives: {candidates}. {geometry['basis']}", file=file)
        if scenarios := tier.get("controller_scenarios"):
            print(f"    Controller scenarios ({scenarios['qualification']}). {scenarios['basis']}", file=file)
            for endpoint in ("fast", "slow"):
                case = scenarios[endpoint]
                print(f"      {endpoint} | {case['gear_ck']} CK per controller cycle | "
                      f"{case['bursts_per_cycle']} bursts/cycle | {case['outstanding_bursts_per_pseudochannel']} "
                      f"read slots per pseudochannel | {case['descriptor_bytes']} B descriptor | "
                      f"{case['read_service_ns_per_burst']:.6g} ns read cadence | "
                      f"{case['write_service_ns_per_burst']:.6g} ns write cadence", file=file)
        if route := tier.get("timed_route"):
            bandwidth = tier["bandwidth"]
            link = bandwidth["serial_link_ceiling_bytes_per_s"]
            controller = bandwidth["controller_service_ceiling_bytes_per_s"]
            print(f"    Serial link ceiling {_bandwidth(link)} GB/s", file=file)
            if controller is not None:
                print(f"    Controller burst port ceiling {_bandwidth(controller)} GB/s | "
                      f"modeled device stream {_bandwidth(bandwidth['device_stream_bytes_per_s'])} GB/s", file=file)
            if credit := bandwidth.get("controller_read_service_ceiling_bytes_per_s"):
                print(f"    Controller read credit ceiling {_bandwidth(credit)} GB/s", file=file)
            print(f"    Request route {' → '.join(route['request'])} | data route {' → '.join(route['data'])}.", file=file)
            for hop, timing in route["links"].items():
                data_ns = timing["latency_ns"]
                delays = (timing["request_latency_ns"], data_ns, timing["write_latency_ns"])
                transit = []
                for direction, delay in zip(("command", "read", "write"), delays):
                    delay = data_ns if delay is None else delay
                    transit.append(f"{direction} unavailable" if delay is None else f"{direction} {delay:g} ns")
                print(f"    {hop} | {_bandwidth(timing['bandwidth_bytes_per_s'])} GB/s | " + " | ".join(transit), file=file)
        if scheduler := tier.get("dram_timing", {}).get("simulator_scheduler"):
            if "reason" in scheduler:
                print(f"    {scheduler['reason']}", file=file)
            else:
                print(f"    HBM scheduler ({scheduler['qualification']}) {scheduler['scheduler']}, "
                      f"{scheduler['scope']}, {scheduler['refresh_manager']}.", file=file)
        if "area_mm2" in pipe:
            print(f"    Controller area {pipe['area_mm2']:g} mm² on {tier['host']}.", file=file)
        if "standby_w" in pipe:
            print(f"    Controller standby {pipe['standby_w']:g} W.", file=file)
        if "activity_pj_per_burst" in pipe:
            energy = ", ".join(f"{kind} {value:g} pJ" for kind, value in pipe["activity_pj_per_burst"].items())
            print(f"    Active controller energy per burst {energy}.", file=file)
        if model := tier.get("controller_characterization"):
            print(f"    {model['label']} | {model['slices_per_instance']} slices per memory instance | "
                  f"{model['area_mm2_per_instance']:g} mm² | {model['leakage_w_per_instance']:g} W leakage", file=file)
            for field, values in model.get("characterization_mismatches", {}).items():
                installed = values["installed"] if values["installed"] is not None else "unavailable"
                print(f"    Controller binding {field} | installed {installed} | "
                      f"characterized {values['characterized']}", file=file)
            if reference := model.get("logic_stage_reference"):
                print(f"    LiteDRAM logic budget {reference['request_cycles']} request and "
                      f"{reference['response_cycles']} response cycles. {reference['source']}", file=file)
                print(f"    Aggregate first request to CA {reference['aggregate_first_request_to_ca_cycles']} cycles. "
                      f"{reference['scope']}", file=file)
            print(f"    {model['characterized_banks_per_slice']} banks per characterized slice, "
                  f"{model['configured_banks_per_slice']} banks per configured slice. "
                  f"Routed minimum period {model['routed_min_period_ns']:g} ns.", file=file)
            print(f"    {model['standby_w_per_instance']:g} W standby | "
                  f"{model['sustained_read_w_per_instance']:g} W at the sustained read ceiling per memory instance.",
                  file=file)
            if "host_area_fraction_per_instance" in model:
                print(f"    {model['host_area_fraction_per_instance']:.3%} of the owning die per memory instance.", file=file)
            elif not model["installed"]:
                print("    Standalone controller circuit estimate per memory instance.", file=file)
            for row in model.get("default_assumptions", ()):
                print(f"    {row['status'].capitalize()} {row['name']}. {row['basis']}", file=file)
                for point in row["sensitivity"]:
                    if "unavailable" in point:
                        print(f"      Sensitivity {point['parameter']} ×{point['factor']:g}. {point['unavailable']}", file=file)
                        continue
                    extra = (f" | {point['area_mm2_per_instance']:g} mm² | "
                             f"{point['read_activity_pj_per_burst']:g} pJ/read burst | "
                             f"{point['standby_w_per_instance']:g} W standby | {point['request_latency_ns']:g} ns request"
                             if "area_mm2_per_instance" in point else
                             f" | {point['bank_groups']} bank groups per SID" if "bank_groups" in point else
                             f" | {point['clock_ghz']:g} GHz")
                    if "known_precharged_first_read_ns" in point:
                        extra += (f" | {point['known_precharged_first_read_ns']:.3f} ns known precharged first read"
                                  f" | {point['known_precharged_read_completion_ns']:.3f} ns completion")
                    print(f"      Sensitivity {point.get('parameter', 'isolated controller budget and port')} "
                          f"×{point['factor']:g} per memory instance. "
                          f"{_bandwidth(point['effective_read_bytes_per_s_per_instance'])} GB/s "
                          f"({point['binding']}){extra}.", file=file)


def _print_memory_completion(constraints, *, file=None, show_status=True):
    if domains := constraints.get("clock_domains"):
        from vlsr.clock_domains import format_domains

        for line in format_domains(domains):
            print(line, file=file)
    for stage in constraints.get("stage_constraints", ()):
        if domains := stage["constraints"].get("clock_domains"):
            from vlsr.clock_domains import format_domains

            print(f"  Pipeline stage {stage['stage']} clocks", file=file)
            for line in format_domains(domains):
                print(line, file=file)
    item = constraints.get("memory_completion")
    if not item:
        return
    status = item.get("qualification", item["status"])
    if show_status:
        print(f"  Memory completion {status}", file=file)
        if item.get("estimated"):
            print("    Estimated timing stages: " + ", ".join(item["estimated"]), file=file)
        for warning in constraints.get("warnings", ()):
            if warning.startswith("Fused timing without a tile schedule"):
                print(f"    {warning}", file=file)
    if item["status"] != "disabled" and item["added_kernel_s"] is not None:
        print(f"    Added modeled service {item['added_kernel_s'] * 1e6:.3f} µs (summed across scheduled components)",
              file=file)
    if show_status and item["missing"]:
        print("    Missing: " + ", ".join(item["missing"]), file=file)
    if show_status and "collective" in item:
        for label, key in (("Local memory", "local_memory"), ("Collective", "collective")):
            side = item[key]
            print(f"    {label} completion {side['status']}", file=file)
            if side["missing"]:
                print("      Open stages: " + ", ".join(side["missing"]), file=file)
            if side.get("estimated"):
                print("      Estimated stages: " + ", ".join(side["estimated"]), file=file)
    if intake := item.get("indexed_consumer_intake"):
        print(f"    Delivered indexed consumer intake {intake['classification']} | {intake['scope']}", file=file)
    if bound := item.get("gather_memory_bound"):
        print(f"    {bound['level']} ({bound['technology']}) installed peak supply "
              f"{bound['installed_supply_bytes_per_s']:g} B/s", file=file)
        print(f"    Useful row payload alone needs at least {bound['supply_s_per_useful_row']:g} s at that supply",
              file=file)
    if bound := item.get("gather_hbm_bound"):
        print(f"    {bound['level']} ({bound['technology']}) installed peak supply "
              f"{bound['installed_supply_bytes_per_s']:g} B/s", file=file)
        if burst := bound["burst_payload_bytes"]:
            print(f"    If a burst reaches HBM, {burst} B payload needs at least "
                  f"{bound['supply_s_per_burst_if_reached']:g} s at that supply", file=file)
        print(f"    If a complete row reaches HBM, payload needs at least "
              f"{bound['supply_s_if_full_row_reaches_hbm']:g} s at that supply", file=file)
        for name, rate in bound["staging_peak_bytes_per_s"].items():
            supply = f"{rate:g} B/s" if rate is not None else "not published by the vendor"
            print(f"    Declared staging tier {name} peak array supply {supply}", file=file)
    if item.get("mapped_boundary_kernels"):
        print(f"    Native wave boundaries for {item['mapped_boundary_kernels']} kernels", file=file)
    if item.get("analytical_query_tile_kernels"):
        print(f"    Analytical query-row dependencies for {item['analytical_query_tile_kernels']} kernels", file=file)


def _print_detailed_memory(ops):
    for op in ops:
        for level, data in op.get("indexed_read_service", {}).items():
            charged = data["charged_service_s"]
            service = f" | charged service {charged:g} s" if charged is not None else ""
            print(f"    {op['name']} indexed reads at {level} | {data['transactions']:g} transactions × "
                  f"{data['granule_bytes']:g} B | nominal {data['nominal_issue_ns_per_scope']:g} ns per issue "
                  f"({data['scope']}) | issue {data['nominal_issue_s']:g} s | "
                  f"installed supply {data['installed_supply_bytes_per_s']:g} B/s{service}")
            print(f"      Source {data['source']}")
            if data.get("technology_source") and data["technology_source"] != data["source"]:
                print(f"      Technology source {data['technology_source']}")
        tile = (op.get("memory_completion") or {}).get("analytical_query_tile")
        if not tile:
            continue
        print(f"    {op['name']} query tile | completion {tile['completion_not_before_s'] * 1e9:.3f} ns")
        print(f"      {tile['scope']}")
        print(f"      Kernel terminal release {tile['terminal_output_release_not_before_s'] * 1e9:.3f} ns | "
              f"final output tail {tile['terminal_output_tail_s'] * 1e9:.3f} ns")
        for phase in tile["phases"]:
            print(f"      {phase['operation']} | request {phase['request_not_before_s'] * 1e9:.3f} ns | "
                  f"operand readiness {phase['operands_ready_not_before_s'] * 1e9:.3f} ns | "
                  f"output release {phase['output_release_not_before_s'] * 1e9:.3f} ns | "
                  f"commit {phase['output_committed_not_before_s'] * 1e9:.3f} ns")
            for direction, paths in (("input", phase["input_paths"]), ("output", phase["output_paths"])):
                for path in paths:
                    tensor = path["tensor"] + " via " if "tensor" in path else ""
                    print(f"        {direction} {tensor}{path['tier']} | "
                          f"first beat {path['first_beat_not_before_s'] * 1e9:.3f} ns | "
                          f"last beat {path['last_beat_not_before_s'] * 1e9:.3f} ns")


def _print_kv_pages(constraints, *, file=None):
    def print_tiers(ledger, scope):
        if pages := ledger.get("kv_pages_by_tier"):
            print(f"  Static KV pages per call (B/rank){scope}", file=file)
            for tier, usage in pages.items():
                print(f"    {tier}  {usage['allocated_bytes']:,.0f} allocated | "
                      f"{usage['read_bytes']:,.0f} read | {usage['write_bytes']:,.0f} written", file=file)

    print_tiers(constraints, "")
    for stage in constraints.get("stage_constraints", ()):
        print_tiers(stage["constraints"], f" | pipeline stage {stage['stage']}, ranks {json.dumps(stage['ranks'])}")


def _print_mapper_constraints(constraints, *, show_search=False, file=None):
    addressed = constraints.get("addressed_sram", {})
    for name, row in addressed.get("allocations", {}).items():
        slots = ", ".join(f"{region} {size:g} B" for region, size in row["bytes_by_region"].items())
        print(f"  SRAM placement {name} on {row['tier']} ({slots})", file=file)
    for name, row in constraints.get("addressed_dram", {}).get("allocations", {}).items():
        slots = ", ".join(f"PC {region} {size:g} B" for region, size in row["bytes_by_region"].items() if size)
        print(f"  DRAM placement {name} on {row['tier']} ({slots})", file=file)
    mapping = constraints.get("mapping")
    if mapping:
        analytic = sum(mapping["analytic_gemms_by_reason"].values())
        print(f"  GEMM mapping      {mapping['native_gemms']:,} AccelForge | {analytic:,} analytic", file=file)
        if mapping["native_attention_groups"]:
            print(f"  Attention mapping {mapping['native_attention_groups']:,} AccelForge fused", file=file)
        if mapping.get("native_online_attention_groups"):
            print(f"    Online softmax    {mapping['native_online_attention_groups']:,} fused", file=file)
        if mapping.get("native_split_attention_groups"):
            print(f"    Split-KV softmax    {mapping['native_split_attention_groups']:,} fused", file=file)
        if mapping["native_attention_groups"] and mapping.get("attention_split") == "disabled":
            print("    Split-KV softmax    not searched (mapper option attention_split: disabled)", file=file)
        if mapping.get("native_projection_groups"):
            print(f"  Projection mapping {mapping['native_projection_groups']:,} AccelForge fused", file=file)
        coverage = mapping.get("coverage_by_mode", {})
        if coverage:
            scopes = " | ".join(f"{count:,} {mode}" for mode, count in coverage.items())
            print(f"  Operation mapping {scopes}", file=file)
        if search := mapping.get("schedule_search"):
            print(f"  Mapping schedule {len(search['evaluated']) - 1} of {search['trial_budget']} alternate trials", file=file)
            if show_search:
                for row in search["evaluated"]:
                    plans = ", ".join(row["overrides"]) or "nominal"
                    if row["step_seconds"] is None:
                        print(f"    {plans}: {row['reason']}", file=file)
                    else:
                        energy = row["step_energy_j"]
                        joules = "energy unavailable" if energy is None else f"{energy:.9g} J"
                        floor = row["physical_floor"]["seconds"]
                        print(f"    {plans}: feasible {row['feasible']}, {row['step_seconds']:.9g} s, "
                              f"{joules}, floor {floor:.9g} s", file=file)
        for name, decision in mapping.get("decisions", {}).items():
            if decision["decision"] == "searched" and not show_search:
                continue
            unit = ", ".join(decision.get("units", ()))
            detail = ", ".join(f"{'chip' if field == 'rank' else field} {decision[field]}" for field in
                               ("rank", "pool", "array", "dataflow", "tile", "loop_order", "fusion") if field in decision)
            suffix = f" ({detail})" if detail else ""
            print(f"    {name} {decision['decision']} on {unit}{suffix}", file=file)
            if move := decision.get("rank_execution"):
                shards = ", ".join(f"{shard['source']} to {shard['destination']}" for shard in move["executed_shards"])
                print(f"      Executed shards {shards} | {move['wire_bytes']:,g} B on wire", file=file)
        gemv = mapping.get("projection_gemv_activity")
        if gemv:
            print(f"  Projection GEMV array utilization  {gemv['installed_utilization']:.2%} installed, "
                  f"{gemv['occupied_bank_utilization']:.2%} occupied banks "
                  f"({gemv['column_tiled_kernels']:,} column tiled, "
                  f"{gemv['single_wave_kernels']:,}/{gemv['kernels']:,} single wave)", file=file)
        for message in mapping.get("fallback_messages", ()):
            print(f"    {message}", file=file)
    for stage in constraints.get("stage_constraints", []):
        if stage["constraints"].get("mapping"):
            decisions = stage["constraints"]["mapping"].get("decisions", {})
            ranks = f" | ranks {', '.join(map(str, stage['rank_ids']))}" if any(
                "rank_execution" in row for row in decisions.values()) else ""
            print(f"  Pipeline stage {stage['stage']}{ranks}", file=file)
            _print_mapper_constraints(stage["constraints"], show_search=show_search, file=file)


def _print_dram_constraints(constraints):
    for name, timing in constraints.get("dram_timing", {}).items():
        _print_dram_timing(name, timing)
    for stage in constraints.get("stage_constraints", []):
        if stage["constraints"].get("dram_timing"):
            print(f"  Pipeline stage {stage['stage']}")
            _print_dram_constraints(stage["constraints"])


def _print_cache_constraints(constraints, *, file=None):
    if constraints.get("hardware_cache"):
        from vlsr.cache_traffic import cache_lines

        for line in cache_lines(constraints["hardware_cache"]):
            print(line, file=file)
    for stage in constraints.get("stage_constraints", []):
        if stage["constraints"].get("hardware_cache"):
            print(f"  Pipeline stage {stage['stage']}", file=file)
            _print_cache_constraints(stage["constraints"], file=file)


def _print_floor_constraints(constraints, *, file=None, mapped_seconds=None, roles=None):
    def rate(value):
        return "unstated" if value is None else f"{value / 1e9:.9g} GB/s"

    def label(resource):
        if resource.startswith("intake:"):
            return _public_label(resource.replace("intake:", "compute:", 1), {}, roles) + " intake"
        return _public_label(resource, {}, roles)

    def show(floor, context=""):
        for branch, result in floor.get("branches", {}).items():
            show(result, f" ({_friendly_name(branch)})")
        if "seconds" not in floor:
            return
        seconds = floor["seconds"]
        evaluated = floor.get("evaluated_seconds", mapped_seconds if not context else None)
        if evaluated is not None:
            print(f"    Mapped call{context}    {evaluated:.9g} s", file=file)
        lacks = f"      Physical floor{context} lacks: {', '.join(floor['missing'])}" if floor.get("missing") else None
        if seconds is None:
            print(f"    Physical floor{context} unavailable. {floor.get('reason', 'No applicable rate ceiling.')}",
                  file=file)
            if lacks:
                print(lacks, file=file)
            return
        key = floor["limiting_resource"]
        term = floor["resources"].get(key)
        bind = f"{label(term['resource'])}, {_friendly_name(term['direction'])}" if term else ""
        tied = [floor["resources"][other] for other in floor.get("tied_resources", ()) if other in floor["resources"]]
        if bind and tied:
            bind += "; tied with " + ", ".join(f"{label(row['resource'])} {_friendly_name(row['direction'])}"
                                               for row in tied)
        bind = f" ({bind})" if bind else ""
        time_unit = floor.get("time_unit", "call")
        calls = f", {floor['calls_in_branch']} calls" if "calls_in_branch" in floor else ""
        print(f"    Physical floor{context} {seconds:.9g} s per {time_unit}{bind}{calls}", file=file)
        if lacks:
            print(lacks, file=file)
        for path in floor.get("weight_delivery", ()):
            placed = "rate_scope" in path
            def format_rate(value):
                return f"{_bandwidth(value)} GB/s" if placed and value is not None else rate(value)
            scope = "optimistic floor ceiling" if placed else "effective ceiling"
            limiting = path.get("limiting_resource")
            effective = (f"{format_rate(path['effective_bytes_per_s'])} ({label(limiting)})" if limiting
                         else "unavailable")
            print(f"      {path['home']} {path['format']} weight delivery  "
                  f"installed {format_rate(path['installed_supply_bytes_per_s'])}, "
                  f"logic intake {format_rate(path['logic_intake_bytes_per_s'])}, "
                  f"{scope} {effective}", file=file)

    if "physical_floor" in constraints:
        show(constraints["physical_floor"])
    else:
        for stage in constraints.get("stage_constraints", ()):
            if "physical_floor" in stage["constraints"]:
                show(stage["constraints"]["physical_floor"], f" (pipeline stage {stage['stage']})")


def _floorplan_command(args, reply=None):
    from vlsr.design import _hardware_config, _read_design, _read_mapping
    from vlsr.fabric import FORMAT, compile_fabric
    from vlsr.floorplan_def import import_floorplan
    from vlsr.floorplan_export import derived_floorplan_reference, generate_floorplan, write_svg, write_yaml

    if not args.config or not args.write_floorplan or args.list or args.catalog or args.show or args.mapper_option:
        raise ValueError("floorplan export needs a design CONFIG and --write-floorplan FILE")
    data, root = _read_design(args.config)
    if "pools" in data:
        raise ValueError("--write-floorplan and --floorplan-from require a standalone design CONFIG with hardware; "
                         "use vlsr design GRAPH --inspect for validated pool placements")
    raw = _hardware_config(data, root)
    if raw["format"] != FORMAT:
        raise ValueError("floorplan export requires vlsr.fabric/1 hardware")
    if args.floorplan_from:
        if not args.lef or not args.blocks or args.phy_depths:
            raise ValueError("--floorplan-from needs --lef and --blocks")
        plan = import_floorplan(args.floorplan_from, args.lef, args.blocks)
        fabric = compile_fabric({**raw, "floorplan": plan}).meta["fabric"]
        derived = derived_floorplan_reference(raw)
    else:
        if args.lef or args.blocks:
            raise ValueError("--lef and --blocks require --floorplan-from")
        depths = _read_mapping(Path(args.phy_depths)) if args.phy_depths else {}
        plan, fabric, derived = generate_floorplan(raw, depths)
    write_yaml(args.write_floorplan, plan)
    if args.floorplan_svg:
        write_svg(args.floorplan_svg, [("", fabric)])
    print("  Derived controller distances")
    if "unavailable" in derived:
        print(f"    Unavailable ({derived['unavailable']})")
    for host, route in derived["controller_routes"].items():
        print(f"    {host} {route['route_length_mm']:.1f} mm")
    for name, tier in derived["memory"].items():
        if tier.get("phy"):
            print(f"    {name} attachment {tier['route_mm']:.1f} mm")
    _print_floorplan(fabric)
    if args.json_out or reply is not None:
        _give_design(args, reply, {"fabric": fabric, "derived": {
            "controller_routes": derived["controller_routes"], "memory": derived["memory"],
            **({"unavailable": derived["unavailable"]} if "unavailable" in derived else {})}})
    return 0


def _floorplan_svg_result(path, result):
    from vlsr.floorplan_export import write_svg

    if result.get("kind") == "serving_graph":
        pools = result.get("pools", result.get("hardware", {}).get("pools", {}))
        fabrics = [(f"{name} · ", row["fabric"]) for name, row in pools.items()]
    else:
        fabrics = [("", result.get("fabric") or result["hardware"])]
    if not any(fabric.get("floorplan") for _, fabric in fabrics):
        raise ValueError("--floorplan-svg needs a supplied hardware.floorplan")
    write_svg(path, fabrics)


def _refuse_chip_spec(config: str) -> None:
    from vlsr.api import _is_chip_spec, _read

    data, _ = _read(config)
    if data and _is_chip_spec(data):
        raise ValueError(f"{config}: this is a chip spec, not a design; run it as: vlsr run MODEL {config}, or vlsr "
                         f"roofline MODEL {config}")


def _print_answer_first(result: Mapping[str, Any]) -> None:
    """The answer on the first line. The assumptions that follow can take a thousand."""
    found = result["results"]
    if found.get("feasible") is not True or found.get("tokens_per_s") is None:
        return
    parts = [f"{_format_quantity(found['tokens_per_s'])} tokens/s"]
    if found.get("tokens_per_j"):
        parts.append(f"{1 / found['tokens_per_j']:.3g} J/token")
    if found.get("power_w"):
        parts.append(f"{found['power_w']:.4g} W a chip")
    print("Answer: " + " | ".join(parts) + ". Every assumption and the full report follow; `vlsr roofline MODEL CHIP` prints one screen.")


def _cmd_design(a: argparse.Namespace, reply: Optional[_Reply] = None) -> int:
    from vlsr.design import _rate_paths, evaluate_config, inspect_config, reference_catalog, system_paths
    from vlsr.process_nodes import ProcessCapabilityError

    if a.quick_look:
        incompatible = [
            "--" + name.replace("_", "-")
            for name in ("write_floorplan", "floorplan_from", "lef", "blocks", "phy_depths", "floorplan_svg",
                         "list", "catalog", "show", "inspect", "mapper_option", "marginal", "detail",
                         "memory_table")
            if getattr(a, name)
        ]
        if incompatible:
            raise ValueError(f"--quick-look cannot be used with {', '.join(incompatible)}")
    if a.write_floorplan or a.floorplan_from or a.lef or a.blocks or a.phy_depths:
        return _floorplan_command(a, reply)
    if a.offline:
        # Worker processes inherit the same switch.
        os.environ["HF_HUB_OFFLINE"] = "1"
    if a.list or a.catalog:
        catalog = reference_catalog()
        _give_design(a, reply, catalog)
        _print_reference_classes(catalog)
        if a.catalog:
            _print_catalog(catalog)
        return 0
    if a.show:
        path = system_paths().get(a.show) or _rate_paths().get(a.show)
        if path is None:        # _message() adds the closest names
            raise ValueError(f"unknown system {a.show!r}. See vlsr design --list.")
        text = path.read_text()
        print(text, end="")
        if reply is not None:
            reply.give({"kind": "configuration", "system": a.show, "yaml": text})
        return 0
    if a.config is None:
        raise ValueError("give a YAML config, or use --list, --show or --catalog")
    from vlsr import bundled

    if not a.config.strip():
        raise ValueError("the design is empty: give a YAML path")
    a.config = bundled.design(a.config)
    _refuse_chip_spec(a.config)
    if a.memory_table:
        incompatible = ["--" + name.replace("_", "-") for name in ("marginal", "mapper_option", "detail", "floorplan_svg")
                        if getattr(a, name)]
        if incompatible:
            raise ValueError(f"--memory-table cannot be used with {', '.join(incompatible)}")
        from vlsr.derivations.memory_table import config_tables, format_table

        tables = config_tables(a.config, label=a.config)
        _give_design(a, reply, {"kind": "memory_tables", "tables": tables})
        for table in tables:
            print("\n".join(format_table(table)))
        return 0
    if a.quick_look:
        from vlsr.design import _read_mapping
        from vlsr.process_quicklook import print_quick_look, quick_look

        data = _read_mapping(Path(a.config))
        if set(data) != {"process_quick_look"}:
            raise ValueError("expected a process_quick_look mapping")
        result = quick_look(data["process_quick_look"])
        fits = result["lane"]["within_lane_budget"]
        _give_design(a, reply, result, None if fits else _refusal(["the lane exceeds its rate budget"]))
        print_quick_look(result)
        return 0 if fits else 2
    overrides = None
    if a.mapper_option:
        from vlsr.evaluate import _coerce

        overrides = {k: _coerce(v) for k, v in _kv(a.mapper_option, "mapper-option").items()}
    if a.inspect and a.marginal:
        raise ValueError("--marginal requires a workload evaluation")
    if a.inspect and overrides:
        raise ValueError("--mapper-option applies to an evaluation, not --inspect")
    try:
        if a.inspect:
            from vlsr.default_assumptions import inspect_defaults

            result = inspect_defaults(lambda: inspect_config(a.config))
        else:
            result = evaluate_config(a.config, detail=a.detail, mapper_options=overrides, marginal=a.marginal)
    except ProcessCapabilityError as error:
        _give_design(a, reply, {"status": "unavailable", "field": error.field, "reason": error.reason})
        raise
    if a.floorplan_svg:
        _floorplan_svg_result(a.floorplan_svg, result)
    _give_design(a, reply, result, None if a.inspect else _design_status(result))
    if reply is not None:
        return EXIT_OK
    if a.inspect:
        _print_inspection(result)
        _print_scenario_defaults(result)
    elif result["kind"] == "partial":
        print("Partial design evaluation | feasibility unverified")
        print("  Throughput unavailable | Step time, energy and power unavailable")
        constraints = result["constraints"]
        _print_memory_completion(constraints)
        if constraints.get("unpublished_staging_reservations"):
            print("  Physical residency unverified because staging reservations are unavailable")
        for name, amount in constraints["resident_bytes"].items():
            qualifier = "known " if constraints.get("unpublished_staging_reservations") else ""
            print(f"  {name} {qualifier}resident storage {amount:g} B")
        for gather in constraints["indexed_gathers"]:
            print(f"  {gather['reason']}")
            _print_memory_completion({"memory_completion": gather}, show_status=False)
        for name, fields in constraints["unpriced_operations"].items():
            print(f"  {name} requires unavailable service: " + ", ".join(fields))
        _print_unchecked_constraints(constraints)
        _print_dynamic_energy(result["results"])
        _print_power_coverage(constraints)
        _print_rate_limits(result["hardware"])
        _print_service_latency(result)
        _print_cost(result.get("cost_proxy"))
        _print_cost_missing(result)
    elif result["kind"] == "serving_graph":
        _print_serving_result(result, detail=a.detail)
    else:
        _print_answer_first(result)
        _print_design_result(result)
    if "marginal_value" in result:
        from vlsr.marginal_console import format_marginal

        print(format_marginal(result["marginal_value"]))
    for group, values in ({} if a.inspect else result["option_overrides"]).items():
        settings = ", ".join(f"{key}={value}" for key, value in values.items())
        print(f"  Command-line options  {group}: {settings} (not in the configuration file)")
    return 0 if a.inspect or result["results"]["feasible"] is not False else 2


@contextlib.contextmanager
def _environment(**values: str):
    """Environment variables for the duration of a block."""
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _first_answer(argv: Sequence[str], reply: Optional[_Reply] = None) -> int:
    """vlsr run MODEL.json CHIP.yaml [--batch ..] [--context ..] [--out dir] [--exact] [--no-run] [--json]"""
    ap = _Parser(prog="vlsr run", description=(
        "First answer for a model on a chip spec: anchors on the full simulator (cached by spec hash), the batch x "
        "context grid filled by per-op re-timing, a design card, JSON and a regime map."))
    ap.add_argument("model", help="model config.json (Hugging Face format) or bundled model name (such as qwen3_8b)")
    ap.add_argument("chip", help="chip spec YAML (see examples/chips)")
    ap.add_argument("--batch", type=_positive_ints, default=None,
                    help="comma list of batch sizes for the card (default 1,16)")
    ap.add_argument("--context", type=_positive_ints, default=None,
                    help="comma list of context lengths for the card (default 8192)")
    ap.add_argument("--out", default=None, help="output directory (default results/<chip>_<model>)")
    ap.add_argument("--exact", action="store_true", help="run the full simulator at every requested point instead")
    ap.add_argument("--no-json", action="store_true", help="write no result files unless --out names a directory")
    ap.add_argument("--no-run", action="store_true", help="use cached anchors only; fail if one is missing")
    ap.add_argument("--no-cache", action="store_true",
                    help="run every anchor afresh and store none (same as VLSR_NO_CACHE=1)")
    ap.add_argument("--json", action="store_true",
                    help="print one JSON object on stdout and write no file unless --out or --json-out names a place. "
                         "Exit codes: 0 ok, 2 invalid input, 3 physically infeasible")
    ap.add_argument("--json-out", default=None, help="with --json: also write the card (--exact: the points) here")
    a = ap.parse_args(list(argv))
    from vlsr import bundled
    from vlsr.firstanswer import run_cli
    from vlsr.rack import cache_disabled

    no_cache = a.no_cache or cache_disabled()
    if no_cache and a.no_run:
        ap.error("--no-run reads stored anchors, which --no-cache (or VLSR_NO_CACHE) leaves out")
    if a.json_out and reply is None:
        ap.error("--json-out needs --json")
    a.chip = bundled.chip(a.chip)
    cli_input.check_chip_spec(a.chip, a.model)
    a.model = cli_input.check_local_model(bundled.model(a.model), "vlsr run MODEL CHIP")
    ints = lambda v: tuple(int(x) for x in v.split(",")) if v else None
    with tempfile.TemporaryDirectory(prefix="vlsr-run-") as scratch:
        kept = a.out is not None or (reply is None and not a.no_json)
        out = a.out or (None if kept else str(Path(scratch) / "out"))
        with _environment(VLSR_CACHE=str(Path(scratch) / "anchors")) if no_cache else contextlib.nullcontext():
            code = run_cli(bundled.model(a.model), bundled.chip(a.chip), ints(a.batch), ints(a.context), out, a.exact,
                           None, a.no_run, **({} if kept or reply is not None else {"announce": False}))
        if reply is None or code:
            return code
        document = json.loads((Path(out) / ("exact.json" if a.exact else "card.json")).read_text())
    if a.json_out:
        _write_json(Path(a.json_out), document)
    points = document if a.exact else document["points"]
    refused = [row.get("error") or "infeasible" if a.exact else row["infeasible"] for row in points
               if (not row.get("feasible") if a.exact else row.get("infeasible"))]
    status = _refusal(refused) if points and len(refused) == len(points) else None
    if status and any(row.get("unverified") for row in points):
        status = {**_ANSWERED, "status": "unverified"}
    reply.give({"kind": "vlsr.first_answer/1", **({"points": points} if a.exact else document)}, status)
    return code


# ---------------------------------------------------------------- vlsr batch

BATCH_WORKERS = 8               # default ceiling: each worker holds a whole evaluator in memory
BATCH_TIMEOUT_S = 900.0
_BATCH_START_S = 120.0          # a worker that has not finished importing by then is not going to
_BATCH_HELP = """\
Read one JSON object per line and print one JSON line per request as soon as it is answered (so not in input order:
"index" is the request's position from 0, "id" is echoed). The workers stay warm between requests, and a pipe held open
is answered request by request. A request is either

  {"id": "a", "model": MODEL, "chip": CHIP, "batch": 1, "context": 4096, "phase": "decode"}
      one point, as vlsr.run(...): CHIP is a chip spec, design or hardware YAML, a preset name, or the mapping itself;
      "precision" and "process" are optional too
  {"id": "b", "config": DESIGN}
      a design YAML path or the mapping itself, as vlsr design; "mapper_options" is optional

Relative paths start at the working directory (files named inside a YAML, at that YAML's own). Each line has "status"
(ok, unverified, infeasible, error, timeout or crashed), "exit_code" (0, 2 or 3 as with --json; 1 for a timeout, a crash
or an unexpected failure), "refusal_reason", "elapsed_s" and, when there is one, "result".

The command exits 0 when every request got an answer, feasible or not (an empty input has none to answer, and says so
on stderr), and 2 when any could not be answered.
SIGINT and SIGTERM stop the workers and whatever they started."""


def _headline(results: Dict[str, Any]) -> Dict[str, Any]:
    """The metrics of a result document, without its evidence records."""
    kept = ("energy_by_component", "time_by_component", "infeasibility_reasons", "unverified_reasons")
    return {key: value for key, value in results.items() if key in kept or not isinstance(value, (dict, list, tuple))}


def _evaluate_request(request: Dict[str, Any], full: bool) -> Dict[str, Any]:
    """Evaluate one batch request: its status and result."""
    request = {key: value for key, value in request.items() if key != "id"}
    design = "config" in request
    known = ({"config", "mapper_options"} if design else
             {"model", "chip", "batch", "context", "phase", "precision", "process"})
    if unknown := sorted(set(request) - known):
        raise ValueError(f"unknown field(s) {', '.join(unknown)}; this request takes {', '.join(sorted(known))}")
    if design:
        from vlsr import bundled
        from vlsr.design import evaluate_config

        config = request.pop("config")
        if not isinstance(config, (str, dict)):
            raise ValueError("config must be a YAML path or a mapping")
        result = evaluate_config(bundled.design(config), **request)
        return {**_design_status(result), "result": _design_document(result) if full else
                {"kind": result["kind"], **_headline(result["results"])}}
    if missing := [key for key in ("model", "chip") if key not in request]:
        raise ValueError(f"missing {' and '.join(missing)}: give model and chip, or config")
    from vlsr import api, bundled

    model, chip = request.pop("model"), request.pop("chip")
    if not isinstance(model, str) or not isinstance(chip, (str, dict)):
        raise ValueError("model must be a string, and chip a string or a mapping")
    if isinstance(chip, str):
        chip = bundled.chip(chip)
        cli_input.check_chip(chip)
    card = api.run(cli_input.check_model(bundled.model(model)), chip, **request)
    results = card.result.get("results", card.result)
    if card.feasible:
        status = _ANSWERED
    elif results and (results.get("feasible", True) is None or results.get("unverified")):
        status = {**_ANSWERED, "status": "unverified"}
    else:
        status = _refusal([card.infeasible])
    return {**status, "result": card.to_dict(result=full)}


def _batch_worker(channel: Any, full: bool) -> None:
    """A worker process: answers (index, request) messages with finished output lines until its channel closes."""
    import multiprocessing
    import signal
    import threading

    grouped = hasattr(os, "setsid")
    if grouped:
        os.setsid()         # its own process group: stopping it also stops the tools it runs
    os.dup2(2, 1)           # stdout belongs to the parent's result lines

    def follow_parent():    # a parent killed outright leaves no work running
        multiprocessing.parent_process().join()
        if grouped:
            os.killpg(0, signal.SIGKILL)
        os._exit(EXIT_FAILED)

    threading.Thread(target=follow_parent, daemon=True).start()
    from vlsr import api, design  # noqa: F401  (imported before the first request's clock starts)
    from vlsr.process_tuning import relax_garbage_collector

    relax_garbage_collector()

    channel.send(None)
    while True:
        try:
            index, request = channel.recv()
        except EOFError:
            return
        start = time.monotonic()
        try:
            answer = _evaluate_request(request, full)
            line = _batch_line(index, request, answer, start)
        except Exception as error:
            if not isinstance(error, _INPUT_ERRORS):
                _report_bug("batch", error)
            line = _batch_line(index, request, _failure(error), start)
        channel.send(line)


def _batch_line(index: int, request: Any, answer: Dict[str, Any], start: float) -> tuple:
    """(exit code, output line) of one answer."""
    name = request.get("id") if isinstance(request, dict) else None
    return answer["exit_code"], _strict_json({"index": index, "id": name, **{
        key: answer[key] for key in ("status", "exit_code", "refusal_reason")},
        "elapsed_s": round(time.monotonic() - start, 3),
        **{key: answer[key] for key in ("error", "result") if key in answer}})


class _Stopped(BaseException):
    """A signal, or a reader that went away, ends the batch."""

    def __init__(self, code: int):
        self.code = code


class _WorkerPool:
    """Warm worker processes, one request at a time each. A worker that times out or dies is not used again."""

    def __init__(self, timeout: float, full: bool):
        import multiprocessing
        import threading

        self.timeout, self.full = timeout, full
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._live: Dict[Any, Any] = {}     # process -> its channel
        self._idle: List[Any] = []          # the most recently used last: the warmest answers the next request
        self._closed = False

    def _take(self) -> Any:
        """An idle worker, else a new one that has finished importing."""
        with self._lock:
            if self._closed:
                raise _Stopped(EXIT_FAILED)
            while self._idle:
                process = self._idle.pop()
                if process.is_alive():
                    return process
                self._live.pop(process).close()
            channel, far = self._context.Pipe()
            process = self._context.Process(target=_batch_worker, args=(far, self.full))
            process.start()
            far.close()
            self._live[process] = channel
        self._receive(process, _BATCH_START_S)
        return process

    def _receive(self, process: Any, seconds: float) -> Any:
        """The worker's next message. TimeoutError or EOFError, with the worker stopped, when there is none."""
        channel = self._live[process]
        try:
            if channel.poll(seconds):
                return channel.recv()
            raise TimeoutError
        except (TimeoutError, OSError, EOFError) as error:
            with self._lock:
                if self._closed:
                    raise _Stopped(EXIT_FAILED) from None
                self._stop(process)
            raise error if isinstance(error, TimeoutError) else EOFError from None

    def _stop(self, process: Any) -> None:
        import signal

        if process.pid and hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError, PermissionError):      # not yet a group of its own
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()
        process.join()
        self._live.pop(process).close()

    def answer(self, index: int, request: Any) -> tuple:
        start = time.monotonic()
        lost = {"exit_code": EXIT_FAILED}
        try:
            process = self._take()
        except (TimeoutError, EOFError):
            return _batch_line(index, request, {**lost, "status": "crashed", "refusal_reason":
                                                "the worker process did not start (see stderr)"}, start)
        start = time.monotonic()
        try:
            with contextlib.suppress(BrokenPipeError):      # died just now: _receive reports it
                self._live[process].send((index, request))
            line = self._receive(process, self.timeout)
        except TimeoutError:
            return _batch_line(index, request, {**lost, "status": "timeout", "refusal_reason":
                                                f"no answer within {self.timeout:g} s"}, start)
        except EOFError:
            return _batch_line(index, request, {**lost, "status": "crashed", "refusal_reason":
                                                f"the worker process ended unexpectedly (exit code {process.exitcode})"},
                               start)
        with self._lock:
            self._idle.append(process)
        return line

    def close(self, *, now: bool) -> None:
        """Stop every worker: at once, or after idle ones have had a moment to exit by themselves."""
        with self._lock:
            self._closed = True
            if not now:
                for process in self._idle:
                    self._live[process].close()
                deadline = time.monotonic() + 5
                for process in self._idle:
                    process.join(max(0.0, deadline - time.monotonic()))
                    if not process.is_alive():
                        self._live.pop(process)
            for process in list(self._live):
                self._stop(process)


def _cmd_batch(a: argparse.Namespace) -> int:
    import signal
    import threading

    if a.input != "-":
        source = open(a.input, "rb")        # bytes: a line that is not UTF-8 is refused alone, as json.loads finds it
    else:
        try:        # a reader of its own: a thread waiting on sys.stdin itself would abort the interpreter's shutdown
            source = open(sys.stdin.fileno(), "rb", closefd=False)
            if sys.stdin.isatty():
                print("vlsr batch: reading one JSON request per line from the terminal (Ctrl+D ends)", file=sys.stderr)
        except (OSError, ValueError):       # not a real file
            source = sys.stdin
    answered = 0
    requests = enumerate(line for line in source if line.strip())
    reading, writing = threading.Lock(), threading.Lock()
    pool = _WorkerPool(a.timeout, a.full)
    unanswered: List[int] = []
    broken: List[BaseException] = []

    def serve():
        nonlocal answered
        try:
            while not broken:
                with reading:
                    index, text = next(requests, (None, None))
                if text is None:
                    return
                start = time.monotonic()
                try:
                    request = json.loads(text.decode("utf-8-sig") if isinstance(text, bytes) else text)
                    if not isinstance(request, dict):
                        raise ValueError("a request must be a JSON object")
                except (ValueError, RecursionError) as error:
                    reason = f"not a JSON request: {error}" if type(error) is not ValueError else str(error)
                    code, line = _batch_line(index, None, _failure(ValueError(reason)), start)
                else:
                    code, line = pool.answer(index, request)
                with writing:
                    sys.stdout.write(line + "\n")
                    sys.stdout.flush()
                    answered += 1
                    if code not in (EXIT_OK, EXIT_INFEASIBLE):
                        unanswered.append(index)
        except BaseException as error:
            broken.append(error)

    def stop(signum, frame):
        for name in handled:
            signal.signal(name, signal.SIG_IGN)
        raise _Stopped(128 + signum)

    handled = {}
    finished = False
    try:
        if threading.current_thread() is threading.main_thread():
            for name in (signal.SIGINT, signal.SIGTERM):
                handled[name] = signal.getsignal(name)
                signal.signal(name, stop)
        workers = a.workers or max(1, min(BATCH_WORKERS, (os.cpu_count() or 2) - 1))
        threads = [threading.Thread(target=serve, daemon=True) for _ in range(workers)]
        for thread in threads:
            thread.start()
        while not broken and any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(0.05)
        if broken:
            raise broken[0]
        finished = True
        if not answered:
            print("vlsr batch: no requests: the input is empty", file=sys.stderr)
        return EXIT_INVALID if unanswered else EXIT_OK
    except BrokenPipeError:         # the reader of our output has gone
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_FAILED
    except _Stopped as stopped:
        print("vlsr batch: stopped", file=sys.stderr)
        return stopped.code
    finally:
        for name in handled:        # the last steps are quick, and must not be cut short
            signal.signal(name, signal.SIG_IGN)
        pool.close(now=not finished)
        for name, handler in handled.items():
            signal.signal(name, handler)


# ---------------------------------------------------------------- entry point

# Commands whose answer comes from the engine. Where AccelForge is missing each says who planned it; roofline, bundle, circuit and design say so in their own report.
_ENGINE_ANSWERS = ("run", "roofline", "bundle", "compare", "circuit", "follow", "rack", "layer", "memory", "traffic", "sweep", "pareto", "design")
_SAY_IT_THEMSELVES = ("roofline", "bundle", "circuit", "design")


@contextlib.contextmanager
def _still_working(command: str, first: float = 10.0, every: float = 60.0):
    """A line on the terminal after ten seconds and then every minute, for a command that prints nothing until it has its answer. Nothing where stderr is a file or a pipe.
    By a timer signal and one plain write: a thread would be alive while the engine forks its workers, and could hold the lock of stderr then."""
    import signal
    import threading
    import time

    if command not in _ENGINE_ANSWERS or not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread() or not sys.stderr.isatty():
        yield
        return
    begun = time.monotonic()

    def say(*_):
        seconds = time.monotonic() - begun
        so_far = f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.0f} min"
        with contextlib.suppress(OSError):
            os.write(2, f"vlsr {command}: still working, {so_far} so far\n".encode())

    before = signal.signal(signal.SIGALRM, say)
    signal.setitimer(signal.ITIMER_REAL, first, every)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def _who_planned(argv: Sequence[str], as_json: bool) -> Optional[str]:
    command = next((word for word in argv if not word.startswith("-")), None)
    if command not in _ENGINE_ANSWERS or not as_json and command in _SAY_IT_THEMSELVES or "--help" in argv or "-h" in argv:
        return None
    from vlsr.design import missing_mapper_note
    return missing_mapper_note()


def _json_main(argv: Sequence[str]) -> int:
    """Run a command and print its answer, or why there is none, as one JSON object."""
    reply, printed = _Reply(), io.StringIO()
    command = next((word for word in argv if not word.startswith("-")), None)
    try:
        with contextlib.redirect_stdout(printed):       # the text report, and anything a library prints
            code = _dispatch(argv, reply)
        if code and reply.status is None:       # refused in words
            text = printed.getvalue().strip() or f"the command stopped with exit code {code} (see stderr)"
            reply.status = {"status": "error", "exit_code": code, "refusal_reason": text}
    except SystemExit as stop:
        if stop.code in (None, 0):      # --help
            print(printed.getvalue(), end="")
            raise
        message = getattr(stop, "message", None) or str(stop.__context__ or "")
        if not message:
            message = stop.args[0] if stop.args and isinstance(stop.args[0], str) else "invalid command line (see stderr)"
        reply.status = {"status": "error", "exit_code": EXIT_INVALID, "refusal_reason": message,
                        "error": {"type": "UsageError", "message": message}}
    except Exception as error:
        _report_bug(command, error)
        reply.status = _failure(error)
    status = reply.status or _ANSWERED
    # First, so that a reader finds them at the top, and again, so that no field of the document hides them.
    planner = {"mapper_warning": note} if reply.document and (note := _who_planned(argv, True)) else {}
    print(_strict_json({"command": command, **status, **planner, **reply.document, "command": command, **status}, indent=1))
    return status["exit_code"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    from vlsr.process_tuning import relax_garbage_collector

    relax_garbage_collector()
    av = _own_words(sys.argv[1:] if argv is None else argv)
    if not av:
        print(_START, file=sys.stderr)
        return EXIT_INVALID
    # argparse takes any unambiguous prefix of an option, so --js is --json too where no --json-out competes. A command
    # without --json refuses it, and that refusal is a JSON object too.
    prefix = len(av) > 1 and av[0] in ("run", "design", "rack", "roofline", "bundle", "compare", "circuit", "follow", "layer", "memory", "traffic", "sweep", "doctor")
    as_json = "--json" in av or (prefix and any(len(word) > 2 and "--json".startswith(word) for word in av[1:]))
    try:
        with _still_working(av[0] if av else ""):
            code = _json_main(av) if as_json else _dispatch(av)
        if not as_json and code == 0 and (note := _who_planned(av, False)):
            print(f"\n{note}")
        if av[:1] and av[0] in ("run", "rack", "roofline", "compare") and code == 0:
            _say_what_is_ideal(av[1:])
        sys.stdout.flush()
        return code
    except BrokenPipeError:         # the reader of our output has gone (vlsr ... | head)
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_FAILED
    except KeyboardInterrupt:
        print(f"vlsr {av[0]}: interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        _report_bug(av[0], error)
        return EXIT_FAILED


def _track_record(chip: str, phase: str) -> Optional[str]:
    """What is on record of past answers for a published chip in this phase, or that nothing is."""
    from vlsr.api import preset_names

    if chip not in preset_names() or chip.startswith("fabric_"):
        return None
    rows = json.loads((Path(__file__).resolve().parent / "track_record.json").read_text(encoding="utf-8"))["chips"].get(chip, [])
    kinds = {"train": ("train_fwd", "train_bwd")}.get(phase, (phase,))
    said = [f"{r['found']} ({r['record']})" for r in rows if r["phase"] in kinds]
    if said:
        return f"vlsr: past answers for {chip}, {phase}: {'; '.join(said)}."
    other = sorted({r["phase"] for r in rows})
    return f"vlsr: no answer for {chip} in {phase} has been compared with a measurement" + (f"; there are comparisons for {', '.join(other)}" if other else "") + "."


def _phase_of(words: Sequence[str]) -> str:
    for i, word in enumerate(words):
        if word == "--phase" and i + 1 < len(words):
            return words[i + 1]
        if word.startswith("--phase="):
            return word.split("=", 1)[1]
    return "decode"


def _say_what_is_ideal(words: Sequence[str]) -> None:
    """One line on stderr for each chip: a chip file's corrections left out, or a published chip's record against measurements. A report on stdout stays as it is."""
    from vlsr import accuracy, api, bundled

    for word in words:
        if word.startswith("-"):
            continue
        with contextlib.suppress(Exception):
            if record := _track_record(word, _phase_of(words)):
                print(record, file=sys.stderr)
                continue
            spec, _ = api._read(bundled.chip(word))
            if spec and api._is_chip_spec(spec) and str(spec["base"]).startswith("design:") and (left := accuracy.ideal(spec)):
                print(f"vlsr: {spec['chip']} is priced with ideal hardware in {len(left)} place{'s' * (len(left) > 1)} the engine can correct: {', '.join(left)}. "
                      f"`accuracy: corrected` in its file turns {'them' if len(left) > 1 else 'it'} on; docs/IDEAL.md gives their size.", file=sys.stderr)


# A step has one name in vlsr follow, vlsr.study and the app, and another in the engine. Either is taken everywhere.
_STEPS = {"generating": "decode", "generate": "decode", "prompt": "prefill", "forward": "train_fwd", "backward": "train_bwd", "training": "train"}


def _own_words(av: Sequence[str]) -> List[str]:
    """``--phase`` in the words of the command that is asked."""
    if av[:1] in (["follow"], ["traffic"], ["memory"]):
        names = {engine: said for said, engine in _STEPS.items() if said != "generate"} if av[0] == "follow" else {}
    else:
        names = _STEPS
    out = list(av)
    for i, word in enumerate(out):
        if word == "--phase" and i + 1 < len(out):
            out[i + 1] = names.get(out[i + 1], out[i + 1])
        elif word.startswith("--phase="):
            out[i] = "--phase=" + names.get(word[8:], word[8:])
    return out


_START = """vlsr: say what to do. To begin:
  vlsr ui                                              the app
  vlsr circuit                                         what each block of a chip is worth on a real model
  vlsr roofline qwen3_8b nvidia_h100_sxm --batch 16    one step: its speed, and what limits it
  vlsr rack qwen3_8b nvidia_h100_sxm --phase forward   a step on 1 to 72 chips; also backward, train, decode
  vlsr doctor                                          checks the install
Every command: vlsr --help"""


def _dispatch(av: List[str], reply: Optional[_Reply] = None) -> int:
    try:
        return _command(av, reply)
    except _Refused as stop:
        print(f"vlsr {av[0]}: error: {stop.message}", file=sys.stderr)
        raise


def _command(av: List[str], reply: Optional[_Reply] = None) -> int:
    def refused(error: BaseException) -> int:
        if isinstance(error, BrokenPipeError):
            raise error
        status = _failure(error)
        print(f"vlsr {av[0]}: error: {status['refusal_reason']}", file=sys.stderr)
        if reply is not None:
            reply.status = status
        # The text form of vlsr design keeps its historic 2 for an infeasible design.
        return EXIT_INVALID if av[0] == "design" else status["exit_code"]

    places = [word for word in av[1:] if word not in ("--json", "--no-cache", "--no-json")][:2]
    if av[:1] == ["run"] and len(places) == 2 and not any(word.startswith("-") for word in places):
        from vlsr.doctor import SetupError, preflight

        try:
            if "--exact" in av:      # without --exact the anchors may already be cached, and need no simulator
                from vlsr import bundled

                resolved_chip = bundled.chip(places[1])
                cli_input.check_chip_spec(resolved_chip, places[0])
                preflight(resolved_chip)
            return _first_answer(av[1:], reply)
        except (SetupError, *_INPUT_ERRORS) as e:
            return refused(e)
    if av[:1] == ["rack"]:
        from vlsr.doctor import SetupError

        try:
            return _cmd_rack(av[1:], reply)
        except (SetupError, *_INPUT_ERRORS) as e:
            return refused(e)
    parser = build_parser()
    commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction)).choices
    if av[:1] == ["run"] and places and not places[0].startswith("-"):
        commands["run"].error("give MODEL and CHIP first and the options after them, or use --hw HW --model MODEL")
    args, unknown = parser.parse_known_args(av)
    if unknown:         # refused by the command's own parser, which knows its options
        commands[args.command].error("unrecognized arguments: " + " ".join(unknown))
    try:
        if args.command in ("design", "run"):
            from vlsr.default_assumptions import replaying_defaults

            with replaying_defaults(bool(args.sensitivity)):
                return (_cmd_design if args.command == "design" else _cmd_run)(args, reply)
        if args.command == "roofline":
            from vlsr.doctor import SetupError

            try:
                return _cmd_roofline(args, reply)
            except SetupError as e:
                return refused(e)
        if args.command == "bundle":
            from vlsr.doctor import SetupError

            try:
                return _cmd_bundle(args, reply)
            except SetupError as e:
                return refused(e)
        if args.command == "compare":
            from vlsr.doctor import SetupError

            try:
                return _cmd_compare(args, reply)
            except SetupError as e:
                return refused(e)
        if args.command in ("circuit", "traffic"):
            from vlsr.doctor import SetupError

            try:
                return (_cmd_circuit if args.command == "circuit" else _cmd_traffic)(args, reply)
            except SetupError as e:
                return refused(e)
        if args.command == "layer":
            return _cmd_layer(args, reply)
        if args.command == "follow":
            return _cmd_follow(args, reply)
        if args.command == "memory":
            from vlsr.doctor import SetupError

            try:
                return _cmd_memory(args, reply)
            except SetupError as e:
                return refused(e)
        if args.command == "sweep":
            return _cmd_sweep(args, reply)
        if args.command == "pareto":
            return _cmd_pareto(args, reply)
        if args.command == "calibrate":
            return _cmd_calibrate(args, reply)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "doctor":
            return _cmd_doctor(args, reply)
        if args.command == "cache":
            return _cmd_cache(args, reply)
        if args.command == "ui":
            return _cmd_ui(args)
        if args.command == "mcp":
            return _cmd_mcp(args)
    except _INPUT_ERRORS as e:
        if (args.command == "design" and args.config and isinstance(e, FileNotFoundError)
                and (missing := cli_input.missing_design(args.config))):
            e = ValueError(missing)
        from vlsr.mapping_control import MappingControlError
        from vlsr.mappers.base import GatherMemoryCharacterizationError
        from vlsr.network_collectives import CollectiveFeasibilityError

        code = refused(e)
        completion = e.memory_completion if isinstance(e, GatherMemoryCharacterizationError) else None
        if completion is not None:
            from vlsr.unpublished import disclosure_lines

            # The error's own record first, with its local memory and collective sides, then each indexed
            # gather it lists, as the JSON reports both.
            for gather in (completion, *getattr(e, "gathers", ())):
                if "reason" in gather and gather["reason"] != str(e):
                    print(f"  {gather['reason']}", file=sys.stderr)
                _print_memory_completion({"memory_completion": gather}, file=sys.stderr)
                for line in disclosure_lines(gather.get("unpublished", {})):
                    print(f"    {line}", file=sys.stderr)
            for name, fields in getattr(e, "unpriced_operations", {}).items():
                print(f"  {name} requires unavailable service: " + ", ".join(fields), file=sys.stderr)
        if args.command == "design" and (args.json_out or reply is not None) and isinstance(
            e, (MappingControlError, CollectiveFeasibilityError, GatherMemoryCharacterizationError)
        ):
            schedule = ({"schedule": e.schedule}
                        if isinstance(e, CollectiveFeasibilityError) else {})
            try:
                _give_design(args, reply, {
                    "kind": "design_error",
                    **schedule,
                    "results": {"feasible": None, "constraints": {
                        "memory_completion": completion, "indexed_gathers": getattr(e, "gathers", []),
                        "unpriced_operations": getattr(e, "unpriced_operations", {}),
                    }}
                    if completion is not None else {"feasible": False},
                    "error": {"message": str(e)},
                })
            except OSError as output_error:
                print(f"vlsr design: error writing JSON: {output_error}", file=sys.stderr)
        return code
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
