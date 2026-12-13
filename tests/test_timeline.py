"""Timeline export: lanes rebuild the evaluator's own times and add none of their own."""

import json
import math
from pathlib import Path

import pytest

from noblewoods.pipeline_schedule import Visit, schedule_pipeline
from noblewoods.timeline import design_timeline, kernel_timeline, pipeline_timeline

ROOT = Path(__file__).resolve().parents[1]
OVERLAP = {"overlap": {"model": "kernel time = max(compute, each level, each link) (evaluator overlap option)"}}
SERIAL = {"overlap": {"model": "kernel time = compute + sum of transfers (fusion.overlap of 'attention')"}}


def _op(name, start, time, terms, models=OVERLAP, units=("mxu",), layer=0):
    return {"name": name, "kind": "gemm", "layer": layer, "units": list(units), "start_s": start, "time_s": time,
            "bound_by": max(terms, key=terms.get), "terms_s": terms, "models": models}


def test_overlapped_kernel_draws_terms_from_its_start_then_completion_then_crossing():
    # core = max(4, 6, 5) = 6; + completion 1; + crossing 2 = 9
    terms = {"compute:mxu": 4.0, "memory:hbm": 6.0, "link:hbm_attachment": 5.0, "memory_completion": 1.0,
             "clock crossing compute:mxu ↔ controller:hbm": 2.0}
    timeline = kernel_timeline({"step_time_s": 19.0, "ops": [_op("a", 10.0, 9.0, terms)]})
    op = timeline["operations"][0]
    assert op["composition"] == "rebuilt" and op["core_s"] == 6.0
    spans = {s["term"]: (s["start_s"], s["end_s"], s["role"]) for s in op["segments"]}
    assert spans["compute:mxu"] == (10.0, 14.0, "overlapped")
    assert spans["memory:hbm"] == (10.0, 16.0, "overlapped")
    assert spans["memory_completion"] == (16.0, 17.0, "causal_completion")
    assert spans["clock crossing compute:mxu ↔ controller:hbm"] == (17.0, 19.0, "added")
    # Hidden by overlap: 4 + 6 + 5 of service in a 6 s core.
    assert op["hidden_by_overlap_s"] == pytest.approx(9.0)
    assert timeline["critical_seconds_by_role"] == {"overlapped_core": 6.0, "causal_completion": 1.0, "added": 2.0}


def test_serial_kernel_runs_compute_then_streams_in_turn():
    terms = {"compute:mxu": 2.0, "compute:vpu": 1.0, "memory:hbm": 3.0, "memory:sram": 1.0,
             "link:hbm_attachment": 2.5, "clock crossing compute:mxu ↔ controller:sram": 0.5}
    op = kernel_timeline({"step_time_s": 8.0, "ops": [_op("b", 0.0, 7.5, terms, SERIAL, ("mxu", "vpu"))]})
    record = op["operations"][0]
    assert record["composition"] == "rebuilt_serial"
    spans = {s["term"]: (s["start_s"], s["end_s"]) for s in record["segments"]}
    assert spans["compute:mxu"] == (0.0, 2.0) and spans["compute:vpu"] == (2.0, 3.0)
    assert spans["memory:hbm"] == (3.0, 6.0) and spans["memory:sram"] == (6.0, 7.0)
    assert spans["link:hbm_attachment"] == (3.0, 5.5)
    assert spans["clock crossing compute:mxu ↔ controller:sram"] == (7.0, 7.5)
    assert record["core_s"] == 7.0 and op["critical_seconds_by_role"] == {"serial_core": 7.0, "added": 0.5}


def test_terms_that_do_not_rebuild_the_time_stay_unresolved():
    terms = {"compute:mxu": 4.0, "memory:hbm": 6.0}
    timeline = kernel_timeline({"step_time_s": 7.0, "ops": [_op("c", 0.0, 7.0, terms)]})
    assert timeline["operations"][0]["composition"] == "unresolved"
    assert timeline["checks"]["unresolved"] == 1 and "segments" not in timeline["operations"][0]


def test_pipeline_lanes_reproduce_the_scheduler_totals():
    def template(stage):
        def visits(phase, wave):
            work = Visit(1.0 + stage, (stage,))
            if stage == 0:
                return type("T", (), {"visits": (work, Visit(0.25, (0, 1), True, receiver=1))})
            return type("T", (), {"visits": (work,)})
        return visits

    result = schedule_pipeline("forward", [template(0), template(1)], 3, trace=True)
    timeline = pipeline_timeline(result)
    assert timeline["checks"]["matches_step_time"]
    assert all(timeline["checks"]["stage_busy_matches"])
    assert timeline["lanes"]["fabric"]["busy_s"] == pytest.approx(result["fabric_busy_s"])
    # Stage 1 starts microbatch 0 only after the handoff that occupies both stages.
    first = min(v["start_s"] for v in timeline["visits"] if v["stage"] == 1)
    assert first == pytest.approx(1.25)
    # Stages overlap in time: stage 0 works on microbatch 1 while stage 1 works on microbatch 0.
    zero = [v for v in timeline["visits"] if v["stage"] == 0 and v["microbatch"] == 1 and "fabric" not in v["lanes"]]
    one = [v for v in timeline["visits"] if v["stage"] == 1 and v["microbatch"] == 0]
    assert zero[0]["start_s"] < one[0]["end_s"] and one[0]["start_s"] < zero[0]["end_s"]


def test_design_export_rebuilds_every_kernel_of_an_example():
    from noblewoods.design import evaluate_config

    design = json.loads(json.dumps(evaluate_config(ROOT / "examples" / "design" / "marginal_switch.yaml",
                                                   detail=True), default=str))
    timeline = design_timeline(design, config="marginal_switch")
    (kernels,) = timeline["kernel_timelines"]
    report = design["report"]
    assert kernels["checks"]["unresolved"] == 0
    assert kernels["checks"]["last_kernel_end_within_step"]
    for record, op in zip(kernels["operations"], report["ops"]):
        assert record["start_s"] == op["start_s"] and record["end_s"] == op["start_s"] + op["time_s"]
        assert math.isclose(max(s["end_s"] for s in record["segments"]), record["end_s"], rel_tol=1e-9)
    json.dumps(timeline, allow_nan=False)


def test_network_link_terms_add_up_to_the_collective_time():
    # Under clock domains a hierarchical collective reports its levels' links, which add.
    terms = {"link:fabric_within": 1.0, "link:fabric_between": 2.0, "memory:hbm": 0.5,
             "clock crossing controller:hbm ↔ device:hbm": 4.0}
    report = {"step_time_s": 7.0, "ops": [_op("r", 0.0, 7.0, terms, units=("interconnect",))]}
    assert kernel_timeline(report)["operations"][0]["composition"] == "unresolved"
    record = kernel_timeline(report, network_links={"link:fabric_within", "link:fabric_between"})["operations"][0]
    assert record["composition"] == "rebuilt" and record["core_s"] == 3.0
    spans = {s["term"]: (s["start_s"], s["end_s"]) for s in record["segments"]}
    assert spans["link:fabric_between"] == (0.0, 2.0) and spans["link:fabric_within"] == (2.0, 3.0)
