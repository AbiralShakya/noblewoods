from pathlib import Path

import pytest


def test_pulp_physical_timing_requires_every_routed_path(monkeypatch, tmp_path):
    cdc = Path(__file__).resolve().parents[1] / "physical" / "openroad" / "cdc"
    monkeypatch.syspath_prepend(str(cdc))
    from collect_pulp_physical import timing

    paths = [
        ("write_setup", 0), ("read_setup", 0), ("write_hold", 0), ("read_hold", 0),
        ("write_to_read", 0), ("read_to_write", 0), ("async_data", 512),
        ("async_write_pointer", 4), ("async_read_pointer", 4),
    ]
    report = "".join(f"fifo_path {name} slack_ns 0.031 covered_launch_pins {count}\n" for name, count in paths)
    report += "fifo_worst max slack_ns 0.025\nfifo_worst min slack_ns 0.012\nfifo_timing_failures 0\n"
    log = tmp_path / "timing.log"
    log.write_text(report)
    result = timing(log, 64, 8)
    assert result["paths"]["async_data"]["covered_launch_pins"] == 512
    assert result["worst_slack_ns"] == {"max": 0.025, "min": 0.012}

    controls = [
        ("fifo_timing_failures 0", "fifo_timing_failures 1", "successful routed timing gate"),
        ("fifo_path read_hold", "discarded read_hold", "incomplete routed timing path classes"),
        ("covered_launch_pins 512", "covered_launch_pins 511", "coverage for async_data"),
        ("write_hold slack_ns 0.031", "write_hold slack_ns -0.001", "coverage for write_hold"),
        ("max slack_ns 0.025", "max slack_ns NaN", "nonfinite overall slack"),
    ]
    for old, changed, diagnostic in controls:
        log.write_text(report.replace(old, changed))
        with pytest.raises(ValueError, match=diagnostic):
            timing(log, 64, 8)


def test_pulp_physical_stalls_compare_the_same_starting_event(monkeypatch, tmp_path):
    cdc = Path(__file__).resolve().parents[1] / "physical" / "openroad" / "cdc"
    monkeypatch.syspath_prepend(str(cdc))
    from collect_pulp_physical import stream_samples

    def write_sample(label, phase, latency, words, window, stalls):
        (tmp_path / f"{label}-{phase}.log").write_text(
            f"latency_ps {latency}\nwords {words} window_ps {window}\n"
            f"writer_full_cycles 0 reader_stalled_cycles {stalls}\n"
        )

    for phase in (177, 701):
        write_sample("ready", phase, 2181, 1024, 2625150, 0)
        write_sample("stall", phase, 3291, 1024, 2624040, 685)
        write_sample("single", phase, 2181, 0, 0, 0)
    rows = stream_samples(tmp_path, 2564, 555)
    assert rows[0]["stalled"]["window_ps"] < rows[0]["ready"]["window_ps"]

    write_sample("stall", 177, 3291, 1024, 2624039, 685)
    with pytest.raises(ValueError, match="accelerated completion"):
        stream_samples(tmp_path, 2564, 555)


def test_pulp_power_preserves_joint_state_and_signed_matched_contrast(monkeypatch, tmp_path):
    from hashlib import sha256
    import json

    cdc = Path(__file__).resolve().parents[1] / "physical" / "openroad" / "cdc"
    monkeypatch.syspath_prepend(str(cdc))
    from collect_pulp_physical import power_sample
    from validate_pulp_power import PORTS, Clock, check_power_table, contrast, flop_state, record_instances, sta_clock_power, trace

    vcd = tmp_path / "arm.vcd"
    vcd.write_text("$timescale 1ps $end\n$scope module fifo_stream_tb $end\n"
                   "$var reg 1 m window_closed $end\n$scope module dut $end\n"
                   + "".join(f"$var wire 1 {index} {port} $end\n" for index, port in enumerate(PORTS))
                   + "$upscope $end\n$upscope $end\n$enddefinitions $end\n"
                   "$comment Show the parameter values. $end\n$dumpall\n$end\n#1\n$dumpvars\n"
                   + "".join(f"0{index}\n" for index in range(len(PORTS)))
                   + "0m\n$end\n#2\n10\n#11\n1m\n")
    pin_map = trace(vcd, set(), 1, 11, {*PORTS, "buffer/A"}, {"buffer/A": "wclk"})[-1]
    assert [pin for pin, _, _, transitions in pin_map if transitions] == ["buffer/A", "wclk"]
    vcd.write_text(vcd.read_text().replace("#2\n10", "#2\nx0\n10"))
    with pytest.raises(ValueError, match="unknown or uninitialized"):
        trace(vcd, set(), 1, 11, set(PORTS), {})

    ck_log = tmp_path / "ck.log"
    ck_log.write_text("power: find power flop\npower: internal input flop/CK cap 0\n"
                      + "power:  CK !D & RN & !Q & QN  1.00  1.00  3.50e-15  3.50e-06 no pg_pin\n" * 6)
    assert sta_clock_power(ck_log, {"flop"})["flop"] == pytest.approx((21e-6, 3e-8))
    table = ("Sequential 1 0 0 1\nCombinational 0 2 3 5\n"
             "Clock 0 0 0 0\nMacro 0 0 0 0\nPad 0 0 0 0\nTotal 1 2 3 6\n")
    instances = [{"name": "a", "internal": 1, "switching": 0, "leakage": 0},
                 {"name": "b", "internal": 0, "switching": 2, "leakage": 3}]
    check_power_table(table, {}, instances)
    with pytest.raises(ValueError, match="do not reconcile with internal"):
        check_power_table(table.replace("Sequential 1 0 0 1", "Sequential 2 0 0 2"), {}, instances)

    clock = Clock([(1, 0), (2, 1), (5, 0), (7, 1), (10, 0)], 1, 11, 5, 0)
    assert clock.summary() == {"rises": 2, "falls": 2, "high_fraction": 0.6}
    dwell, edges = flop_state(clock, ([(1, 0), (2, 1)], [(1, 1)],
                                      [(1, 0), (7, 1)], [(1, 1), (7, 0)]), 1, 11)
    assert sum(dwell[ck, d, q] for ck, d, q in dwell if d != q) == 5
    assert edges[0, 0, 0] == 1  # An edge at a data change sees the preceding state.
    assert edges[0, 1, 0] == 1
    assert edges[1, 1, 1] == 1

    def write(label, dynamic_w, window):
        words = 0 if label == "idle" else 1024
        sim = tmp_path / f"sim-{label}.log"
        sim.write_text(f"window_start_ps 1 accepted_at_start 0 consumed_at_start 0\n"
                       f"latency_ps 1\nwords {words} window_ps {window}\n"
                       "writer_full_cycles 0 reader_stalled_cycles 0\n")
        power = tmp_path / f"power-{label}.log"
        power.write_text(f"Total {dynamic_w} 0 0.1\nworst slack max 0.1\n"
                         "Annotated 12474 pin activities.\nunannotated 0\n")
        row = {**power_sample(tmp_path, label, words), "sample": label,
               "identity": identity,
               "accepted_writes": words, "consumed_reads": words, "initial_occupancy": 0,
               "annotation_inventory_sha256": "same", "clocks": {"wclk": {"rises": 2}},
               "flop_clock_domains": {"wclk": 1}, "ck_marginal_internal_w": 0.5,
               "ck_joint_dwell_internal_w": 0.5, "ck_joint_edge_internal_w": 0.5}
        pin_evidence = tmp_path / f"{label}-pin-evidence.txt"
        pin_evidence.write_text("fixture\n")
        instance_rows = tmp_path / f"{label}-instances.json"
        instance_rows.write_text(json.dumps([{"name": "flop", "internal": dynamic_w}]))
        record_instances(tmp_path, label)
        evidence = sim, power, pin_evidence, instance_rows, tmp_path / f"{label}-instance-power.txt"
        row["raw_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest() for path in evidence}
        row["raw_sha256"][f"{label}.vcd"] = "a" * 64
        (tmp_path / f"{label}-activity.json").write_text(json.dumps(row))

    identity = {"capture_id": "matched"}
    for key, name in (("checkpoint_sha256", "checkpoint.sha256"),
                      ("activity_inputs_sha256", "activity-inputs.sha256")):
        (tmp_path / name).write_text(f"test fixture for {name}\n")
        identity[key] = sha256((tmp_path / name).read_bytes()).hexdigest()
    (tmp_path / "capture-id.txt").write_text("matched\n")
    (tmp_path / "activity.sha256").write_text("".join(f"{'a' * 64}  {arm}.vcd\n" for arm in ("idle", "busy")))
    write("idle", 1.0, 10240)
    write("busy", 0.5, 10240)
    contrast(tmp_path)
    result = json.loads((tmp_path / "contrast.json").read_text())
    assert result["signed_dynamic_pj_per_word"] == -5
    assert result["signed_total_delta_pj_per_word"] == -5
    assert not result["positive_dynamic_increment"]
    wrong_arm = tmp_path / "sim-idle.log"
    wrong_arm.write_text(wrong_arm.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match its capture"):
        contrast(tmp_path)
    write("idle", 1.0, 10241)
    with pytest.raises(ValueError, match="mismatched window_ps"):
        contrast(tmp_path)


def test_pulp_power_bounds_count_each_clock_edge_and_charge_idle_leakage_once(monkeypatch):
    cdc = Path(__file__).resolve().parents[1] / "physical" / "openroad" / "cdc"
    monkeypatch.syspath_prepend(str(cdc))
    from validate_pulp_power import Clock, clock_edge_power_bounds, gross_energy_j

    clock = Clock([(0, 0), (200, 1), (400, 0), (600, 1)], 0, 600, 400, 0)
    tables = {
        (0, 0): (((0.01, 0.03), (1.0, 3.0)), ((0.01, 0.03), (3.0, 7.0))),
        (0, 1): (((), (5.0,)), ((), (9.0,))),
    }
    assert clock_edge_power_bounds(clock, 3, 0.02, 0.015, tables, 600, "flop") == pytest.approx(
        (8e-3 / 600, 19e-3 / 600)
    )
    idle = {"window_ps": 600, "dynamic_w": 10e-3, "leakage_w": 0.2e-3, "words": 0}
    assert gross_energy_j(idle) == pytest.approx(6.12e-12, abs=1e-24)
    with pytest.raises(ValueError, match="CK edge count mismatch"):
        clock_edge_power_bounds(clock, 4, 0.02, 0.015, tables, 600, "flop")
