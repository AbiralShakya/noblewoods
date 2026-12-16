"""Physical DQ bursts and independently sourced host packet sizes."""

from dataclasses import replace
from math import ceil
import unittest

from noblewoods.clock_domains import (
    CONTROL, Clock, apply_clock_domains, bridge_component, charges, command_slices, handoffs, memory_handoff_service,
)
from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.memory_completion import charge_paths, completion, memory_paths, path_tail, path_timing
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel
from noblewoods.unpublished import finish, prepare


class MemoryRouteAccountingTests(unittest.TestCase):
    def test_shared_dq_serializes_the_device_burst_on_one_stripe(self):
        dq = LinkModel("dq", "offchip", 1, lanes=32, lane_rate_gbps=8, wires_per_bit=1,
                       latency_ns=1, transfer_clock_ghz=2, transfer_stripes=8)
        tier = MemoryLevel(
            "remote", 4096, 64e9, 1, link=("dq",), location="off_package", request_path=("dq",),
            controller_pipeline={"clock_ghz": 1, "request_cycles": 1, "response_cycles": 1,
                                 "request_bytes": 4, "memory_side_links": 1,
                                 "controller_burst_bytes": 16, "source": "test fixture"},
            access_granularity_bytes=64, stream_efficiency=1, io_included=False,
        )
        hw = HardwareSpec("striped bus", [], [tier], {"dq": dq}, meta={
            "closed_serial_routes": True,
            "_clock_domains": {"link:dq": Clock("logic", 2, 2, "test fixture")},
            "_clock_logic_domains": frozenset({"logic"}),
        })
        access = {"remote": {"operand": LevelTraffic(read_bytes=256, write_bytes=256)}}
        for path in memory_paths(hw, access):
            with self.subTest(direction=path.direction):
                def check_service(subject, beat_ns, stream_ns, **timing):
                    first, last, _, trace = path_timing(subject, details=True, **timing)
                    data, = (row for row in trace if row["component"] == f"remote {path.direction} data")
                    self.assertAlmostEqual(data["beat_service_s"] * 1e9, beat_ns)
                    self.assertAlmostEqual((last - first) * 1e9, stream_ns - beat_ns)

                check_service(path, 4, 8)
                check_service(path, 8, 16, logic=0.5)
                check_service(path, 5, 80, memory=0.05)
                check_service(path, 4, 24, stream_scale={"link:dq": 3})
                check_service(path, 4, 12, stream_scale={"memory:remote": 3})
                charged, = charge_paths((path,), {"link:dq": 40e-9}, logic=0.5)
                check_service(charged, 8, 40, logic=0.5)
                self.assertAlmostEqual(path_tail(path, logic=0.5) * 1e9, 10 if path.direction == "read" else 9)
                self.assertIn("memory.remote.device_array_timing", path.missing)

    def test_host_header_is_charged_when_controller_timing_is_unavailable(self):
        packet = {"request_bytes": 64, "source": "test fixture"}
        data = LinkModel("data", "noc", 1, lanes=8, lane_rate_gbps=8, wires_per_bit=1, latency_ns=1, activity=0.5)
        request = replace(data, name="request", transfer_clock_ghz=0.5)
        tier = MemoryLevel(
            "remote", 4096, 8e9, 1, link=("data",), request_path=("request",),
            controller_pipeline=packet, access_granularity_bytes=32, stream_efficiency=1,
            latency_ns=2, write_latency_ns=2, io_included=False,
        )
        compute = ComputeUnit("compute", "vector", freq_ghz=0.4, flops_per_cycle=4)
        hw = HardwareSpec("separate request and payload", [compute], [tier], {"data": data, "request": request},
                          tech="45nm", meta={"closed_serial_routes": True})
        declaration = {"source": "https://example.com/controller", "scope": "Controller timing"}
        _, rows, _ = prepare({"memory": [{"name": "remote", "controller_pipeline": packet}],
                           "unpublished": {"memory.remote.controller_pipeline": declaration}})
        definition = {"tiers": [{"name": "remote", "controller_pipeline": packet}]}
        clean_hw = hw.validate()
        hw = apply_clock_domains(finish(clean_hw, rows), definition)
        key = ("compute:compute", "link:request", CONTROL)
        bridge = hw.meta["_clock_bridges"][key]
        self.assertNotIn("controller:remote", hw.meta["_clock_domains"])
        access = {"remote": {"operand": LevelTraffic(read_bytes=64, write_bytes=32)}}
        read, write = memory_paths(hw, access)
        header, = (stage for stage in read.stages if stage.resource == "link:request")
        self.assertAlmostEqual(header.beat_s * 1e9, 8)
        self.assertAlmostEqual(header.stream_s * 1e9, 16)
        self.assertAlmostEqual(transfer_times(hw, access, 1)["link:request"] * 1e9, 16)
        self.assertEqual(handoffs(hw, access)[key], 2 * command_slices(64, bridge, key))
        self.assertIn("memory.remote.controller_pipeline", read.missing)
        self.assertNotIn("memory.remote.controller_pipeline", write.missing)
        self.assertNotEqual(completion((read,), details=True)[1][0]["status"], "complete")

        unknown = replace(tier, access_granularity_bytes=None)
        incomplete = apply_clock_domains(finish(replace(clean_hw, memory=[unknown]).validate(), rows), definition)
        read, _ = memory_paths(incomplete, access)
        header, = (stage for stage in read.stages if stage.resource == "link:request")
        self.assertAlmostEqual(header.beat_s * 1e9, 8)
        self.assertAlmostEqual(header.stream_s * 1e9, 8)
        self.assertNotIn("link:request", transfer_times(incomplete, access, 1))
        flows = []
        work = handoffs(incomplete, access, flows=flows)
        self.assertNotIn(key, work)
        component = bridge_component(key)
        priced = charges(incomplete, work)
        self.assertNotIn(component, priced)
        service, aggregate_service = {}, {}
        memory_handoff_service(incomplete, access, work, flows, priced, service,
                               resource_service=aggregate_service)
        bridge = incomplete.meta["_clock_bridges"][key]
        groups = ceil(command_slices(64, bridge, key) / bridge.lane_count(False))
        expected_fill = bridge.latency(reverse=False) + (groups - 1) * bridge.seconds()
        self.assertGreater(expected_fill, 0)
        self.assertAlmostEqual(service[component] * 1e9, expected_fill * 1e9)
        self.assertNotIn(component, aggregate_service)
        write_flows = []
        handoffs(incomplete, {"remote": {"operand": LevelTraffic(write_bytes=32)}}, flows=write_flows)
        self.assertFalse(any(leg.pair == key for flow in write_flows for leg in flow.legs))
        self.assertIn("memory.remote.access_granularity_bytes", read.missing)
        self.assertIn("memory.remote.controller_pipeline", read.missing)
        self.assertNotEqual(completion((read,), details=True)[1][0]["status"], "complete")


if __name__ == "__main__":
    unittest.main()
