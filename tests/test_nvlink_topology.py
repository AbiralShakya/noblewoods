"""NVLink topology (links per GPU pair) and measured collective terms, against hand derivations.

docs/predictions/a100_nvlink_collectives.md: an A100 NVLink is 25 GB/s per direction, 12 per GPU. On a 4-GPU board
with 4 links per pair, a collective over g GPUs uses (g - 1) bundles of 4 links: nccl-tests bus bandwidth
(PERFORMANCE.md factors) 100, 200, 300 GB/s for g = 2, 3, 4. On an NVSwitch node every link reaches the switch:
300 GB/s already for g = 2.
"""
from dataclasses import replace

import pytest

from vlsr.backends.builtin import realistic_collective
from vlsr.design import evaluate_config  # noqa: F401  (imports the design layer the example extends through)
from vlsr.spec import Interconnect, interconnect_topology_errors

LINK = 25e9
S = float(1 << 30)
BUS = {"all_reduce": lambda g: 2 * (g - 1) / g, "all_gather": lambda g: (g - 1) / g,
       "reduce_scatter": lambda g: (g - 1) / g, "all_to_all": lambda g: (g - 1) / g}

BOARD = Interconnect(topology="fully_connected", link_bandwidth_bytes_per_s=LINK, links_per_chip=12, latency_us=0.0,
                     links_per_pair=4)
SWITCH = Interconnect(topology="switch", link_bandwidth_bytes_per_s=LINK, links_per_chip=12, latency_us=0.0)


def busbw(kind, g, ic, chips):
    t = realistic_collective(kind, S, g, ic, chips)["time_s"]
    return S / t * BUS[kind](g)


@pytest.mark.parametrize("kind", sorted(BUS))
@pytest.mark.parametrize("g, expected", [(2, 100e9), (3, 200e9), (4, 300e9)])
def test_pair_bundles(kind, g, expected):
    assert busbw(kind, g, BOARD, 4) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("kind", ["all_reduce", "all_gather"])
def test_switch_uses_every_link_for_two_gpus(kind):
    assert busbw(kind, 2, SWITCH, 8) == pytest.approx(300e9, rel=1e-9)


def test_default_bundle_is_links_over_peers():
    implicit = replace(BOARD, links_per_pair=None)
    assert busbw("all_reduce", 2, implicit, 4) == pytest.approx(100e9, rel=1e-9)


def test_measured_terms_replace_link_latency():
    # t = a0 + a1 (g - 1) + all_reduce bandwidth time 2 (S/g) / (eta x 100 GB/s), with the per-link latency unused.
    terms = {"all_reduce": {"latency_us": 7.0, "latency_per_peer_us": 6.0, "bandwidth_efficiency": 0.5,
                            "source": "test"}}
    ic = replace(BOARD, latency_us=0.68, collective_terms=terms)
    for g in (2, 3, 4):
        t = realistic_collective("all_reduce", S, g, ic, 4)["time_s"]
        assert t == pytest.approx((7.0 + 6.0 * (g - 1)) * 1e-6 + 2 * (S / g) / (0.5 * 100e9), rel=1e-9)
    # a collective the terms do not state keeps the link model: all_gather (S/g)/B + one 0.68 us traversal
    t = realistic_collective("all_gather", S, 2, ic, 4)["time_s"]
    assert t == pytest.approx(0.68e-6 + (S / 2) / 100e9, rel=1e-9)


def test_validation():
    assert interconnect_topology_errors(replace(BOARD, links_per_pair=5), 4)           # 5 x 3 > 12 links
    assert interconnect_topology_errors(replace(SWITCH, links_per_pair=4), 8)          # a switch has no pairs
    bad = {"all_reduce": {"latency_us": 1.0, "latency_per_peer_us": 1.0, "bandwidth_efficiency": 1.5, "source": "x"}}
    assert interconnect_topology_errors(replace(BOARD, collective_terms=bad), 4)
    assert not interconnect_topology_errors(BOARD, 4)


def test_hgx4_example_three_gpu_all_reduce():
    # examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml: g = 3 all_reduce of 1 GiB, by hand
    # 2 (2^30 / 3) / (0.601 x 4 x 25 GB/s) + (6.94 + 2 x 6.76) us = 11.911 ms + 20.46 us = 11.931 ms
    from pathlib import Path

    from vlsr.design import _hardware
    from vlsr.spec import hardware_from_dict

    path = Path(__file__).resolve().parents[1] / "examples" / "systems" / "nvidia_a100_sxm4_80gb_hgx4.yaml"
    hw = hardware_from_dict(_hardware(str(path), path.parent))
    t = realistic_collective("all_reduce", S, 3, hw.system.interconnect, hw.system.chips)["time_s"]
    assert t == pytest.approx(2 * (S / 3) / (0.601 * 100e9) + 20.46e-6, rel=1e-9)
