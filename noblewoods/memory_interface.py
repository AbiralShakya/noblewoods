"""Timing contracts between a memory scheduler, its PHY and the device pins."""

from dataclasses import dataclass
from math import ceil, floor, ulp


# DFI PHY clocks remain abstract where a device uses a custom phase interface.
DFI_SOURCE = (
    "DDR PHY Interface 5.1, Tables 9, 12, 15 and 36, sections 4.3, 4.4 and 4.13. "
    "https://www.ddr-phy.org/"
)


def ceiling_cycles(delay, period):
    cycles = delay / period
    return ceil(cycles - ulp(cycles))


def floor_cycles(delay, period):
    cycles = delay / period
    return floor(cycles + ulp(cycles))


def device_edge_ns(delay, clock_ns):
    """Round a device minimum up to the next eligible clock edge."""
    return ceiling_cycles(delay, clock_ns) * clock_ns


@dataclass(frozen=True)
class PhaseInterface:
    """An active, phase-aligned interface with fixed column issue phases."""

    ck_ns: float
    controller_ratio: int
    control_ns: float
    write_launch_ns: float
    read_capture_ns: float
    data_ui_per_ck: int
    command_edges_per_ck: int
    framing_ck: int

    @property
    def controller_ns(self):
        return self.controller_ratio * self.ck_ns

    @property
    def command_ns(self):
        # Device timing is referenced to the final edge of the command frame.
        return self.control_ns + (self.framing_ck - 1) * self.ck_ns

    def timing(self, times, burst_bytes, dq_bits, *, read_pin_valid_ns=0.0, read_pin_sample_ns=0.0):
        """Express the pin-domain plan using interface timing relationships."""
        word_ns = burst_bytes * 8 * self.ck_ns / (dq_bits * self.data_ui_per_ck)
        beat_bits = dq_bits * self.data_ui_per_ck * self.controller_ratio
        # Offset from the logical DFI command to that command's DQ rendezvous.
        read_reference_ns = self.command_ns + device_edge_ns(times["tCL"], self.ck_ns)
        dq_read_ns = read_reference_ns + read_pin_valid_ns
        dq_write_ns = self.command_ns + device_edge_ns(times["tCWL"], self.ck_ns)
        # Arm capture at the programmed read reference, ahead of pin output.
        read_enable = floor_cycles(read_reference_ns, self.ck_ns)
        # Available after the full burst plus PHY transit, on a slow clock edge.
        burst_available_ns = read_reference_ns + read_pin_sample_ns + word_ns + self.read_capture_ns
        read_valid_ns = ceiling_cycles(burst_available_ns, self.controller_ns) * self.controller_ns
        # Choose the last early phase for the PHY to ship the write data to
        # the explicitly reserved pin-domain slot.
        write_enable = floor_cycles(dq_write_ns - self.write_launch_ns, self.ck_ns)
        if write_enable < 0:
            raise ValueError("memory interface: write launch exceeds the command-to-DQ interval")
        return {
            "device_ck_ns": self.ck_ns,
            "controller_period_ns": self.controller_ns,
            "controller_ratio": self.controller_ratio,
            "signals": {
                "command_edges_per_ck": self.command_edges_per_ck,
                "command_frame_ck": self.framing_ck,
                "data_ui_per_ck": self.data_ui_per_ck,
                "words_per_full_dfi_beat": beat_bits / (burst_bytes * 8),
                "dfi_beat_bits": beat_bits,
            },
            "clock_cycles": {
                "tctrl_delay": ceiling_cycles(self.control_ns, self.controller_ns),
                "tphy_wrlat": write_enable,
                "tphy_wrdata": int(),  # The contract presents data and enable together.
                "trddata_en": read_enable,
                "tphy_rdlat": ceiling_cycles(read_valid_ns, self.ck_ns) - read_enable,
            },
            "first_dq_read_ns": dq_read_ns,
            "first_dq_write_ns": dq_write_ns,
            "burst_ns": word_ns,
            "read_valid_ns": read_valid_ns,
            "read_alignment_ns": max(0.0, read_valid_ns - burst_available_ns),
        }


def next_write_slot(first_slot_s, payload_at_pins_s, period_s):
    """Reserve a legal WR phase and advance past any missed payload window."""
    late = payload_at_pins_s - first_slot_s
    if late <= max(ulp(payload_at_pins_s), ulp(first_slot_s)):
        return first_slot_s
    return first_slot_s + ceiling_cycles(late, period_s) * period_s
