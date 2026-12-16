"""Steady-state registered design for the FEC-disabled 40GBASE-KR4 pilot."""

from fractions import Fraction


UI_NS = Fraction(16, 165)
SLOT_UI = 66
DATA_SLOTS_PER_MARKER = 16383
TX_REGISTERS = ("mac_crc", "pcs_scramble_and_stripe", "pma_load")
RX_REGISTERS = ("aligned_deskew", "pcs_descramble_and_decode", "mac_fcs_release")
ENDPOINT_NS = float((len(TX_REGISTERS) + len(RX_REGISTERS)) * SLOT_UI * UI_NS)


def tagged_slot(data_slot):
    """Trace four consecutive 64-bit blocks, one per lane, in integer symbol UIs.

    Admission is at a data slot on a trained link with equal lane phases. The
    common marker slot suspends admission and travels through the same cadence.
    The strobe is the observed direct-probe phase within a UI at the RX input.
    """
    accept = (data_slot + data_slot // DATA_SLOTS_PER_MARKER) * SLOT_UI
    tx = {stage: accept + i * SLOT_UI for i, stage in enumerate(TX_REGISTERS, 1)}
    launch = tx["pma_load"]
    wire_end = launch + SLOT_UI
    rx = {stage: wire_end + i * SLOT_UI for i, stage in enumerate(RX_REGISTERS, 1)}
    return {
        "tags_by_lane": tuple(4 * data_slot + lane for lane in range(4)),
        "accept_ui": accept,
        "tx_ui": tx,
        "gearbox_ui": tuple(range(launch, wire_end, 11)),
        "last_decision_ui": wire_end - 1 + Fraction(7, 8),
        "wire_end_ui": wire_end,
        "rx_ui": rx,
        "clause74_fec_ui": 0,
    }
