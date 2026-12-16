"""Scoped test inputs for quantities the shipped presets leave unresolved.

The fabric presets do not yet carry HBM array-rail energy, and 40GBASE-KR4 traffic energy and
port idle are not specified by the standard. Tests that check energy ledgers, power caps or heat
assert synthetic values through the general assertion mechanism, so every report labels them as
asserted. Product defaults are never changed for a test.
"""


def hbm_rails():
    """Synthetic HBM array circuit. The presets' clocked coupon already prices DQ, so it is omitted."""
    from test_dram_energy_paths import _reference_dram_circuit

    return {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}


def rail_assertion(tier="hbm"):
    return {f"memory.{tier}.dram_circuit": {
        "scope": f"memory.{tier}", "value": hbm_rails(),
        "source": "Synthetic HBM array circuit for test energy ledgers.",
    }}


IDLE_ASSERTION = {"links.fabric_between.leakage_w_per_lane": {
    "value": 0.0, "scope": "links.fabric_between", "source": "Synthetic test transport with no idle draw."}}


def priced(hardware="fabric_hbm", *, rails=True, transport=False):
    """Hardware overlay with the scoped inputs. ``transport`` moves the scale-out links to the
    synthetic board transport (needs the board_test_transport fixture) with a stated zero idle."""
    hardware = {"extends": hardware} if isinstance(hardware, str) else dict(hardware)
    asserted = dict(hardware.get("asserted", {}))
    if rails:
        asserted.update(rail_assertion())
    if transport:
        system = dict(hardware.get("system", {}))
        between = system.get("between")
        system["between"] = {"attachment": "test_board_transport", **(between or {})}
        hardware["system"] = system
        asserted.update(IDLE_ASSERTION)
    if asserted:
        hardware["asserted"] = asserted
    return hardware


def standby_assertion(link, value=None):
    """A synthetic installed standby for ``link``, whose preset leaves it unpublished."""
    from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE

    return {f"links.{link}.leakage_w_per_lane": {
        "scope": f"links.{link}", "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE if value is None else value,
        "source": "Synthetic installed link standby for test power and heat ledgers."}}


def bonded_dram_assertion():
    """A synthetic bonded DRAM array circuit with its rails and attachment standby."""
    from test_dram_energy_paths import _reference_dram_circuit

    circuit = _reference_dram_circuit()
    circuit["rails_v"] = {"VDDC": 1.1, "VDDQ": 1.1, "VDDQL": 0.4, "VPP": 1.8}
    circuit["refresh"]["all_bank"]["rows_per_bank"] = 1
    return {"memory.dram.dram_circuit": {
        "scope": "memory.dram", "value": circuit, "source": "Synthetic bonded array circuit fixture."},
        **standby_assertion("dram_attachment")}
