"""Named tier deletion survives composing physical configuration patches."""

from noblewoods.run import compose_patches, load_hw


def test_staging_level_removal_is_preserved_in_a_composed_patch():
    first = {"tiers": [{"name": "sram", "size": "8MiB"}]}
    second = {"tiers": [{"name": "sram", "_delete": True}]}
    hardware = load_hw("fabric_hbm", patch=compose_patches(first, second))
    assert [level.name for level in hardware.memory] == ["local", "hbm"]
