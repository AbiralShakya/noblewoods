import pytest


@pytest.fixture
def compact_package_mesh(monkeypatch):
    """Solve the real package on a smaller grid for non-spatial assertions."""
    from noblewoods.thermal_stack import DEFAULTS

    _, source = DEFAULTS["grid_short_side"]
    monkeypatch.setitem(DEFAULTS, "grid_short_side", (8, source))


@pytest.fixture
def hotspot_default(monkeypatch):
    """Make HotSpot the thermal model of designs that state none, for tests of the opted-in thermal path."""
    from noblewoods import backends

    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", "hotspot")
    monkeypatch.setenv("NOBLEWOODS_DEFAULT_THERMAL_MODEL", "hotspot")  # for design subprocesses


@pytest.fixture
def isolated_thermal(monkeypatch):
    """Load hardware under the explicit power-density thermal model for tests whose subject is not thermal."""
    from dataclasses import replace

    import noblewoods
    from noblewoods import run, spec

    load = spec.hardware_from_dict

    def load_isolated(raw, **kwargs):
        hw = load(raw, **kwargs)
        # Without a stated density limit the design leaves any thermal model (stated, or defaulted to HotSpot
        # by hotspot_default) and takes the no-model path, reported "thermal unchecked" with the missing field.
        model = None if hw.thermal.max_w_per_mm2 is None else "w_per_mm2"
        return replace(hw, thermal=replace(hw.thermal, model=model),
                       meta={**hw.meta, "validation": "isolated thermal fixture"})

    for module in (spec, run, noblewoods):
        monkeypatch.setattr(module, "hardware_from_dict", load_isolated)


@pytest.fixture
def isolated_transport_timing(isolated_thermal):
    """Name kept for transport timing tests."""
