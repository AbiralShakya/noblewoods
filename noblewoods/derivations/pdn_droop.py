"""Lossless package-inductor and on-die decoupling capacitor derivation."""

import math
import re

from noblewoods.backends.fastercap import EPS0_F_PER_M

_H_PER_PH = 1e-12
_F_PER_NF = 1e-9
_S_PER_NS = 1e-9


def gate_oxide_density(card):
    """Return ideal NMOS gate-area capacitance in nF/mm² from a BSIM4 card."""
    # Read the selected model from the digest-verified device card. Only the
    # electrical oxide thickness enters the BSIM4 oxide capacitance.
    models = re.split(r"(?im)^\s*\.model\s+", card.text())[1:]
    model = next((model for model in models if model.split()[0].lower() == card.nmos.lower()), "")
    parameters = dict(re.findall(r"(?i)\b(level|epsrox|toxe)\s*=\s*([\d.e+-]+)(?=\s|$)", model.lower()))
    if parameters.keys() != {"level", "epsrox", "toxe"} or float(parameters["level"]) != 54:
        raise ValueError(f"{card.nmos} requires BSIM4 level 54 with explicit epsrox and toxe")
    relative_permittivity, thickness_m = float(parameters["epsrox"]), float(parameters["toxe"])
    if not all(math.isfinite(value) and value > 0 for value in (relative_permittivity, thickness_m)):
        raise ValueError(f"{card.nmos} requires positive finite epsrox and toxe")
    # 1 F/m² = 1000 nF/mm².
    return EPS0_F_PER_M * relative_permittivity / thickness_m * 1e3


def first_droop(inductance_ph, step_a, budget_v, density_nf_mm2):
    """Size the decap and evaluate the first peak of the ideal LC step response."""
    inductance_h = inductance_ph * _H_PER_PH
    capacitance_f = inductance_h * (step_a / budget_v)**2
    time_constant_s = math.sqrt(inductance_h) * math.sqrt(capacitance_f)
    drop_v = step_a * (math.sqrt(inductance_h) / math.sqrt(capacitance_f))
    return {
        "inductance_ph": inductance_ph,
        "current_step_a": step_a,
        "droop_budget_v": budget_v,
        "decap_density_nf_per_mm2": density_nf_mm2,
        "decap_nf": capacitance_f / _F_PER_NF,
        "decap_area_mm2": (capacitance_f / _F_PER_NF) / density_nf_mm2,
        "first_peak_drop_v": drop_v,
        "first_peak_ns": (math.pi / 2) * time_constant_s / _S_PER_NS,
        "resonance_ghz": _S_PER_NS / (math.tau * time_constant_s),
    }
