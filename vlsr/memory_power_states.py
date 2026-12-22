"""Opt-in DRAM low-power states inside a step (``hardware.logic.memory_power_states``).

VLSR charges each DRAM level's standby and refresh power (``level.leakage_w``: IDD2N-based standby plus
refresh) for the whole step, as if the stacks never left precharge standby. A real controller drops a stack into
power-down (IDD2P/IDD3P) or self-refresh (IDD6) when it has no traffic for long enough. This option prices that from
the schedule.

Declaration::

    hardware:
      logic:
        memory_power_states:
          level: hbm
          states:
            - {name: power_down, power_ratio: 0.45, entry_s: 5.0e-9, exit_s: 7.5e-9, refresh: kept}
            - {name: self_refresh, power_ratio: 0.12, entry_s: 1.0e-8, exit_s: 3.6e-7, refresh: internal}
          refresh_w_share: 0.081      # refresh's share of the level's idle power (0.87 of 10.80 W per stack)
          source: "..."

Model (each rule reported under ``Report.options['memory_power_states']``):

1. **Idle stretches.** From the serial schedule, the level is busy for each kernel's ``memory:<level>`` term (placed
   at the kernel's start) and idle otherwise; idle tails and kernels without traffic merge into stretches.
2. **State choice.** A stretch can use a state only if it is longer than entry + exit. The exit is issued ahead of
   the next use (the schedule is static), so it costs no time. Each stretch takes the state that saves the most:
   ``P_idle x (1 - ratio) x (stretch - entry - exit)``. A state with ``refresh: internal`` (self-refresh) also stops
   the external refresh for the stretch; ``kept`` keeps charging it. ``power_ratio`` is the state's power over the
   level's standby power (refresh excluded).
3. **Energy.** The saving comes off ``energy['static']``, the line that carries the DRAM standby and refresh. The
   heat map keeps the full standby power (not fed back).
4. **Not modelled.** Bank-level partial states, the controller's own power-down, and the thermal effect.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from vlsr.spec import check_option

LAST: Dict[str, Any] = {}


def parse(spec):
    if not spec:
        return None
    path = "logic.memory_power_states"
    check_option(spec, path, ("refresh_w_share",))
    if not isinstance(spec.get("states"), (list, tuple)) or not spec["states"]:
        raise ValueError("logic.memory_power_states: list at least one state")
    if not 0 <= float(spec.get("refresh_w_share", 0.0)) <= 1:
        raise ValueError("logic.memory_power_states.refresh_w_share must be in [0, 1]")
    for s in spec["states"]:
        check_option(s, f"{path}.states", ("power_ratio", "entry_s", "exit_s"))
        for k in ("name", "power_ratio", "entry_s", "exit_s", "refresh"):
            if k not in s:
                raise ValueError(f"logic.memory_power_states.states: {k} missing")
        if not 0 <= float(s["power_ratio"]) <= 1 or s["refresh"] not in ("kept", "internal"):
            raise ValueError("logic.memory_power_states: power_ratio in [0, 1], refresh kept or internal")
        if float(s["entry_s"]) < 0 or float(s["exit_s"]) < 0:
            raise ValueError("logic.memory_power_states: entry_s and exit_s must be nonnegative")
    return dict(spec)


def stretches(durs: Sequence[float], terms: Sequence[Mapping[str, float]], key: str) -> List[float]:
    out, run = [], 0.0
    for d, t in zip(durs, terms):
        b = t.get(key, 0.0)
        if b > 0:
            if run > 0:
                out.append(run)
            run = max(0.0, d - b)
        else:
            run += d
    if run > 0:
        out.append(run)
    return out


def saving(stretch: float, p_standby: float, p_refresh: float, states) -> tuple:
    best, name = 0.0, None
    for s in states:
        usable = stretch - float(s["entry_s"]) - float(s["exit_s"])
        if usable <= 0:
            continue
        save = p_standby * (1 - float(s["power_ratio"])) * usable
        if s["refresh"] == "internal":
            save += p_refresh * usable
        if save > best:
            best, name = save, s["name"]
    return best, name


def apply(energy: Dict[str, float], durs, terms, span: float, p_idle_w: float, cfg) -> Dict[str, Any]:
    key = f"memory:{cfg.get('level', 'hbm')}"
    share = float(cfg.get("refresh_w_share", 0.0))
    p_ref = p_idle_w * share; p_sb = p_idle_w - p_ref
    st = stretches(durs, terms, key)
    tot, used = 0.0, {}
    for x in st:
        s, n = saving(x, p_sb, p_ref, cfg["states"])
        tot += s
        if n:
            used[n] = used.get(n, 0.0) + x
    energy["static"] = energy.get("static", 0.0) - tot
    LAST.clear()
    LAST.update(dict(level=key, idle_power_w=p_idle_w, stretches=len(st), idle_s=sum(st), span_s=span,
                     time_in_state_s=used, saved_j=tot, source=cfg.get("source")))
    return dict(LAST)
