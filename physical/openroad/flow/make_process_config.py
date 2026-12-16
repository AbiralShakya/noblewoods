"""Configure the same registered datapath for routing against an ORFS platform."""

import argparse
from pathlib import Path

from make_configs import SDC


def write_config(destination, rtl, top, platform, period_ns, units_per_ns, clock):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "config.mk").write_text(
        f"export PLATFORM = {platform}\n"
        f"export DESIGN_NAME = {top}\n"
        f"export DESIGN_NICKNAME = {destination.name}\n"
        f"export VERILOG_FILES = {rtl}\n"
        "export SDC_FILE = $(dir $(DESIGN_CONFIG))constraint.sdc\n"
        "export CORE_UTILIZATION = 40\n"
        "export PLACE_DENSITY_LB_ADDON = 0.15\n"
        "export SYNTH_ARGS = -booth\n"
        "export TNS_END_PERCENT = 100\n"
    )
    (destination / "constraint.sdc").write_text(
        SDC.format(top=top, period=period_ns * units_per_ns)
        .replace("[get_ports clk]", f"[get_ports {clock}]")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("rtl", type=Path)
    parser.add_argument("top")
    parser.add_argument("platform")
    parser.add_argument("period_ns", type=float)
    parser.add_argument("--units-per-ns", type=float, default=1.0,
                        help="1000 for a platform whose STA time unit is ps")
    parser.add_argument("--clock", default="clk")
    args = parser.parse_args()
    write_config(args.destination.resolve(), args.rtl.resolve(), args.top, args.platform,
                 args.period_ns, args.units_per_ns, args.clock)
