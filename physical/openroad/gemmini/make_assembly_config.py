"""Configure ORFS for a mesh block as a hard macro, or for a mesh assembled from that macro.

block: the block is placed and routed up to metal6 at the same 50% utilization and synthesis
settings as the flat meshes, with its power pins on metal6 and its signal pins facing the
neighbouring blocks. The platform configuration assigns its own MAX_ROUTING_LAYER after the
design configuration is read, so the block sets the limit with `override`; otherwise the router
uses every metal layer and the block's abstract obstructs the layers the top power grid needs.

top: identical blocks sit on a regular grid with a fixed channel between them and a margin
around the array for the top-level cells. Only the top-level cells, the wires between blocks,
the clock tree and the power grid are placed and routed.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vlsr.backends.mesh_assembly import CHANNEL_UM, DIE_EDGE_UM, MARGIN_UM, ROW_HEIGHT_UM, grid_layout, grid_snap

HERE = Path(__file__).resolve().parent
BLOCK_MAX_ROUTING_LAYER = "metal6"
SDC = """current_design {top}
set clk_period {period}
set clk_io_pct 0.2
create_clock -name core_clock -period $clk_period [get_ports clock]
set non_clock_inputs [all_inputs -no_clocks]
set_input_delay  [expr {{$clk_period * $clk_io_pct}}] -clock core_clock $non_clock_inputs
set_output_delay [expr {{$clk_period * $clk_io_pct}}] -clock core_clock [all_outputs]
"""
TOP_SDC = """current_design Mesh
set clk_period {period}
set clk_io_pct 0.2
create_clock -name core_clock -period $clk_period [get_ports clock]
source {{{io}}}
lassign [nw_port_delays [expr {{$clk_period * $clk_io_pct}}] [get_clocks core_clock]] referenced ports
puts "constraint.sdc: $referenced of $ports ports referenced to a block or register clock pin"
"""
COMMON = (
    "export PLATFORM = nangate45\n"
    "export SDC_FILE = $(dir $(DESIGN_CONFIG))constraint.sdc\n"
    "export TNS_END_PERCENT = 100\n"
)


def lef_size(lef, cell="MeshBlock"):
    text = Path(lef).read_text()
    macro = re.search(rf"MACRO\s+{cell}\b(.*?)END\s+{cell}\b", text, re.S)
    if not macro:
        raise ValueError(f"{lef} has no MACRO {cell}")
    size = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", macro.group(1))
    return float(size.group(1)), float(size.group(2))


def metal_level(layer):
    match = re.fullmatch(r"metal(\d+)", layer)
    if not match:
        raise ValueError(f"{layer} is not a nangate45 metal layer")
    return int(match.group(1))


def obstructed_layers(lef, cell="MeshBlock"):
    """Layers named in the OBS section of the macro's abstract."""
    text = Path(lef).read_text()
    macro = re.search(rf"MACRO\s+{cell}\b(.*?)END\s+{cell}\b", text, re.S)
    if not macro:
        raise ValueError(f"{lef} has no MACRO {cell}")
    layers = set()
    for obs in re.finditer(r"\bOBS\b(.*?)\bEND\b", macro.group(1), re.S):
        layers.update(re.findall(r"LAYER\s+(\S+)\s*;", obs.group(1)))
    return layers


def check_block_layers(lef, cell="MeshBlock", max_layer=BLOCK_MAX_ROUTING_LAYER):
    """The top power grid lands on the block's metal6 pins from metal7, so the block may not obstruct above metal6."""
    above = sorted((l for l in obstructed_layers(lef, cell) if l.startswith("metal") and metal_level(l) > metal_level(max_layer)),
                   key=metal_level)
    if above:
        raise ValueError(
            f"{lef}: {cell} obstructs {', '.join(above)} above its routing limit {max_layer}; the top power grid "
            f"cannot reach the block's {max_layer} power pins. Route the block with MAX_ROUTING_LAYER = {max_layer} "
            "and write its abstract again.")


def block(destination, netlist, period, skip_sat_sharing=True):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "config.mk").write_text(
        COMMON
        + "export DESIGN_NAME = MeshBlock\n"
        + f"export DESIGN_NICKNAME = {destination.name}\n"
        + f"export VERILOG_FILES = {netlist}\n"
        + "export CORE_UTILIZATION = 50\n"
        + "export PLACE_DENSITY = 0.65\n"
        + f"export SYNTH_ARGS = -booth{' -noshare' if skip_sat_sharing else ''}\n"
        + "export SYNTH_HIERARCHICAL = 1\n"
        + f"override export MAX_ROUTING_LAYER = {BLOCK_MAX_ROUTING_LAYER}\n"
        + f"export PDN_TCL = {HERE / 'block_pdn.tcl'}\n"
        + f"export IO_CONSTRAINTS = {HERE / 'block_pins.tcl'}\n"
    )
    (destination / "constraint.sdc").write_text(SDC.format(top="MeshBlock", period=period))


def top(destination, netlist, period, lef, lib, grid_rows, grid_columns, channel, margin):
    destination.mkdir(parents=True, exist_ok=True)
    width, height = lef_size(lef)
    check_block_layers(lef)
    edge = DIE_EDGE_UM
    pitch_x, pitch_y, core_w, core_h = grid_layout(width, height, grid_rows, grid_columns, channel, margin)
    origin_x, origin_y = grid_snap(edge + margin), grid_snap(edge + margin, ROW_HEIGHT_UM)
    lines = []
    for i in range(grid_rows):
        for j in range(grid_columns):
            # Block row 0 is the top of the array, as in Gemmini's mesh.
            x = origin_x + j * pitch_x
            y = origin_y + (grid_rows - 1 - i) * pitch_y
            lines.append(f"place_macro -macro_name block_{i}_{j} -location {{{x:.3f} {y:.3f}}} -orientation R0")
    (destination / "blocks.tcl").write_text("\n".join(lines) + "\n")
    die_w, die_h = core_w + 2 * edge, core_h + 2 * edge
    (destination / "config.mk").write_text(
        COMMON
        + "export DESIGN_NAME = Mesh\n"
        + f"export DESIGN_NICKNAME = {destination.name}\n"
        + f"export VERILOG_FILES = {netlist}\n"
        + f"export ADDITIONAL_LEFS = {lef}\n"
        + f"export ADDITIONAL_LIBS = {lib}\n"
        + "export SYNTH_HIERARCHICAL = 0\n"
        + f"export DIE_AREA = 0 0 {die_w:.3f} {die_h:.3f}\n"
        + f"export CORE_AREA = {edge:.3f} {edge:.3f} {edge + core_w:.3f} {edge + core_h:.3f}\n"
        + f"export MACRO_PLACEMENT_TCL = $(dir $(DESIGN_CONFIG))blocks.tcl\n"
        + "export MACRO_PLACE_HALO = 2 2\n"
        + "export PLACE_DENSITY = 0.60\n"
        # Hold is repaired at clock-tree synthesis on estimated parasitics; the margin covers the
        # change to the extracted parasitics of the detailed route on block-to-block paths.
        + "export HOLD_SLACK_MARGIN = 0.02\n"
        # After detailed routing, hold is repaired again on the extracted parasitics, margin 0.
        + f"export POST_DETAIL_ROUTE_TCL = {HERE / 'post_route_hold.tcl'}\n"
        + f"export PDN_TCL = {HERE / 'top_pdn.tcl'}\n"
        + f"export IO_CONSTRAINTS = {HERE / 'top_pins.tcl'}\n"
    )
    (destination / "constraint.sdc").write_text(TOP_SDC.format(period=period, io=HERE / "top_io.tcl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("block")
    b.add_argument("destination", type=Path)
    b.add_argument("netlist", type=Path)
    b.add_argument("period_ns", type=float)
    t = sub.add_parser("top")
    t.add_argument("destination", type=Path)
    t.add_argument("netlist", type=Path)
    t.add_argument("period_ns", type=float)
    t.add_argument("lef", type=Path)
    t.add_argument("lib", type=Path)
    t.add_argument("grid_rows", type=int)
    t.add_argument("grid_columns", type=int)
    t.add_argument("--channel-um", type=float, default=CHANNEL_UM)
    t.add_argument("--margin-um", type=float, default=MARGIN_UM)
    args = parser.parse_args()
    if args.kind == "block":
        block(args.destination.resolve(), args.netlist.resolve(), args.period_ns)
    else:
        top(args.destination.resolve(), args.netlist.resolve(), args.period_ns, args.lef.resolve(),
            args.lib.resolve(), args.grid_rows, args.grid_columns, args.channel_um, args.margin_um)
