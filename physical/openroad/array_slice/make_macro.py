"""LEF and three Liberty files for the 4 KiB OpenRAM macro (freepdk45_w64_d512_b1_1rw), written to the folder given.

From the macro's own records: area (47,860 um2, laid out), read data 0.672 ns after the falling clock edge and a period of 1.953 ns at 1.0 V and 25 C (ngspice).
Slow: both times 2.394, our ngspice run of the same bit lines at slow devices, 0.9 V and 125 C over typical (docs/results/one_corner.md). Fast: read data at half the typical delay.
Assumed, since OpenRAM's file does not say: 205.96 um wide (its 259 columns are 182.6), all pins on metal4 along the top edge, 2 fF a pin and 20 fF for the clock,
an output that drives like 1.2 kOhm at typical, no routing below metal5. Energy is not in these files: it is counted by access."""
import sys
W, H, BITS, ADDR = 205.96, 232.4, 64, 9
CORNERS = {"slow": (0.95, 125, 0.672 * 1149 / 480, 1.953 * 1149 / 480, 3.6, 0.080, 0.0), "typ": (1.1, 25, 0.672, 1.953, 1.2, 0.033, 0.0), "fast": (1.25, 0, 0.336, 1.4, 0.8, 0.02, 0.0)}
LOADS = (0.2, 10, 40, 150)


def lef():
    pins = [f"{n}[{i}]" for i in range(BITS) for n in ("din0", "dout0")] + [f"addr0[{i}]" for i in range(ADDR)] + ["csb0", "web0", "clk0"]
    out = ['VERSION 5.7 ;\nBUSBITCHARS "[]" ;\nMACRO sram_512x64\n  CLASS BLOCK ;\n  FOREIGN sram_512x64 0 0 ;\n  SYMMETRY X Y R90 ;\n  SIZE %.3f BY %.3f ;' % (W, H)]
    for i, p in enumerate(pins):
        x = 0.095 + 0.28 * (5 + 5 * i)                       # on metal4 tracks
        out.append(f"  PIN {p}\n    DIRECTION {'OUTPUT' if p.startswith('dout') else 'INPUT'} ;\n    USE {'CLOCK' if p == 'clk0' else 'SIGNAL'} ;\n    PORT\n      LAYER metal4 ;\n"
                   f"      RECT {x - 0.07:.3f} {H - 1.4:.3f} {x + 0.07:.3f} {H:.3f} ;\n    END\n  END {p}")
    for net, first in (("VDD", 4.0), ("VSS", 9.0)):
        rects = "".join(f"      RECT {x / 10:.3f} 4.000 {x / 10 + 0.56:.3f} {H - 4:.3f} ;\n" for x in range(int(first * 10), int((W - 4) * 10), 100))
        out.append(f"  PIN {net}\n    DIRECTION INOUT ;\n    USE {'POWER' if net == 'VDD' else 'GROUND'} ;\n    PORT\n      LAYER metal4 ;\n{rects}    END\n  END {net}")
    out.append("  OBS\n" + "".join(f"    LAYER metal{m} ;\n    RECT 0 0 {W} {H} ;\n" for m in (1, 2, 3)) + f"    LAYER metal4 ;\n    RECT 0 0 {W} 3.6 ;\n  END\nEND sram_512x64\nEND LIBRARY")
    return "\n".join(out) + "\n"


def lib(name):
    v, t, read, period, kohm, setup, hold = CORNERS[name]
    idx = ", ".join(map(str, LOADS))
    delay = ", ".join(f"{read + 0.69 * kohm * c / 1000:.4f}" for c in LOADS); slew = ", ".join(f"{0.029 + 1.4 * kohm * c / 1000:.4f}" for c in LOADS)
    cons = lambda kind, x: f'timing () {{ related_pin : "clk0"; timing_type : {kind}; rise_constraint (scalar) {{ values ("{x}"); }} fall_constraint (scalar) {{ values ("{x}"); }} }}'
    checked = cons("setup_rising", setup) + " " + cons("hold_rising", hold)
    arc = (f'timing () {{ related_pin : "clk0"; timing_type : falling_edge; timing_sense : non_unate; ' + " ".join(f'{k} (LOAD) {{ values ("{x}"); }}' for k, x in
           (("cell_rise", delay), ("cell_fall", delay), ("rise_transition", slew), ("fall_transition", slew))) + " }")
    return f"""library (sram_512x64_{name}) {{
  delay_model : table_lookup; time_unit : "1ns"; voltage_unit : "1V"; current_unit : "1mA"; leakage_power_unit : "1nW"; capacitive_load_unit (1, ff); pulling_resistance_unit : "1kohm";
  nom_process : 1; nom_voltage : {v}; nom_temperature : {t}; default_max_transition : 1.0;
  slew_lower_threshold_pct_rise : 30; slew_upper_threshold_pct_rise : 70; slew_lower_threshold_pct_fall : 30; slew_upper_threshold_pct_fall : 70;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50; output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template (LOAD) {{ variable_1 : total_output_net_capacitance; index_1 ("{idx}"); }}
  type (d) {{ base_type : array; data_type : bit; bit_width : {BITS}; bit_from : {BITS - 1}; bit_to : 0; }}
  type (a) {{ base_type : array; data_type : bit; bit_width : {ADDR}; bit_from : {ADDR - 1}; bit_to : 0; }}
  cell (sram_512x64) {{
    area : {W * H:.1f}; is_macro_cell : true; dont_use : true; dont_touch : true; interface_timing : true;
    pin (clk0) {{ direction : input; clock : true; capacitance : 20; min_period : {period:.3f}; }}
    pin (csb0) {{ direction : input; capacitance : 2; {checked} }}
    pin (web0) {{ direction : input; capacitance : 2; {checked} }}
    bus (addr0) {{ bus_type : a; direction : input; capacitance : 2; {checked} }}
    bus (din0) {{ bus_type : d; direction : input; capacitance : 2; {checked} }}
    bus (dout0) {{ bus_type : d; direction : output; max_capacitance : 150; {arc} }}
  }}
}}
"""


if __name__ == "__main__":
    out = sys.argv[1]
    open(f"{out}/sram.lef", "w").write(lef())
    for c in CORNERS:
        open(f"{out}/sram_{c}.lib", "w").write(lib(c))
