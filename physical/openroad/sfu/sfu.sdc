# Die clock: 3.138 ns (the 45 nm die's clock). I/O: 20 % of the period on each side, BUF_X2 driving the inputs,
# 4 x INV_X1 input pins of load on each output (the block's consumer is a register a short wire away).
create_clock -name clk -period 3.138 [get_ports clk]
set_clock_uncertainty 0.05 [get_clocks clk]
set_input_delay 0.628 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay 0.628 -clock clk [all_outputs]
set_driving_cell -lib_cell BUF_X2 -pin Z [delete_from_list [all_inputs] [get_ports clk]]
set_load 0.0064 [all_outputs]
