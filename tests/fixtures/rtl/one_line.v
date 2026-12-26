// The same function on one line, with other port names, a reset and a register at the output.
module one_line (input clock, input reset, input signed [7:0] x, input signed [7:0] coeff, input signed [31:0] acc_in, output reg signed [31:0] acc_out);
  always @(posedge clock) if (reset) acc_out <= 0; else acc_out <= acc_in + x * coeff;
endmodule
