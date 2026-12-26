// A vector lane's FP32 multiply-add, vlsr_yours: y = c + a * w, between an operand and a result register, as repro/circuit_corner/fma_lane.sv has CVFPU's.
// vlsr/rtl_part.py sets ADDS_REGISTER = 0 when y already comes straight from a register, which then is the result's.
module lane_cell (input clk, input [95:0] x, output [31:0] y);
  parameter FP = 32;
  localparam ADDS_REGISTER = 1;
  reg [95:0] xr; wire [31:0] r;
  always @(posedge clk) xr <= x;
  vlsr_yours m (.a(xr[31:0]), .w(xr[63:32]), .c(xr[95:64]), .y(r), .clk(clk));
  generate if (ADDS_REGISTER) begin : g_result
    reg [31:0] s; always @(posedge clk) s <= r;
    assign y = s;
  end else begin : g_none assign y = r; end endgenerate
endmodule
