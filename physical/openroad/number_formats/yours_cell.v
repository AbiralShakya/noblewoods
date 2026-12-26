// The cell of format_mesh.v (GEM = 1: Gemmini's registers) around somebody's multiply-add, vlsr_yours: y = c + a * w.
// vlsr/rtl_part.py puts format_mesh below it. ADDS_REGISTER = 0 when y already comes straight from a register, which then is the sum's.
module pe #(parameter FMT=0, W=32, GEM=1, AB=8, WB=8, DW=32) (
  input clk, input signed [AB-1:0] a_i, output reg signed [AB-1:0] a_o,
  input signed [W-1:0] b_i, output [W-1:0] b_o,
  input [DW-1:0] d_i, output reg [DW-1:0] d_o, input [7:0] ctl_i, output reg [7:0] ctl_o);
  localparam ADDS_REGISTER = 1;
  reg [DW-1:0] c1, c2;
  wire load = ctl_i[0], prop = ctl_i[1];
  wire [WB-1:0] w = prop ? c1[WB-1:0] : c2[WB-1:0];
  wire [W-1:0] sum;
  vlsr_yours m (.a(a_i), .w(w), .c(b_i), .y(sum), .clk(clk));
  generate if (ADDS_REGISTER) begin : g_sum
    reg [W-1:0] s; always @(posedge clk) s <= sum;
    assign b_o = s;
  end else begin : g_none assign b_o = sum; end endgenerate
  always @(posedge clk) begin
    a_o <= a_i; ctl_o <= ctl_i;
    if (load) begin if (prop) c2 <= d_i; else c1 <= d_i; end
    d_o <= prop ? c2 : c1;
  end
endmodule

