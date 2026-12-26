// The same function in three clocks: operands, product, sum. A new operation every clock.
module three_registers (input clk, input signed [7:0] a, input signed [7:0] w, input signed [31:0] c, output reg signed [31:0] y);
  reg signed [7:0] a1, w1; reg signed [31:0] c1, c2; reg signed [15:0] p;
  always @(posedge clk) begin
    a1 <= a; w1 <= w; c1 <= c;
    p <= a1 * w1; c2 <= c1;
    y <= c2 + p;
  end
endmodule
