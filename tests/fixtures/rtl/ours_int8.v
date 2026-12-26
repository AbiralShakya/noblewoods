// The multiply-add of our cell g32 (physical/openroad/number_formats/format_mesh.v), by itself.
module product (input signed [7:0] a, input signed [7:0] b, output signed [15:0] p);
  assign p = a * b;
endmodule

module ours_int8 (input signed [7:0] a, input signed [7:0] w, input signed [31:0] c, output signed [31:0] y);
  wire signed [15:0] p;
  product m (.a(a), .b(w), .p(p));
  assign y = c + p;
endmodule
