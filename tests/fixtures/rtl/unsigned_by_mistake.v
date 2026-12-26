// Wrong on purpose: the operands are not declared signed, so -1 is read as 255.
module unsigned_by_mistake (input [7:0] a, input [7:0] w, input [31:0] c, output [31:0] y);
  assign y = c + a * w;
endmodule
