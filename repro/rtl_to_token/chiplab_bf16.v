// The multiplier and the two adder stages of chiplab-research/bf16-fp32-ops, joined as its bench joins them. No registers.
module chiplab_bf16 (input [15:0] a, input [15:0] w, input [31:0] c, output [31:0] y);
  wire [31:0] p, word, rounded; wire special, sign; wire [27:0] sum; wire signed [11:0] lsb;
  a50_bf16_mul mul (.a(a), .b(w), .p(p));
  a50_add32_align add (.a(p), .b(c), .special(special), .special_word(word), .sign(sign), .sum(sum), .lsb_exp(lsb));
  a50_round_pack pack (.sign(sign), .sig(sum), .lsb_exp(lsb), .word(rounded));
  assign y = special ? word : rounded;
endmodule
