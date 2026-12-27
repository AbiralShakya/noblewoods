// The two multiply-adds synthesized in every process (docs/results/split_by_node.md). Combinational, between an operand and a result register.
module times8s (input signed [7:0] a, input signed [7:0] b, output signed [15:0] p); assign p = a * b; endmodule
module times8u (input [7:0] a, input [7:0] b, output [15:0] p); assign p = a * b; endmodule

// y = c + a * w, INT8 operands, a 32-bit sum
module int8_add (input signed [7:0] a, w, input signed [31:0] c, output signed [31:0] y);
  wire signed [15:0] p; times8s m (.a(a), .b(w), .p(p)); assign y = c + p;
endmodule

// y = c + a * w, BF16 operands with 8 x 8 bit significands, an FP32 sum, rounded once to nearest even. Subnormals count as zero; a NaN comes out as 7fc00000.
module bf16_add (input [15:0] a, w, input [31:0] c, output [31:0] y);
  wire [15:0] p; times8u m (.a({1'b1, a[6:0]}), .b({1'b1, w[6:0]}), .p(p));
  wire az = a[14:7] == 0, wz = w[14:7] == 0, cz = c[30:23] == 0;
  wire signed [10:0] pe = $signed({3'b0, a[14:7]}) + $signed({3'b0, w[14:7]}) - 11'sd127 + $signed({10'b0, p[15]});
  wire pz = az | wz | (pe <= 0), ps = a[15] ^ w[15];
  wire [30:0] pm = pz ? 31'b0 : {pe[7:0], p[15] ? p[14:0] : {p[13:0], 1'b0}, 8'b0};       // the product is exact in FP32
  wire [30:0] cm = cz ? 31'b0 : c[30:0];
  wire big = pm >= cm;
  wire [30:0] l = big ? pm : cm, s = big ? cm : pm; wire ls = big ? ps : c[31], ss = big ? c[31] : ps;
  wire [7:0] d = l[30:23] - s[30:23];
  wire [26:0] lm = {|l[30:23], l[22:0], 3'b0}, sf = {|s[30:23], s[22:0], 3'b0};
  wire [26:0] sh = d > 26 ? 27'b0 : sf >> d;
  wire lost = d > 26 ? |sf : |(sf & ~(27'h7ffffff << d));
  wire [26:0] sm = {sh[26:1], sh[0] | lost};
  wire [27:0] t = (ls ^ ss) ? {1'b0, lm} - {1'b0, sm} : {1'b0, lm} + {1'b0, sm};
  reg [4:0] z; integer i;
  always @* begin z = 0; for (i = 0; i < 27; i = i + 1) if (t[i]) z = 5'd26 - i[4:0]; end
  wire [26:0] n = t[27] ? {t[27:2], t[1] | t[0]} : t[26:0] << z;
  wire signed [10:0] ne = $signed({3'b0, l[30:23]}) + (t[27] ? 11'sd1 : -$signed({6'b0, z}));
  wire up = n[2] & (n[1] | n[0] | n[3]);
  wire [24:0] r = {1'b0, n[26:3]} + {24'b0, up};
  wire signed [10:0] re = ne + $signed({10'b0, r[24]});
  wire pinf = (&a[14:7]) | (&w[14:7]) | (!(az | wz) && pe >= 255), cinf = &c[30:23];
  wire nan = ((&a[14:7]) & ((|a[6:0]) | wz)) | ((&w[14:7]) & ((|w[6:0]) | az)) | (cinf & (|c[22:0])) | (pinf & cinf & (ps ^ c[31]));
  assign y = nan ? 32'h7fc00000 : pinf ? {ps, 31'h7f800000} : cinf ? {c[31], 31'h7f800000} : t == 0 ? {ls & ss, 31'b0} : re >= 255 ? {ls, 31'h7f800000} : re <= 0 ? {ls, 31'b0} :
             {ls, re[7:0], r[24] ? r[23:1] : r[22:0]};
endmodule

module int8_mac (input clk, input [47:0] x, output reg [31:0] y);
  reg [47:0] r; wire [31:0] s; int8_add m (.a(r[7:0]), .w(r[15:8]), .c(r[47:16]), .y(s)); always @(posedge clk) begin r <= x; y <= s; end
endmodule
module bf16_mac (input clk, input [63:0] x, output reg [31:0] y);
  reg [63:0] r; wire [31:0] s; bf16_add m (.a(r[15:0]), .w(r[31:16]), .c(r[63:32]), .y(s)); always @(posedge clk) begin r <= x; y <= s; end
endmodule
