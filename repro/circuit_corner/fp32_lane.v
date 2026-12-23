// A vector lane's FP32 fused multiply-add from Berkeley HardFloat 1, between operand and result registers, with R registers inside, synthesized with retiming
// (yosys abc -dff), which moves registers to balance the stages. CVFPU's own extra registers stay where they are placed and did not shorten its period.
module fp32_lane #(parameter R=5) (input clk, input [95:0] x, output reg [31:0] y);
  reg [95:0] xr; always @(posedge clk) xr <= x;
  wire [32:0] ar, br, cr, sr; wire [4:0] f; wire [31:0] s;
  fNToRecFN #(8,24) ra (.in(xr[31:0]), .out(ar)); fNToRecFN #(8,24) rb (.in(xr[63:32]), .out(br)); fNToRecFN #(8,24) rc (.in(xr[95:64]), .out(cr));
  wire [23:0] ma, mb; wire [47:0] mc; wire [5:0] cs; wire signed [9:0] se; wire [4:0] cd; wire [25:0] hi; localparam SB = 47;
  mulAddRecFNToRaw_preMul #(8,24) pre (.control(1'b1), .op(2'b0), .a(ar), .b(br), .c(cr), .roundingMode(3'b0), .mulAddA(ma), .mulAddB(mb), .mulAddC(mc),
    .intermed_compactState(cs), .intermed_sExp(se), .intermed_CDom_CAlignDist(cd), .intermed_highAlignedSigC(hi));
  // registers: one before the product, R-3 between product and wide adder, one before normalize, one before rounding
  reg [95:0] m1; reg [SB-1:0] t1; always @(posedge clk) begin m1 <= {ma, mb, mc}; t1 <= {cs, se, cd, hi}; end
  wire [47:0] p; umul24 mu (.a(m1[95:72]), .b(m1[71:48]), .p(p));
  localparam N = R-3; reg [95:0] m2 [0:N-1]; reg [SB-1:0] t2 [0:N-1]; integer i;
  always @(posedge clk) begin m2[0] <= {p, m1[47:0]}; t2[0] <= t1; for (i=1; i<N; i=i+1) begin m2[i] <= m2[i-1]; t2[i] <= t2[i-1]; end end
  reg [48:0] mr; reg [SB-1:0] ms; always @(posedge clk) begin mr <= {1'b0, m2[N-1][95:48]} + {1'b0, m2[N-1][47:0]}; ms <= t2[N-1]; end
  wire iv, nan, inf, zero, sign; wire signed [9:0] oe; wire [26:0] os;
  mulAddRecFNToRaw_postMul #(8,24) post (.intermed_compactState(ms[SB-1 -: 6]), .intermed_sExp(ms[SB-7 -: 10]), .intermed_CDom_CAlignDist(ms[SB-17 -: 5]),
    .intermed_highAlignedSigC(ms[25:0]), .mulAddResult(mr), .roundingMode(3'b0), .invalidExc(iv), .out_isNaN(nan), .out_isInf(inf), .out_isZero(zero),
    .out_sign(sign), .out_sExp(oe), .out_sig(os));
  reg [41:0] r2; always @(posedge clk) r2 <= {iv,nan,inf,zero,sign,oe,os};
  roundRawFNToRecFN #(8,24,0) rnd (.control(1'b1), .invalidExc(r2[41]), .infiniteExc(1'b0), .in_isNaN(r2[40]), .in_isInf(r2[39]), .in_isZero(r2[38]),
    .in_sign(r2[37]), .in_sExp(r2[36:27]), .in_sig(r2[26:0]), .roundingMode(3'b0), .out(sr), .exceptionFlags(f));
  recFNToFN #(8,24) o (.in(sr), .out(s)); always @(posedge clk) y <= s;
endmodule
module umul24 (input [23:0] a, input [23:0] b, output [47:0] p); assign p = a*b; endmodule
