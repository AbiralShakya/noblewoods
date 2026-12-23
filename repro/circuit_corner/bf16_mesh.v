// Weight-stationary BF16 cells with an FP32 running sum, built from Berkeley HardFloat 1 (Verilog), the arithmetic Gemmini uses.
// Same registers as Gemmini's cell: activation, sum, two 32-bit weight registers, weight chain, control.
// STAGES = registers inside the multiply-add. 2 is the engine's cell: after multiply-and-add, after normalize; rounding ends in the
// sum register. 3 adds one after the operand decode and alignment shift. 4 adds one more between the product and the wide adder.
module bf16_mac #(parameter STAGES=2) (input clk, input [15:0] a, input [15:0] w, input [31:0] b, output [31:0] s);
  wire [16:0] ar, wr; wire [32:0] aw, ww, br, sr; wire [4:0] f2;
  fNToRecFN #(8,8) ra (.in(a), .out(ar)); fNToRecFN #(8,8) rw (.in(w), .out(wr)); fNToRecFN #(8,24) rb (.in(b), .out(br));
  assign aw = {ar, 16'b0}; assign ww = {wr, 16'b0};           // BF16 and FP32 share the exponent, so widening is wiring
  wire [23:0] ma, mb; wire [47:0] mc; wire [5:0] cs; wire signed [9:0] se; wire [4:0] cd; wire [25:0] hi;
  mulAddRecFNToRaw_preMul #(8,24) pre (.control(1'b1), .op(2'b0), .a(aw), .b(ww), .c(br), .roundingMode(3'b0), .mulAddA(ma), .mulAddB(mb), .mulAddC(mc),
    .intermed_compactState(cs), .intermed_sExp(se), .intermed_CDom_CAlignDist(cd), .intermed_highAlignedSigC(hi));
  // the low 16 bits of both widened significands are zero, so the product is 8 x 8 bits
  localparam SB = 6+10+5+26;
  wire [15:0] ma1; wire [47:0] mc1; wire [SB-1:0] st1; wire [15:0] pr, pr2; wire [47:0] mc2; wire [SB-1:0] st2;
  generate if (STAGES>=3) begin : g3
    reg [15:0] r; reg [47:0] c; reg [SB-1:0] t; always @(posedge clk) begin r <= {ma[23:16],mb[23:16]}; c <= mc; t <= {cs,se,cd,hi}; end
    assign ma1=r; assign mc1=c; assign st1=t; end
  else begin : n3 assign ma1={ma[23:16],mb[23:16]}; assign mc1=mc; assign st1={cs,se,cd,hi}; end endgenerate
  umul8 mu (.a(ma1[15:8]), .b(ma1[7:0]), .p(pr));
  generate if (STAGES>=4) begin : g4
    reg [15:0] r; reg [47:0] c; reg [SB-1:0] t; always @(posedge clk) begin r <= pr; c <= mc1; t <= st1; end
    assign pr2=r; assign mc2=c; assign st2=t; end
  else begin : n4 assign pr2=pr; assign mc2=mc1; assign st2=st1; end endgenerate
  reg [48:0] mr; reg [SB-1:0] ms; always @(posedge clk) begin mr <= {1'b0,pr2,32'b0} + {1'b0,mc2}; ms <= st2; end
  wire iv, nan, inf, zero, sign; wire signed [9:0] oe; wire [26:0] os;
  mulAddRecFNToRaw_postMul #(8,24) post (.intermed_compactState(ms[SB-1 -: 6]), .intermed_sExp(ms[SB-7 -: 10]), .intermed_CDom_CAlignDist(ms[SB-17 -: 5]),
    .intermed_highAlignedSigC(ms[25:0]), .mulAddResult(mr), .roundingMode(3'b0), .invalidExc(iv), .out_isNaN(nan), .out_isInf(inf), .out_isZero(zero),
    .out_sign(sign), .out_sExp(oe), .out_sig(os));
  reg [41:0] r2; always @(posedge clk) r2 <= {iv,nan,inf,zero,sign,oe,os};
  roundRawFNToRecFN #(8,24,0) rnd (.control(1'b1), .invalidExc(r2[41]), .infiniteExc(1'b0), .in_isNaN(r2[40]), .in_isInf(r2[39]), .in_isZero(r2[38]),
    .in_sign(r2[37]), .in_sExp(r2[36:27]), .in_sig(r2[26:0]), .roundingMode(3'b0), .out(sr), .exceptionFlags(f2));
  recFNToFN #(8,24) o (.in(sr), .out(s));
endmodule
module umul8 (input [7:0] a, input [7:0] b, output [15:0] p); assign p = a*b; endmodule

module bf16_pe #(parameter STAGES=2) (input clk, input [15:0] a_i, output reg [15:0] a_o, input [31:0] b_i, output reg [31:0] b_o,
                                      input [31:0] d_i, output reg [31:0] d_o, input [7:0] ctl_i, output reg [7:0] ctl_o);
  reg [31:0] c1, c2; wire load = ctl_i[0], prop = ctl_i[1]; wire [31:0] s;
  bf16_mac #(STAGES) m (.clk(clk), .a(a_i), .w(prop ? c1[15:0] : c2[15:0]), .b(b_i), .s(s));
  always @(posedge clk) begin a_o <= a_i; ctl_o <= ctl_i; b_o <= s; if (load) begin if (prop) c2 <= d_i; else c1 <= d_i; end d_o <= prop ? c2 : c1; end
endmodule

module bf16_mesh (clk, a, b, d, ctl, q, dq, ctlq, aq);
  parameter STAGES=2; localparam R=2, C=2;
  input clk; input [R*16-1:0] a; input [C*32-1:0] b, d; input [C*8-1:0] ctl; output [C*32-1:0] q, dq; output [C*8-1:0] ctlq; output [R*16-1:0] aq;
  wire [15:0] ah [0:R-1][0:C]; wire [31:0] bv [0:R][0:C-1], dv [0:R][0:C-1]; wire [7:0] cv [0:R][0:C-1];
  genvar r, c;
  generate
    for (r=0;r<R;r=r+1) begin : gr
      assign ah[r][0]=a[r*16 +: 16]; assign aq[r*16 +: 16]=ah[r][C];
      for (c=0;c<C;c=c+1) begin : gc
        bf16_pe #(STAGES) u (.clk(clk),.a_i(ah[r][c]),.a_o(ah[r][c+1]),.b_i(bv[r][c]),.b_o(bv[r+1][c]),.d_i(dv[r][c]),.d_o(dv[r+1][c]),.ctl_i(cv[r][c]),.ctl_o(cv[r+1][c]));
      end end
    for (c=0;c<C;c=c+1) begin : ge
      assign bv[0][c]=b[c*32 +: 32]; assign dv[0][c]=d[c*32 +: 32]; assign cv[0][c]=ctl[c*8 +: 8];
      assign q[c*32 +: 32]=bv[R][c]; assign dq[c*32 +: 32]=dv[R][c]; assign ctlq[c*8 +: 8]=cv[R][c];
    end
  endgenerate
endmodule
