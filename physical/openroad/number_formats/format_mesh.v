// Weight-stationary mesh of ROWS x COLS processing elements, one number format per build (FMT).
//   FMT 0: INT8 x INT8    1: INT4 weight x INT8 activation    2: E2M1 x E2M1 (FP4)    3: E4M3 x E4M3 (FP8)
// Every format accumulates exactly in a W-bit two's complement fixed-point partial sum.
// GEM=1 keeps Gemmini's two dataflows: its weight registers and weight chain are W bits wide because they double as
// output-stationary accumulators. GEM=0 is weight-stationary only: weight registers are as wide as a weight.
// A module of its own so synthesis maps the multiplier before it sees the adder. Written inline, Yosys folds
// b_i + a_i * w into one multiply-add as wide as the sum and builds a W-bit multiplier. synth.sh flattens afterwards.
module smul #(parameter A=8, B=8) (input signed [A-1:0] a, input signed [B-1:0] b, output signed [A+B-1:0] p);
  assign p = a * b;
endmodule

module pe #(parameter FMT=0, W=32, GEM=0, AB=8, WB=8, DW=8) (
  input clk, input signed [AB-1:0] a_i, output reg signed [AB-1:0] a_o,
  input signed [W-1:0] b_i, output reg signed [W-1:0] b_o,
  input [DW-1:0] d_i, output reg [DW-1:0] d_o, input [7:0] ctl_i, output reg [7:0] ctl_o);
  reg [DW-1:0] c1, c2;
  wire load = ctl_i[0], prop = ctl_i[1];
  wire [WB-1:0] w = prop ? c1[WB-1:0] : c2[WB-1:0];
  wire signed [W-1:0] sum;
  generate if (FMT==0 || FMT==1) begin : g_int
    wire signed [WB-1:0] ws = w;
    wire signed [AB+WB-1:0] p;
    smul #(.A(AB),.B(WB)) m (.a(a_i),.b(ws),.p(p));
    assign sum = b_i + p;
  end else if (FMT==2) begin : g_fp4
    // value x 2 is an integer: 0 1 2 3 4 6 8 12
    function [3:0] mag(input [2:0] v); mag = v[2:1]==0 ? {3'b0,v[0]} : ({2'b0,1'b1,v[0]} << (v[2:1]-2'd1)); endfunction
    wire [7:0] p = mag(a_i[2:0]) * mag(w[2:0]);
    wire neg = a_i[3] ^ w[3];
    assign sum = b_i + (({{(W-8){1'b0}},p}) ^ {W{neg}}) + {{(W-1){1'b0}},neg};
  end else begin : g_fp8
    // value x 2^9 is (significand << (max(e,1)-1)), significand 4 bits
    wire [3:0] sa = {|a_i[6:3], a_i[2:0]}, sw = {|w[6:3], w[2:0]};
    wire [3:0] ea = |a_i[6:3] ? a_i[6:3]-4'd1 : 4'd0, ew = |w[6:3] ? w[6:3]-4'd1 : 4'd0;
    wire [4:0] sh = ea + ew;
    wire [7:0] p = sa * sw;
    wire [35:0] al = {28'b0,p} << sh;
    wire neg = a_i[7] ^ w[7];
    assign sum = b_i + (({{(W-36){1'b0}},al}) ^ {W{neg}}) + {{(W-1){1'b0}},neg};
  end endgenerate
  always @(posedge clk) begin
    a_o <= a_i; ctl_o <= ctl_i; b_o <= sum;
    if (load) begin if (prop) c2 <= d_i; else c1 <= d_i; end
    d_o <= prop ? c2 : c1;
  end
endmodule

module format_mesh (clk, a, b, d, ctl, q, dq, ctlq, aq);
  parameter FMT=0, W=32, GEM=0, ROWS=4, COLS=4;
  localparam AB = (FMT==2)?4:8, WB = (FMT==1||FMT==2)?4:8, DW = GEM ? W : WB;
  input clk; input [ROWS*AB-1:0] a; input [COLS*W-1:0] b; input [COLS*DW-1:0] d; input [COLS*8-1:0] ctl;
  output [COLS*W-1:0] q; output [COLS*DW-1:0] dq; output [COLS*8-1:0] ctlq; output [ROWS*AB-1:0] aq;
  genvar r,c;
  wire [AB-1:0] ah [0:ROWS-1][0:COLS]; wire [W-1:0] bv [0:ROWS][0:COLS-1];
  wire [DW-1:0] dv [0:ROWS][0:COLS-1]; wire [7:0] cv [0:ROWS][0:COLS-1];
  generate
    for (r=0;r<ROWS;r=r+1) begin : gr
      assign ah[r][0]=a[r*AB +: AB]; assign aq[r*AB +: AB]=ah[r][COLS];
      for (c=0;c<COLS;c=c+1) begin : gc
        pe #(.FMT(FMT),.W(W),.GEM(GEM),.AB(AB),.WB(WB),.DW(DW)) u (.clk(clk),.a_i(ah[r][c]),.a_o(ah[r][c+1]),
          .b_i(bv[r][c]),.b_o(bv[r+1][c]),.d_i(dv[r][c]),.d_o(dv[r+1][c]),.ctl_i(cv[r][c]),.ctl_o(cv[r+1][c]));
      end
    end
    for (c=0;c<COLS;c=c+1) begin : ge
      assign bv[0][c]=b[c*W +: W]; assign dv[0][c]=d[c*DW +: DW]; assign cv[0][c]=ctl[c*8 +: 8];
      assign q[c*W +: W]=bv[ROWS][c]; assign dq[c*DW +: DW]=dv[ROWS][c]; assign ctlq[c*8 +: 8]=cv[ROWS][c];
    end
  endgenerate
endmodule
