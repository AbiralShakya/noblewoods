// A slice of a weight-stationary BF16 array with everything that feeds it: R rows, C columns (even), LR rows of weights a clock, FP32 sums.
// The BF16 twin of ../array_slice/slice.v (X = 0, no registers beside the macros): the same parts under the same names, so that the same flow and scripts serve both.
//
// S registers inside the multiply-add; the sum register is one more, so a sum takes H = S + 1 clocks a row (2 and 3 in the engine's cell).
// Clocks, counted at registers. ctl (the read of vector m of tile k) is held after edge 0:
//   macro read of column pair p    edge 2p + 1,  at the top of column c at c + 2
//   cell (r, c) takes its operands edge H r + c + 3, its sum is out at H r + c + 2 + H; the swap bit runs a clock ahead
//   sums back in the macro         edge 2p + H R + 4, so a sum is written H R + 3 clocks after it was read: 195 for 64 rows and H = 3, odd, so a read and a
//                                  write in one clock differ in the lowest bit of the vector's number
//   activations                    enter at edge 2; row r waits H r + 1 clocks
//   weights of group g             lane i and column c take c + H i + 1 registers, then the bus down column c
// NB macros for two columns: 2, one bank reads while the other writes, is all that BF16 at full rate needs and what today's ports give; 4 is the doubled ports
// (the bank is the two lowest bits of the vector's number; the upper one arrives as the address bit above the macro's nine).
`ifndef GATE_MAX
`define GATE_MAX 4096
`endif

module icg (input clk, input en, output g);
`ifdef SYNTH
  (* keep *) CLKGATE_X1 u (.CK(clk), .E(en), .GCK(g));
`else
  reg q; always @(clk or en) if (!clk) q = en;
  assign g = clk & q;
`endif
endmodule

module umul8 (input [7:0] a, input [7:0] b, output [15:0] p); assign p = a*b; endmodule

// BF16 x BF16 + FP32, rounded once to FP32, on Berkeley HardFloat 1: bf16_mac of ../../../repro/circuit_corner/bf16_mesh.v with a gated clock a stage and the sum register inside.
// S = 2: registers after multiply-and-add and after normalize. S = 3: one more after the operand decode and alignment shift. ck[0] clocks the first register, ck[S] the sum's.
module bf_mac #(parameter S = 2) (input [S:0] ck, input [15:0] a, input [15:0] w, input [31:0] b, output reg [31:0] q);
  wire [16:0] ar, wr; wire [32:0] aw, ww, br, sr; wire [4:0] f2; wire [31:0] s;
  fNToRecFN #(8,8) ra (.in(a), .out(ar)); fNToRecFN #(8,8) rw (.in(w), .out(wr)); fNToRecFN #(8,24) rb (.in(b), .out(br));
  assign aw = {ar, 16'b0}; assign ww = {wr, 16'b0};           // BF16 and FP32 share the exponent, so widening is wiring
  wire [23:0] ma, mb; wire [47:0] mc; wire [5:0] cs; wire signed [9:0] se; wire [4:0] cd; wire [25:0] hi;
  mulAddRecFNToRaw_preMul #(8,24) pre (.control(1'b1), .op(2'b0), .a(aw), .b(ww), .c(br), .roundingMode(3'b0), .mulAddA(ma), .mulAddB(mb), .mulAddC(mc),
    .intermed_compactState(cs), .intermed_sExp(se), .intermed_CDom_CAlignDist(cd), .intermed_highAlignedSigC(hi));
  localparam SB = 6+10+5+26;
  wire [15:0] ma1; wire [47:0] mc1; wire [SB-1:0] st1; wire [15:0] pr;
  generate if (S >= 3) begin : g3
    reg [15:0] r; reg [47:0] c; reg [SB-1:0] t; always @(posedge ck[0]) begin r <= {ma[23:16],mb[23:16]}; c <= mc; t <= {cs,se,cd,hi}; end
    assign ma1=r; assign mc1=c; assign st1=t; end
  else begin : n3 assign ma1={ma[23:16],mb[23:16]}; assign mc1=mc; assign st1={cs,se,cd,hi}; end endgenerate
  umul8 mu (.a(ma1[15:8]), .b(ma1[7:0]), .p(pr));             // the low 16 bits of both widened significands are zero
  reg [48:0] mr; reg [SB-1:0] ms; always @(posedge ck[S-2]) begin mr <= {1'b0,pr,32'b0} + {1'b0,mc1}; ms <= st1; end
  wire iv, nan, inf, zero, sign; wire signed [9:0] oe; wire [26:0] os;
  mulAddRecFNToRaw_postMul #(8,24) post (.intermed_compactState(ms[SB-1 -: 6]), .intermed_sExp(ms[SB-7 -: 10]), .intermed_CDom_CAlignDist(ms[SB-17 -: 5]),
    .intermed_highAlignedSigC(ms[25:0]), .mulAddResult(mr), .roundingMode(3'b0), .invalidExc(iv), .out_isNaN(nan), .out_isInf(inf), .out_isZero(zero),
    .out_sign(sign), .out_sExp(oe), .out_sig(os));
  reg [41:0] r2; always @(posedge ck[S-1]) r2 <= {iv,nan,inf,zero,sign,oe,os};
  roundRawFNToRecFN #(8,24,0) rnd (.control(1'b1), .invalidExc(r2[41]), .infiniteExc(1'b0), .in_isNaN(r2[40]), .in_isInf(r2[39]), .in_isZero(r2[38]),
    .in_sign(r2[37]), .in_sExp(r2[36:27]), .in_sig(r2[26:0]), .roundingMode(3'b0), .out(sr), .exceptionFlags(f2));
  recFNToFN #(8,24) o (.in(sr), .out(s));
  always @(posedge ck[S]) q <= s;
endmodule

// a_i and v_i arrive together; each register of the multiply-add is clocked only when a sum is in front of it
module cell_ws #(parameter S = 2) (input clk, input [15:0] a_i, input v_i, input s_i, input [31:0] b_i, input [15:0] w_i, input we_i,
                output reg [15:0] a_o, output reg v_o, output reg s_o, output [31:0] b_o, output reg we_o);
  reg [15:0] use_w, shadow; reg [S-1:0] vd;                   // vd[k]: v_i, k + 1 clocks later
  wire [S:0] ck; wire cs, cw; genvar k;
  icg gs (.clk(clk), .en(s_i), .g(cs)); icg gw (.clk(clk), .en(we_i), .g(cw)); icg gv (.clk(clk), .en(v_i), .g(ck[0]));
  generate for (k = 1; k <= S; k = k + 1) begin : g_k icg gd (.clk(clk), .en(vd[k-1]), .g(ck[k])); end endgenerate
  always @(posedge clk) begin s_o <= s_i; we_o <= we_i; vd <= {vd[S-2:0], v_i}; end
  always @(*) v_o = vd[0];
  always @(posedge ck[0]) a_o <= a_i;
  always @(posedge cs) use_w <= shadow;
  always @(posedge cw) shadow <= w_i;
  bf_mac #(S) m (.ck(ck), .a(a_i), .w(use_w), .b(b_i), .q(b_o));
endmodule

module bank_mux #(parameter N = 64) (input [N-1:0] a, input [N-1:0] b, input s, output [N-1:0] y);
`ifdef SYNTH
  genvar i; generate for (i = 0; i < N; i = i + 1) begin : g_b (* keep *) MUX2_X2 m (.A(a[i]), .B(b[i]), .S(s), .Z(y[i])); end endgenerate
`else
  assign y = s ? b : a;
`endif
endmodule

module greg #(parameter N = 8) (input clk, input en, input [N-1:0] d, output reg [N-1:0] q);
  genvar n;
  generate for (n = 0; n < N; n = n + `GATE_MAX) begin : g_n
    localparam T = n + `GATE_MAX > N ? N : n + `GATE_MAX;
    wire g; icg u (.clk(clk), .en(en), .g(g));
    always @(posedge g) q[T-1:n] <= d[T-1:n];
  end endgenerate
endmodule

// Activation skew: row r waits H r + 1 clocks. Stage k of eight rows shares a gate.
module feeder #(parameter R = 64, H = 3) (input clk, input [R*16-1:0] act, input [H*(R-1):0] vh, output [R*16-1:0] a);
  genvar q, k, r;
  generate for (q = 0; q < R/8; q = q + 1) begin : g_q
    for (k = 0; k <= H*(8*q + 7); k = k + 1) begin : g_k
      localparam LO = (k + H - 1)/H > 8*q ? (k + H - 1)/H : 8*q;   // rows of this group that reach stage k
      localparam N = 8*q + 8 - LO;
      wire [N*16-1:0] d, z;
      greg #(N*16) u (.clk(clk), .en(vh[k]), .d(d), .q(z));
      for (r = LO; r < 8*q + 8; r = r + 1) begin : g_r
        if (k == 0) assign d[(r-LO)*16 +: 16] = act[r*16 +: 16];
        else begin : g_p
          localparam PLO = (k + H - 2)/H > 8*q ? (k + H - 2)/H : 8*q;
          assign d[(r-LO)*16 +: 16] = g_q[q].g_k[k-1].z[(r-PLO)*16 +: 16];
        end
        if (k == H*r) assign a[r*16 +: 16] = z[(r-LO)*16 +: 16];
      end
    end
  end endgenerate
endmodule

// Weight skew of one column: lane i waits COL + H i + 1 clocks
module wskew #(parameter LR = 8, COL = 0, H = 3) (input clk, input [LR*16-1:0] d, input [COL+H*(LR-1):0] wv, output [LR*16-1:0] q);
  genvar k, i;
  generate for (k = 0; k <= COL + H*(LR-1); k = k + 1) begin : g_k
    localparam LO = k > COL ? (k - COL + H - 1)/H : 0;
    localparam N = LR - LO;
    wire [N*16-1:0] x, z;
    greg #(N*16) u (.clk(clk), .en(wv[k]), .d(x), .q(z));
    if (k == 0) assign x = d;
    else begin : g_p localparam PLO = k - 1 > COL ? (k - 1 - COL + H - 1)/H : 0; assign x = g_k[k-1].z[(LO-PLO)*16 +: N*16]; end
    for (i = LO; i < LR; i = i + 1) begin : g_i if (k == COL + H*i) assign q[i*16 +: 16] = z[(i-LO)*16 +: 16]; end
  end endgenerate
endmodule

module slice #(parameter R = 64, C = 4, LR = 8, NB = 2, S = 2) (clk, act, v, s, wr, first, addr, bank, wdat, wv, wg, drain, drain_v, clash);
  localparam P = C/2, H = S + 1, AW = NB == 4 ? 10 : 9, L = H*R + 3, WL = C + H*(LR-1);
  input clk;
  input [R*16-1:0] act;                                      // one vector, registered at edge 2
  input v, s, wr, first, bank; input [AW-1:0] addr;          // ctl, registered at edge 0. wr: a real tile, computed and written back
  input [LR*C*16-1:0] wdat; input wv; input [2:0] wg;        // weights, wv and wg one clock ahead of wdat
  output [C*32-1:0] drain; output [P-1:0] drain_v; output clash;
  genvar r, c, p, a, i;

  // ---- control
  localparam CW = AW + 5;
  reg [CW-1:0] ctl [0:2*P-2];                                // {v, s, wr, first, bank, addr}
  integer n;
  always @(posedge clk) begin ctl[0] <= {v, s, wr, first, bank, addr}; for (n = 1; n < 2*P-1; n = n + 1) ctl[n] <= ctl[n-1]; end
  reg [AW+1:0] line [0:L-2]; reg [AW+1:0] wctl [0:2*P-2];    // write control: {real, bank, addr} L clocks later
  wire real0 = ctl[0][CW-1] & ctl[0][CW-3];
  always @(posedge clk) begin
    line[0] <= {real0, ctl[0][AW:0]};
    for (n = 1; n < L-1; n = n + 1) line[n] <= line[n-1];
    wctl[0] <= line[L-2]; for (n = 1; n < 2*P-1; n = n + 1) wctl[n] <= wctl[n-1];
  end
  wire same; generate if (NB == 4) assign same = ctl[0][AW:AW-1] == wctl[0][AW:AW-1]; else assign same = ctl[0][AW] == wctl[0][AW]; endgenerate
  assign clash = ctl[0][CW-1] & wctl[0][AW+1] & same;
  reg [H*(R-1)+1:0] vh, sh;                                  // travels with the rows
  always @(posedge clk) begin vh <= {vh[H*(R-1):0], real0}; sh <= {sh[H*(R-1):0], real0 & ctl[0][CW-2]}; end

  // ---- activations
  wire [R*16-1:0] ain;
  feeder #(R, H) feed (.clk(clk), .act(act), .vh(vh[H*(R-1):0]), .a(ain));

  // ---- weights: skew, bus, and a write enable that walks along each row
  reg [WL-1:0] wvh; reg [2:0] gh [0:H*(LR-1)];
  always @(posedge clk) begin wvh <= {wvh[WL-2:0], wv}; gh[0] <= wg; for (n = 1; n <= H*(LR-1); n = n + 1) gh[n] <= gh[n-1]; end
  wire [LR*16-1:0] wbus [0:C-1];
  reg [R-1:0] we0;
  generate
    for (c = 0; c < C; c = c + 1) begin : g_ws
      wire [LR*16-1:0] col;
      for (i = 0; i < LR; i = i + 1) begin : g_l assign col[i*16 +: 16] = wdat[(i*C + c)*16 +: 16]; end
      wskew #(.LR(LR), .COL(c), .H(H)) load (.clk(clk), .d(col), .wv(wvh[c+H*(LR-1):0]), .q(wbus[c]));
    end
    for (r = 0; r < R; r = r + 1) begin : g_we
      always @(posedge clk) we0[r] <= wvh[H*(r % LR)] & (gh[H*(r % LR)] == r / LR);
    end
  endgenerate

  // ---- mesh
  wire [15:0] ah [0:R-1][0:C]; wire vhz [0:R-1][0:C]; wire shz [0:R-1][0:C]; wire wez [0:R-1][0:C]; wire [31:0] bv [0:R][0:C-1];
  generate for (r = 0; r < R; r = r + 1) begin : g_r
    assign ah[r][0] = ain[r*16 +: 16]; assign vhz[r][0] = vh[H*r+1]; assign shz[r][0] = sh[H*r]; assign wez[r][0] = we0[r];
    for (c = 0; c < C; c = c + 1) begin : g_c
      cell_ws #(S) pe (.clk(clk), .a_i(ah[r][c]), .v_i(vhz[r][c]), .s_i(shz[r][c]), .b_i(bv[r][c]), .w_i(wbus[c][(r % LR)*16 +: 16]), .we_i(wez[r][c]),
                       .a_o(ah[r][c+1]), .v_o(vhz[r][c+1]), .s_o(shz[r][c+1]), .b_o(bv[r+1][c]), .we_o(wez[r][c+1]));
    end
  end endgenerate

  // ---- sums
  generate for (p = 0; p < P; p = p + 1) begin : g_s
    wire rd = ctl[2*p][CW-1], we = wctl[2*p][AW+1], rbank = ctl[2*p][AW], wbank = wctl[2*p][AW];
    wire [8:0] ra = ctl[2*p][8:0], wa = wctl[2*p][8:0];
    wire [63:0] dout [0:NB-1]; wire [63:0] sel; wire [63:0] cap, wd; wire [31:0] low, top0, top1; reg r1, f1, b1, r2, f2;
    for (a = 0; a < NB; a = a + 1) begin : g_a
      wire hr, hw;
      if (NB == 4) begin : g_e assign hr = rd & {ctl[2*p][AW-1], rbank} == a; assign hw = we & {wctl[2*p][AW-1], wbank} == a; end
      else begin : g_e assign hr = rd & rbank == a; assign hw = we & wbank == a; end
      sram_512x64 mem (.clk0(clk), .csb0(~(hr | hw)), .web0(~hw), .addr0(hw ? wa : ra), .din0(wd), .dout0(dout[a]));
    end
    if (NB == 4) begin : g_m                                 // even and odd bank of each half beside each other, then the halves
      wire [63:0] y0, y1; reg h1; always @(posedge clk) h1 <= ctl[2*p][AW-1];
      bank_mux #(64) mux (.a(dout[0]), .b(dout[1]), .s(b1), .y(y0)); bank_mux #(64) mux_h (.a(dout[2]), .b(dout[NB-1]), .s(b1), .y(y1));
      bank_mux #(64) half (.a(y0), .b(y1), .s(h1), .y(sel));
    end else begin : g_m bank_mux #(64) mux (.a(dout[0]), .b(dout[1]), .s(b1), .y(sel)); end
    always @(posedge clk) begin r1 <= rd; f1 <= ctl[2*p][CW-4]; b1 <= rbank; r2 <= r1; f2 <= f1; end
    greg #(64) u_drain (.clk(clk), .en(r1 & f1), .d(sel), .q(cap)); assign drain_v[p] = r2 & f2;
    greg #(32) u_top0 (.clk(clk), .en(r1), .d(sel[31:0] & {32{~f1}}), .q(top0));       // the return wire up the column ends here
    greg #(32) u_hold (.clk(clk), .en(r1), .d(sel[63:32]), .q(low));
    greg #(32) u_top1 (.clk(clk), .en(r2), .d(low & {32{~f2}}), .q(top1));
    assign bv[0][2*p] = top0; assign bv[0][2*p+1] = top1;
    assign drain[p*64 +: 64] = cap;
    wire [31:0] even; reg [H-2:0] ed;                        // the even column waits a clock for the odd one
    if (H > 2) begin : g_d always @(posedge clk) ed <= {ed[H-3:0], vhz[R-1][2*p+1]}; end else begin : g_d always @(posedge clk) ed <= vhz[R-1][2*p+1]; end
    greg #(32) u_even (.clk(clk), .en(ed[H-2]), .d(bv[R][2*p]), .q(even));
    assign wd = {bv[R][2*p+1], even};
  end endgenerate
endmodule
