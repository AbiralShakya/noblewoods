// A slice of a weight-stationary INT8 array with everything that feeds it, in synthesizable form: R rows, C columns (even), LR rows of weights a clock.
// The clock-level original is repro/architecture_review/rtl/array_top.sv; this has registers where that has rings, and an SRAM where that has a memory.
//
// This copy adds a second home for the sums, far from the array: F registers each way between the feet of the columns and two macros a column pair (docs/results/sums_in_shared_sram.md).
//   far read of column pair p      edge 2p + 1 - F, so its request comes F clocks before ctl; then F registers, the first beside the macros, the last one's wire ends at the feet
//   far sums back in the macro     edge 2p + R + 4 + F (X = 0): R + 3 + 2F clocks after they were read
// A tile says with ctl whether its sums are far. The local macro keeps its own times.
// Clocks, counted at registers. ctl (the read of vector m of tile k) is held after edge 0. X = 1 has a register on each side of the macros, X = 0 none:
//   macro read of column pair p    edge 2p + 1,  at the top of column c at c + 2 + X
//   cell (r, c) adds               edge r + c + 3 + X; the swap bit runs a clock ahead, so a new weight is in place for a tile's first vector
//   sums back in the macro         edge 2p + R + 4 + 2 X, so a sum is written R + 3 (X = 0) or R + 5 clocks after it was read. The two columns that share a word
//                                  are a clock apart: 32 bits wait on the way in and 32 on the way out. An odd distance lets two banks, chosen by the lowest bit
//                                  of the vector's number, take a read and a write in every clock.
//   activations                    enter at edge 2 + X
//   weights of group g             enter at edge (k - 1) P + 1 + X + g (LR + 1), lane i and column c take c + i registers more, then the bus down column c
// A = 1: one macro for two columns, a read or a write a clock. A = 2: two macros, even and odd vectors, one reads while the other writes.

module smul (input signed [7:0] a, input signed [7:0] b, output signed [15:0] p);   // apart, so that synthesis does not build it 32 bits wide
  assign p = a * b;
endmodule

module icg (input clk, input en, output g);
`ifdef SYNTH
  (* keep *) CLKGATE_X1 u (.CK(clk), .E(en), .GCK(g));
`else
  reg q; always @(clk or en) if (!clk) q = en;
  assign g = clk & q;
`endif
endmodule

module cell_ws (input clk, input signed [7:0] a_i, input v_i, input s_i, input signed [31:0] b_i, input [7:0] w_i, input we_i,
                output reg signed [7:0] a_o, output reg v_o, output reg s_o, output reg signed [31:0] b_o, output reg we_o);
  reg signed [7:0] use_w, shadow;
  wire cv, cs, cw;
  icg gv (.clk(clk), .en(v_i), .g(cv)); icg gs (.clk(clk), .en(s_i), .g(cs)); icg gw (.clk(clk), .en(we_i), .g(cw));
  wire signed [15:0] p;
  smul m (.a(a_i), .b(use_w), .p(p));
  always @(posedge clk) begin v_o <= v_i; s_o <= s_i; we_o <= we_i; end
  always @(posedge cv) begin a_o <= a_i; b_o <= b_i + p; end
  always @(posedge cs) use_w <= shadow;
  always @(posedge cw) shadow <= w_i;
endmodule

// Bank select: one multiplexer a bit, a module of its own so that the floorplan can set it beside the macros
module bank_mux #(parameter N = 64) (input [N-1:0] a, input [N-1:0] b, input s, output [N-1:0] y);
`ifdef SYNTH
  genvar i; generate for (i = 0; i < N; i = i + 1) begin : g_b (* keep *) MUX2_X2 m (.A(a[i]), .B(b[i]), .S(s), .Z(y[i])); end endgenerate
`else
  assign y = s ? b : a;
`endif
endmodule

// N-bit register behind clock gates of at most GATE_MAX flip-flops each. The tool does not buffer behind a gate, so in a tall block a large one is late.
`ifndef GATE_MAX
`define GATE_MAX 4096
`endif
module greg #(parameter N = 8) (input clk, input en, input [N-1:0] d, output reg [N-1:0] q);
  genvar n;
  generate for (n = 0; n < N; n = n + `GATE_MAX) begin : g_n
    localparam H = n + `GATE_MAX > N ? N : n + `GATE_MAX;
    wire g; icg u (.clk(clk), .en(en), .g(g));
    always @(posedge g) q[H-1:n] <= d[H-1:n];
  end endgenerate
endmodule

// Activation skew: row r waits r + 1 clocks. Stage k of eight rows shares a gate.
module feeder #(parameter R = 64) (input clk, input [R*8-1:0] act, input [R-1:0] vh, output [R*8-1:0] a);
  genvar q, k, r;
  generate for (q = 0; q < R/8; q = q + 1) begin : g_q
    for (k = 0; k < 8*q + 8; k = k + 1) begin : g_k
      localparam LO = k > 8*q ? k : 8*q;                     // rows of this group that reach stage k
      localparam N = 8*q + 8 - LO;
      wire [N*8-1:0] d, z;
      greg #(N*8) u (.clk(clk), .en(vh[k]), .d(d), .q(z));
      for (r = LO; r < 8*q + 8; r = r + 1) begin : g_r
        if (k == 0) assign d[(r-LO)*8 +: 8] = act[r*8 +: 8];
        else begin : g_p
          localparam PLO = k - 1 > 8*q ? k - 1 : 8*q;
          assign d[(r-LO)*8 +: 8] = g_q[q].g_k[k-1].z[(r-PLO)*8 +: 8];
        end
        if (k == r) assign a[r*8 +: 8] = z[(r-LO)*8 +: 8];
      end
    end
  end endgenerate
endmodule

// Weight skew of one column: lane i waits COL + i + 1 clocks. Stages 0 to COL hold every lane and share gates; lane i has i more.
module wskew #(parameter LR = 8, COL = 0) (input clk, input [LR*8-1:0] d, input [COL+LR-1:0] wv, output [LR*8-1:0] q);
  genvar k, i;
  generate for (k = 0; k < COL + LR; k = k + 1) begin : g_k
    localparam LO = k > COL ? k - COL : 0;
    localparam N = LR - LO;
    wire [N*8-1:0] x, z;
    greg #(N*8) u (.clk(clk), .en(wv[k]), .d(x), .q(z));
    if (k == 0) assign x = d;
    else begin : g_p localparam PLO = k - 1 > COL ? k - 1 - COL : 0; assign x = g_k[k-1].z[(LO-PLO)*8 +: N*8]; end
    if (k >= COL) assign q[(k-COL)*8 +: 8] = z[7:0];        // lane k - COL leaves here
  end endgenerate
endmodule

module slice #(parameter R = 64, C = 8, LR = 8, A = 1, X = 0, F = 1) (clk, act, v, s, wr, first, addr, bank, far, frd, faddr, fbank, wdat, wv, wg, drain, drain_v, clash);
  localparam P = C/2, G = R/LR;
  input clk;
  input [R*8-1:0] act;                                       // one vector, registered at edge 2 + X
  input v, s, wr, first, bank; input [8:0] addr;             // ctl, registered at edge 0. wr: a real tile, computed and written back
  input far, frd, fbank; input [8:0] faddr;                  // far: these sums live far away. frd, faddr, fbank: their read, F clocks ahead of ctl
  input [LR*C*8-1:0] wdat; input wv; input [2:0] wg;         // weights, wv and wg one clock ahead of wdat
  output [C*32-1:0] drain; output [P-1:0] drain_v; output clash;
  genvar r, c, p, a, i;

  // ---- control
  reg [14:0] ctl [0:2*P-2];                                  // {far, v, s, wr, first, bank, addr}
  reg [10:0] fctl [0:2*P-2];                                 // {read, bank, addr} of the far macros
  integer n;
  always @(posedge clk) begin fctl[0] <= {frd, fbank, faddr}; for (n = 1; n < 2*P-1; n = n + 1) fctl[n] <= fctl[n-1]; ctl[0] <= {far, v, s, wr, first, bank, addr}; for (n = 1; n < 2*P-1; n = n + 1) ctl[n] <= ctl[n-1]; end
  reg [11:0] line [0:R+1+2*X]; reg [11:0] wctl [0:2*P-2]; reg [10:0] fline [0:F-1]; reg [10:0] fwctl [0:2*P-2];         // write control: {real, bank, addr} R + 5 clocks later
  always @(posedge clk) begin
    line[0] <= {ctl[0][14], ctl[0][13] & ctl[0][11], ctl[0][9:0]};
    for (n = 1; n < R+2+2*X; n = n + 1) line[n] <= line[n-1];
    wctl[0] <= line[R+1+2*X]; for (n = 1; n < 2*P-1; n = n + 1) wctl[n] <= wctl[n-1];
    fline[0] <= {line[R+1+2*X][11] & line[R+1+2*X][10], line[R+1+2*X][9:0]}; for (n = 1; n < F; n = n + 1) fline[n] <= fline[n-1];
    fwctl[0] <= fline[F-1]; for (n = 1; n < 2*P-1; n = n + 1) fwctl[n] <= fwctl[n-1];
  end
  assign clash = (ctl[0][13] & ~ctl[0][14] & wctl[0][10] & ~wctl[0][11] & (A == 1 || ctl[0][9] == wctl[0][9])) | (fctl[0][10] & fwctl[0][10] & fctl[0][9] == fwctl[0][9]);
  reg [R:0] vh, sh; reg v1, s1;                              // travels with the rows
  always @(posedge clk) begin v1 <= ctl[0][13] & ctl[0][11]; s1 <= ctl[0][13] & ctl[0][11] & ctl[0][12]; vh <= {vh[R-1:0], X ? v1 : ctl[0][13] & ctl[0][11]}; sh <= {sh[R-1:0], X ? s1 : ctl[0][13] & ctl[0][11] & ctl[0][12]}; end

  // ---- activations
  wire [R*8-1:0] ain;
  feeder #(R) feed (.clk(clk), .act(act), .vh(vh[R-1:0]), .a(ain));

  // ---- weights: skew, bus, and a write enable that walks along each row
  reg [C+LR-2:0] wvh; reg [2:0] gh [0:LR-1];
  always @(posedge clk) begin wvh <= {wvh[C+LR-3:0], wv}; gh[0] <= wg; for (n = 1; n < LR; n = n + 1) gh[n] <= gh[n-1]; end
  wire [LR*8-1:0] wbus [0:C-1];
  reg [R-1:0] we0;
  generate
    for (c = 0; c < C; c = c + 1) begin : g_ws
      wire [LR*8-1:0] col;
      for (i = 0; i < LR; i = i + 1) begin : g_l assign col[i*8 +: 8] = wdat[(i*C + c)*8 +: 8]; end
      wskew #(.LR(LR), .COL(c)) load (.clk(clk), .d(col), .wv(wvh[c+LR-1:0]), .q(wbus[c]));
    end
    for (r = 0; r < R; r = r + 1) begin : g_we
      always @(posedge clk) we0[r] <= wvh[r % LR] & (gh[r % LR] == r / LR);
    end
  endgenerate

  // ---- mesh
  wire [7:0] ah [0:R-1][0:C]; wire vhz [0:R-1][0:C]; wire shz [0:R-1][0:C]; wire wez [0:R-1][0:C]; wire [31:0] bv [0:R][0:C-1];
  generate for (r = 0; r < R; r = r + 1) begin : g_r
    assign ah[r][0] = ain[r*8 +: 8]; assign vhz[r][0] = vh[r+1]; assign shz[r][0] = sh[r]; assign wez[r][0] = we0[r];
    for (c = 0; c < C; c = c + 1) begin : g_c
      cell_ws pe (.clk(clk), .a_i(ah[r][c]), .v_i(vhz[r][c]), .s_i(shz[r][c]), .b_i(bv[r][c]), .w_i(wbus[c][(r % LR)*8 +: 8]), .we_i(wez[r][c]),
                  .a_o(ah[r][c+1]), .v_o(vhz[r][c+1]), .s_o(shz[r][c+1]), .b_o(bv[r+1][c]), .we_o(wez[r][c+1]));
    end
  end endgenerate

  // ---- sums
  generate for (p = 0; p < P; p = p + 1) begin : g_s
    wire rd = ctl[2*p][13], rbank = ctl[2*p][9], we = wctl[2*p][10], wbank = wctl[2*p][9], rfar = ctl[2*p][14], wfar = wctl[2*p][11];
    wire [8:0] ra = ctl[2*p][8:0], wa = wctl[2*p][8:0];
    wire [63:0] dout [0:A-1]; wire [63:0] sel; wire [63:0] cap, wd; wire [31:0] low, top0, top1; reg r1, f1, b1, r2, f2, r3, f3;
    for (a = 0; a < A; a = a + 1) begin : g_a
      wire hr = rd & ~rfar & (A == 1 || rbank == a), hw = we & ~wfar & (A == 1 || wbank == a);
      sram_512x64 mem (.clk0(clk), .csb0(~(hr | hw)), .web0(~hw), .addr0(hw ? wa : ra), .din0(wd), .dout0(dout[a]));
    end
    wire [63:0] near;
    if (A == 1) begin : g_m assign near = dout[0]; end else begin : g_m bank_mux #(64) mux (.a(dout[0]), .b(dout[A-1]), .s(b1), .y(near)); end
    // ---- the far macros: even and odd vectors, a read and a write in every clock
    wire [63:0] fdout [0:1]; wire [63:0] fsel; wire [63:0] fr [0:F]; wire [63:0] fw [0:F]; reg [F:0] frv; reg [F:0] fwv; reg fb1, far1; wire away = we & wfar;                        // away: the word that leaves the columns now goes far
    for (a = 0; a < 2; a = a + 1) begin : g_far
      wire hr = fctl[2*p][10] & fctl[2*p][9] == a, hw = fwctl[2*p][10] & fwctl[2*p][9] == a;
      sram_512x64 mem (.clk0(clk), .csb0(~(hr | hw)), .web0(~hw), .addr0(hw ? fwctl[2*p][8:0] : fctl[2*p][8:0]), .din0(fw[F]), .dout0(fdout[a]));
    end
    bank_mux #(64) fmux (.a(fdout[0]), .b(fdout[1]), .s(fb1), .y(fsel));
    always @(posedge clk) begin fb1 <= fctl[2*p][9]; far1 <= rfar; frv <= {frv[F-1:0], fctl[2*p][10]}; fwv <= {fwv[F-1:0], away}; end
    assign fr[0] = fsel; assign fw[0] = wd;
    for (a = 0; a < F; a = a + 1) begin : g_hop                                                      // hop a of the way out, beside the macros first; hop a of the way back, at the feet first
      greg #(64) out (.clk(clk), .en(frv[a]), .d(fr[a]), .q(fr[a+1]));
      greg #(64) back (.clk(clk), .en(a == 0 ? away : fwv[a == 0 ? 0 : a-1]), .d(fw[a]), .q(fw[a+1]));
    end
    bank_mux #(64) home (.a(near), .b(fr[F]), .s(far1), .y(sel));
    always @(posedge clk) begin r1 <= rd; f1 <= ctl[2*p][10]; b1 <= rbank; r2 <= r1; f2 <= f1; r3 <= r2; f3 <= f2; end
    wire [63:0] rdata; wire rv, rf, rv2, rf2;                // read data as it starts up the columns
    if (X) begin : g_x                                      // caught beside the macros first, since it leaves them half a clock late
      greg #(64) u_cap (.clk(clk), .en(r1), .d(sel), .q(cap)); assign rdata = cap; assign {rv, rf, rv2, rf2} = {r2, f2, r3, f3};
      assign drain_v[p] = r2 & f2;
    end else begin : g_x
      greg #(64) u_drain (.clk(clk), .en(r1 & f1), .d(sel), .q(cap)); assign rdata = sel; assign {rv, rf, rv2, rf2} = {r1, f1, r2, f2};
      assign drain_v[p] = r2 & f2;
    end
    greg #(32) u_top0 (.clk(clk), .en(rv), .d(rdata[31:0] & {32{~rf}}), .q(top0));     // the return wire up the column ends here
    greg #(32) u_hold (.clk(clk), .en(rv), .d(rdata[63:32]), .q(low));
    greg #(32) u_top1 (.clk(clk), .en(rv2), .d(low & {32{~rf2}}), .q(top1));
    assign bv[0][2*p] = top0; assign bv[0][2*p+1] = top1;
    assign drain[p*64 +: 64] = cap;
    wire [31:0] even;                                       // the even column waits a clock for the odd one
    greg #(32) u_even (.clk(clk), .en(vhz[R-1][2*p+1]), .d(bv[R][2*p]), .q(even));
    if (X) begin : g_w greg #(64) u_wd (.clk(clk), .en(vhz[R-1][2*p+2]), .d({bv[R][2*p+1], even}), .q(wd)); end
    else begin : g_w assign wd = {bv[R][2*p+1], even}; end
  end endgenerate
endmodule
