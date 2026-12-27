`timescale 1ps/1ps
// Runs a program of tiles through the BF16 slice and compares every finished FP32 sum with the exact one of exact_sums_bf16.py, bit for bit.
// B output blocks take turns; each has F folds, then its sums are read out. Order and timing are ../array_slice/tb_slice.v's with H clocks a row and X = 0.
module tb;
  parameter R = 64, C = 4, LR = 8, NB = 2, S = 2, PER = 9000;
  localparam H = S + 1, G = R/LR, TM = 160, MM = 16, BM = 64, AW = NB == 4 ? 10 : 9;
  integer B = 26, F = 2, M = 2, P = 8, T, T0, END;
  reg clk = 0; reg [R*16-1:0] act = 0; reg v = 0, s = 0, wr = 0, first = 0, bank = 0; reg [AW-1:0] addr = 0; reg [LR*C*16-1:0] wdat = 0; reg wv = 0; reg [2:0] wg = 0;
  wire [C*32-1:0] drain; wire [C/2-1:0] drain_v; wire clash;
`ifdef GLS
  slice_wrap u (.clk(clk), .act(act), .v(v), .s(s), .wr(wr), .first(first), .bank(bank), .addr(addr), .wdat(wdat), .wv(wv), .wg(wg), .drain(drain), .drain_v(drain_v), .clash(clash));
`else
  slice #(.R(R), .C(C), .LR(LR), .NB(NB), .S(S)) u (.clk(clk), .act(act), .v(v), .s(s), .wr(wr), .first(first), .bank(bank), .addr(addr), .wdat(wdat), .wv(wv), .wg(wg), .drain(drain), .drain_v(drain_v), .clash(clash));
`endif
  reg [15:0] W [0:TM*R*C-1]; reg [15:0] X [0:TM*MM*R-1]; reg [31:0] E [0:BM*MM*C-1];
  integer k, m, r, c, g, i, n, t, bad = 0, seen = 0, clashes = 0, x, bus = 0; integer z; integer dk [0:C/2-1]; integer dm [0:C/2-1]; reg [1023:0] dir;
  initial begin
    x = $value$plusargs("B=%d", B); x = $value$plusargs("F=%d", F); x = $value$plusargs("M=%d", M); x = $value$plusargs("P=%d", P); x = $value$plusargs("dir=%s", dir);
    T = B*(F+1); T0 = P + 12; END = T0 + T*P + H*R + C + 20; if (T > TM || M > MM || B > BM || B*M > 512*NB) $fatal(1, "program too long");
    $readmemh({dir, "/w.hex"}, W, 0, B*F*R*C-1); $readmemh({dir, "/x.hex"}, X, 0, B*F*M*R-1); $readmemh({dir, "/e.hex"}, E, 0, B*M*C-1);
    for (n = 0; n < C/2; n = n + 1) begin dk[n] = 0; dm[n] = 0; end
  end
  always begin #(PER/2) clk = 1; #(PER - PER/2) clk = 0; end
  initial t = 0;
  always @(posedge clk) begin                                   // pins change a tenth of a clock after the edge; edge number t is the next one
    t = t + 1; #(PER/10);
    v = 0; s = 0; wr = 0; first = 0; wv = 0;
    n = t - T0; if (n >= 0 && n < T*P && n % P < M) begin      // ctl of vector m, tile k is taken at edge T0 + k P + m
      k = n / P; m = n % P; v = 1; s = m == 0; wr = k < B*F; first = k < B || k >= B*F;
      bank = m % 2; z = (k % B)*((M+1)/2) + m/2;               // z: the sum's place in a pair of banks; with four banks its lowest bit picks the pair
      addr = NB == 4 ? {z[0], z[9:1]} : z[8:0];
    end
    n = t - 2 - T0; if (n >= 0 && n < B*F*P && n % P < M) begin
      k = n / P; m = n % P; for (r = 0; r < R; r = r + 1) act[r*16 +: 16] = X[(k*M + m)*R + r];
    end
    for (g = 0; g < G; g = g + 1) begin
      n = t - (T0 - P + 1 + g*(H*LR+1)); if (n >= 0 && n % P == 0 && n/P < B*F)
        for (i = 0; i < LR; i = i + 1) for (c = 0; c < C; c = c + 1) wdat[(i*C + c)*16 +: 16] = W[((n/P)*R + g*LR + i)*C + c];
      n = n + 1; if (n >= 0 && n % P == 0 && n/P < B*F) begin if (wv) bus = bus + 1; wv = 1; wg = g; end
    end
    if (t == END) begin $display("checked %0d of %0d sums, %0d wrong, %0d port conflicts, %0d bus conflicts, %0d clocks", seen, B*M*C, bad, clashes, bus, t); $finish(0); end
  end
  always @(negedge clk) begin
    if (t > H*R + 2*C + 10 && clash !== 0) clashes = clashes + 1;
    for (x = 0; x < C/2; x = x + 1) if (drain_v[x] === 1) begin
      if (dk[x] >= B) for (c = 0; c < 2; c = c + 1) begin                 // the first B reads find nothing
        seen = seen + 1; if (drain[(2*x+c)*32 +: 32] !== E[((dk[x]-B)*M + dm[x])*C + 2*x + c]) bad = bad + 1;
      end
      dm[x] = dm[x] + 1; if (dm[x] == M) begin dm[x] = 0; dk[x] = dk[x] + 1; end
    end
  end
endmodule
