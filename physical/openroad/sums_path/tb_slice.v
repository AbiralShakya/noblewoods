`timescale 1ps/1ps
// Runs a program of tiles through the slice and compares every finished sum with the exact product. B output blocks take turns; each has F folds, then its sums are read out.
// (No $dumpoff at the end: it writes an unknown for every net, which a power tool counts as a transition.)
// +vcd=FILE dumps clocks FROM to FROM + LEN, inside the steady part. +VSTOP=k feeds no vectors from tile k on, +LSTOP=k no weights, so that the array comes to rest from work and not from unknowns.
module tb;
  parameter R = 64, C = 8, LR = 8, A = 1, XR = 0, FR = 1, PER = 7000;
  localparam G = R/LR, TM = 72, MM = 16, BM = 24;             // most tiles, vectors a tile and blocks
  // the program, as +B=.. and so on: one build serves every run
  integer HOME = 1, B = 10,                                    // HOME: 0 all sums local, 1 all far, 2 even blocks far and odd ones local
          F = 3, M = 2, P = 8, VS = 1, LEN = 32, VSTOP = 1000, LSTOP = 1000, T, T0, END;
  reg clk = 0; reg [R*8-1:0] act = 0; reg v = 0, s = 0, wr = 0, first = 0, bank = 0; reg [8:0] addr = 0; reg far = 0, frd = 0, fbank = 0; reg [8:0] faddr = 0; reg [LR*C*8-1:0] wdat = 0; reg wv = 0; reg [2:0] wg = 0;
  wire [C*32-1:0] drain; wire [C/2-1:0] drain_v; wire clash;
`ifdef GLS
  slice_wrap u (.clk(clk), .act(act), .v(v), .s(s), .wr(wr), .first(first), .bank(bank), .addr(addr), .far(far), .frd(frd), .faddr(faddr), .fbank(fbank), .wdat(wdat), .wv(wv), .wg(wg), .drain(drain), .drain_v(drain_v), .clash(clash));
`else
  slice #(.R(R), .C(C), .LR(LR), .A(A), .X(XR), .F(FR)) u (.clk(clk), .act(act), .v(v), .s(s), .wr(wr), .first(first), .bank(bank), .addr(addr), .far(far), .frd(frd), .faddr(faddr), .fbank(fbank), .wdat(wdat), .wv(wv), .wg(wg), .drain(drain), .drain_v(drain_v), .clash(clash));
`endif
  reg signed [7:0] W [0:TM*R*C-1]; reg signed [7:0] X [0:TM*MM*R-1]; reg signed [31:0] E [0:BM*MM*C-1];
  integer k, m, r, c, g, i, n, t, seed, bad = 0, seen = 0, clashes = 0, x; integer dk [0:C/2-1]; integer dm [0:C/2-1];
  function isfar(input integer k); isfar = HOME == 1 || (HOME == 2 && (k % B) % 2 == 0); endfunction
  function integer gauss(input integer sd); begin gauss = $dist_normal(seed, 0, sd); if (gauss > 127) gauss = 127; if (gauss < -127) gauss = -127; end endfunction
  reg [1023:0] f; integer from;
  initial begin
`ifdef GLS
    if ($value$plusargs("sdf=%s", f)) $sdf_annotate(f, u.u);
`endif
    x = $value$plusargs("B=%d", B); x = $value$plusargs("F=%d", F); x = $value$plusargs("M=%d", M); x = $value$plusargs("P=%d", P); x = $value$plusargs("VS=%d", VS);
    x = $value$plusargs("LEN=%d", LEN); x = $value$plusargs("VSTOP=%d", VSTOP); x = $value$plusargs("LSTOP=%d", LSTOP); x = $value$plusargs("HOME=%d", HOME);
    T = B*(F+1); T0 = P + 12; END = T0 + T*P + R + C + 20; if (T > TM || M > MM || B > BM) $fatal(1, "program too long");
    seed = 7;
    for (n = 0; n < T*R*C; n = n + 1) W[n] = gauss(32);
    for (n = 0; n < T*M*R; n = n + 1) X[n] = gauss(32);
    for (n = 0; n < B*M*C; n = n + 1) E[n] = 0;
    for (k = 0; k < B*F; k = k + 1) for (m = 0; m < M; m = m + 1) for (c = 0; c < C; c = c + 1) for (r = 0; r < R; r = r + 1)
      E[((k % B)*M + m)*C + c] = E[((k % B)*M + m)*C + c] + X[(k*M + m)*R + r] * W[(k*R + r)*C + c];
    for (n = 0; n < C/2; n = n + 1) begin dk[n] = 0; dm[n] = 0; end
    from = T0 + (B*F)*P - LEN - 1;                                         // ends with the last real tile
`ifdef GLS
    if ($value$plusargs("vcd=%s", f)) begin #((from)*PER - 1); $dumpfile(f); $dumpvars(1, u.u); #(LEN*PER); $dumpflush; $finish(0); end
`endif
  end
  always begin #(PER/2) clk = 1; #(PER - PER/2) clk = 0; end
  initial t = 0;
  // pins change a tenth of a clock after the edge; edge number t is the next one
  always @(posedge clk) begin
    t = t + 1; #(PER/10);
    v = 0; s = 0; wr = 0; first = 0; wv = 0; far = 0; frd = 0;
    // the far read goes FR clocks ahead of ctl
    n = t - T0 + FR; if (n >= 0 && n < T*P && (n % P) % VS == 0 && (n % P)/VS < M) begin
      k = n / P; m = (n % P)/VS; if (isfar(k)) begin frd = k < VSTOP; faddr = (k % B)*((M+1)/2) + m/2; fbank = m % 2; end
    end
    // ctl of vector m, tile k is taken at edge T0 + k P + m VS
    n = t - T0; if (n >= 0 && n < T*P && (n % P) % VS == 0 && (n % P)/VS < M) begin
      k = n / P; m = (n % P)/VS; v = k < VSTOP; s = m == 0; wr = k < B*F; first = k < B || k >= B*F;
      far = isfar(k); addr = (k % B)*((M+A-1)/A) + m/A; bank = A == 2 && m % 2;
      if (far) begin addr = (k % B)*((M+1)/2) + m/2; bank = m % 2; end
    end
    n = t - 2 - XR - T0; if (n >= 0 && n < B*F*P && n/P < VSTOP && (n % P) % VS == 0 && (n % P)/VS < M) begin
      k = n / P; m = (n % P)/VS; for (r = 0; r < R; r = r + 1) act[r*8 +: 8] = X[(k*M + m)*R + r];
    end
    for (g = 0; g < G; g = g + 1) begin
      n = t - (T0 - P + 1 + XR + g*(LR+1)); if (n >= 0 && n % P == 0 && n/P < B*F && n/P < LSTOP)
        for (i = 0; i < LR; i = i + 1) for (c = 0; c < C; c = c + 1) wdat[(i*C + c)*8 +: 8] = W[((n/P)*R + g*LR + i)*C + c];
      n = n + 1; if (n >= 0 && n % P == 0 && n/P < B*F && n/P < LSTOP) begin if (wv) bad = bad + 1; wv = 1; wg = g; end
    end
    if (t == END) begin $display("checked %0d sums, %0d wrong, %0d clashes, %0d clocks", seen, bad, clashes, t); $finish(0); end
  end
  always @(negedge clk) begin
    if (t > R + 2*C + 10 && clash !== 0) clashes = clashes + 1;
    for (x = 0; x < C/2; x = x + 1) if (drain_v[x] === 1) begin
      if (dk[x] >= B) for (c = 0; c < 2; c = c + 1) begin                 // the first B reads find nothing
        seen = seen + 1; if (drain[(2*x+c)*32 +: 32] !== E[((dk[x]-B)*M + dm[x])*C + 2*x + c]) bad = bad + 1;
      end
      dm[x] = dm[x] + 1; if (dm[x] == M) begin dm[x] = 0; dk[x] = dk[x] + 1; end
    end
  end
endmodule
