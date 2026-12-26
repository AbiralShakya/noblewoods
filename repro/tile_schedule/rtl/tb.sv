// Plays table.hex, weights.hex and vectors.hex through tile_replay and writes every sum that leaves. Works in Verilator 5 and Icarus 12.
module tb;
`ifndef ORG_
`define ORG_ 1
`endif
  parameter R = 64, C = 64, LR = 8, NB = 2, ORG = 1, XW = 0, ARB = 0, T = 1024, NW = 1024, NA = 1024;
  logic clk = 0, rst = 1;
  logic [127:0] table_ [0:T-1]; logic [LR*C*8-1:0] weights [0:NW-1]; logic [R*8-1:0] vectors [0:NA-1];
  logic [127:0] now;
  logic go; logic [C-1:0] outv; logic [C*32-1:0] out; int conflicts, t, clocks, f;
  string dir;
  // [0] weight valid [8:1] group [28:9] beat | [32] vector valid [33] opens a tile [53:34] vector | [64] read [65] first [69:66] bank [78:70] address | [96] write [100:97] bank [109:101] address
  assign now = t < T ? table_[t] : '0;
  tile_replay #(R, C, LR, NB, ORG, XW, ARB) dut (.clk, .rst, .wv(now[0]), .wg(now[8:1]), .wdata(weights[now[28:9]]), .av(now[32]), .afirst(now[33]), .adata(vectors[now[53:34]]),
    .rd(now[64]), .rfirst(now[65]), .rbank(now[69:66]), .raddr(now[78:70]), .wr(now[96]), .wbank(now[100:97]), .waddr(now[109:101]), .go, .outv, .out, .conflicts);
  always #1 clk = ~clk;
  initial begin
    if (!$value$plusargs("dir=%s", dir)) dir = ".";
    $readmemh({dir, "/table.hex"}, table_); $readmemh({dir, "/weights.hex"}, weights); $readmemh({dir, "/vectors.hex"}, vectors);
    f = $fopen({dir, "/sums.txt"}, "w");
    repeat (4) @(posedge clk);
    #0.5 rst = 0;
  end
  always @(posedge clk) begin
    if (rst) begin t <= 0; clocks <= 0; end
    else begin
      clocks <= clocks + 1;
      for (int c = 0; c < C; c++) if (outv[c]) $fwrite(f, "%0d %h\n", c, out[c*32 +: 32]);
      if (go) t <= t + 1;
      if (t == T + C + 4) begin $display("{\"clocks\": %0d, \"conflicts\": %0d}", clocks, conflicts); $fclose(f); $finish; end
    end
  end
endmodule
