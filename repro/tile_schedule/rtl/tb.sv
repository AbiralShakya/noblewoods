// Plays table.hex, weights.hex and vectors.hex through tile_replay and writes every sum that leaves. Works in Verilator 5 and Icarus 12.
module tb;
`ifndef ORG_
`define ORG_ 1
`endif
  parameter R = 64, C = 64, LR = 8, NB = 2, ORG = 1, XW = 0, ARB = 0, T = 1024, NW = 1024, NA = 1024, HOP = 1, ACT = 0, NP = 1;
  logic clk = 0, rst = 1;
  logic [191:0] table_ [0:T-1]; logic [83:0] filling [0:NP-1]; int fill; logic [LR*C*8-1:0] weights [0:NW-1]; logic [R*8-1:0] vectors [0:NA-1];
  logic [191:0] now; logic [83:0] pre;
  logic go; logic [C-1:0] outv; logic [C*32-1:0] out; int conflicts, t, clocks, f;
  string dir;
  // [0] weight valid [8:1] group [28:9] beat | [32] vector valid [33] opens a tile [53:34] vector | [64] read [65] first [69:66] bank [78:70] address | [96] write [100:97] bank [109:101] address |
  // [128] activations read [132:129] bank [141:133] address [142] buffer [144:143] words | [160] vector's buffer [164:161] token
  // filling: [83] valid [82:77] pair [76:73] bank [72:64] address [63:0] word
  assign now = t < T ? table_[t] : '0;
  tile_replay #(R, C, LR, NB, ORG, XW, ARB, HOP, ACT) dut (.clk, .rst, .wv(now[0]), .wg(now[8:1]), .wdata(weights[now[28:9]]), .av(now[32]), .afirst(now[33]), .adata(vectors[now[53:34]]),
    .rd(now[64]), .rfirst(now[65]), .rbank(now[69:66]), .raddr(now[78:70]), .wr(now[96]), .wbank(now[100:97]), .waddr(now[109:101]), .ar(now[128]), .arbank(now[132:129]), .araddr(now[141:133]), .arbuf(now[142]), .arq(now[144:143]), .vbuf(now[160]), .vm(now[164:161]),
    .pre(rst && pre[83]), .preu({1'b0, pre[82:77]}), .prebank(pre[76:73]), .preaddr(pre[72:64]), .predata(pre[63:0]), .go, .outv, .out, .conflicts);
  assign pre = ACT == 1 && fill < NP ? filling[fill] : '0;
  always #1 clk = ~clk;
  initial begin
    if (!$value$plusargs("dir=%s", dir)) dir = ".";
    $readmemh({dir, "/table.hex"}, table_); $readmemh({dir, "/weights.hex"}, weights); $readmemh({dir, "/vectors.hex"}, vectors);
    if (ACT == 1) $readmemh({dir, "/filling.hex"}, filling);
    f = $fopen({dir, "/sums.txt"}, "w");
    fill = 0;
    repeat (4 + (ACT == 1 ? NP : 0)) begin @(posedge clk); #0.5 fill = fill + 1; end
    rst = 0;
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
