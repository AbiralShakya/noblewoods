// One weight-stationary INT8 array that runs a schedule from a table. The table says, for each clock and for column 0, which weight group is
// on the bus, which vector enters, and which sum address is read and written. The hardware adds nothing: a wrong table gives wrong sums.
//
//   mesh     R x C cells, two weight registers a cell, a swap bit that travels with the first vector of a tile
//   sums     single-port macros of 512 words with a registered output: one read or one write a clock
//            ORG 0: 32-bit macros, NB a column          (L = R + 1: clocks from a sum's read to the first clock it can be written)
//            ORG 1: 64-bit macros, NB a pair of columns, a word holds the pair's sums of one vector               (L = R + 2)
//            ORG 2: 64-bit macros, NB a column, a word holds one column's sums of two following vectors           (L = R + 2)
//   XW       registers added between the array and the macros' write port: L grows by XW
//   ARB      1: when a macro is asked to read and write in one clock the array waits a clock, the write goes first. 0: the read is lost
//
//   HOP      clocks a sum takes a row: 1 for INT8, 3 for BF16, whose adder has three stages. The cells multiply integers. With operands of 8 bits, which BF16
//            holds exactly, and sums below 2^24, which FP32 holds exactly, a BF16 cell gives the same numbers.
//   ACT      1 (ORG 1, 64 rows of INT8): activations lie in the same macros. A read of them brings 8 bytes from each pair of columns, pair u for rows 8 (u / 4) on,
//            token 4 q + u mod 4, into one of two buffers. Pair and row skew are equal, so the words of a token arrive as its rows need them.
//
// Column c does everything c clocks after column 0. A beat put on the weight bus in clock s is written into lane i, column c at the end of clock
// s + 1 + HOP i + c. Vector issued in clock t meets row r, column c in clock t + 1 + HOP r + c.
module sram_1rw #(parameter W = 64, D = 512) (input logic clk, en, we, input logic [8:0] addr, input logic [W-1:0] din, output logic [W-1:0] dout);
  logic [W-1:0] mem [0:D-1];
  always_ff @(posedge clk) if (en) begin if (we) mem[addr] <= din; else dout <= mem[addr]; end
endmodule

module tile_replay #(parameter R = 64, C = 64, LR = 8, NB = 2, ORG = 1, XW = 0, ARB = 0, HOP = 1, ACT = 0)
 (input logic clk, rst,
  input logic wv, input logic [7:0] wg, input logic [LR*C*8-1:0] wdata,                                    // weight bus: group wg of a tile
  input logic av, afirst, input logic [R*8-1:0] adata,                                                     // a vector, and whether it opens a tile
  input logic rd, rfirst, input logic [3:0] rbank, input logic [8:0] raddr,                                // read of old sums; rfirst: the array gets zero and the read leaves the chip
  input logic wr, input logic [3:0] wbank, input logic [8:0] waddr,                                        // write of new sums
  input logic ar, input logic [3:0] arbank, input logic [8:0] araddr, input logic arbuf, input logic [1:0] arq,   // read of activations into a buffer
  input logic vbuf, input logic [3:0] vm,                                                                  // the vector: buffer and token (ACT)
  input logic pre, input logic [6:0] preu, input logic [3:0] prebank, input logic [8:0] preaddr, input logic [63:0] predata,   // fills macros during reset
  output logic go,                                                                                         // low: this clock is spent on a conflict, hold the table
  output logic [C-1:0] outv, output logic [C*32-1:0] out, output int conflicts);

  localparam HA = HOP * (R - 1) + 2, HW = HOP * (LR - 1) + C + 2, U = ORG == 1 ? C / 2 : C, STEP = ORG == 1 ? 2 : 1, W = ORG == 0 ? 32 : 64;
  // ---- skewed control: unit u works STEP * u clocks after unit 0
  typedef struct packed {logic rd, first; logic [3:0] rb; logic [8:0] ra; logic wr; logic [3:0] wb; logic [8:0] wa; logic ar; logic [3:0] ab; logic [8:0] aa; logic af; logic [1:0] aq;} ctl_t;
  localparam DEPTH = STEP * (U - 1) + 1;
  ctl_t [DEPTH:0] line;                                                                                     // entry i: i clocks ago
  ctl_t now;
  assign now = {rd, rfirst, rbank, raddr, wr, wbank, waddr, ar, arbank, araddr, arbuf, arq};
  logic phase; logic [U-1:0] clash;
  assign go = !(ARB == 1 && |clash && !phase);
  always_ff @(posedge clk) begin
    if (rst) begin phase <= 0; conflicts <= 0; line <= '0; end
    else begin
      phase <= !go;
      if (!phase) conflicts <= conflicts + $countones(clash);
      if (go) line <= {line[DEPTH-1:1], now, now};
    end
  end

  // ---- mesh
  logic signed [7:0] a [0:R-1][0:C-1], use_w [0:R-1][0:C-1], shadow [0:R-1][0:C-1];
  logic v [0:R-1][0:C-1], s [0:R-1][0:C-1];
  logic signed [31:0] b [0:R-1][0:C-1];
  logic signed [31:0] top [0:C-1];
  logic signed [31:0] pipe [0:HOP-1][0:R-1][0:C-1];                                                        // sums inside a cell's adder
  logic [63:0] act [0:1][0:15][0:7]; logic [U-1:0] arv, arf; logic [U*2-1:0] arw; logic [U*64-1:0] ard; logic [4:0] th [0:HA-1]; logic [4:0] tag;   // the two activation buffers
  logic [R*8-1:0] ah [0:HA-1]; logic [HA-1:0] vh, sh;                                                       // entry i: issued i + 1 clocks ago
  logic [LR*C*8-1:0] wh [0:HW-1]; logic [HW-1:0] wvh; logic [7:0] wgh [0:HW-1];
  int ap, wp;                                                                                              // rings for the wide rows
  logic signed [7:0] ain, w; logic vin, sin; logic signed [31:0] bin; int h;
  logic [C*32-1:0] bottom;                                                                                 // the last row's sums, a register
  // The mesh's registers are written with = from the last cell back, so each cell reads what its neighbours held before this clock. They are used only here.
  always @(posedge clk) begin
    if (rst) begin
      vh <= '0; sh <= '0; wvh <= '0; ap <= 0; wp <= 0; bottom <= '0;
      for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) begin v[r][c] = 0; s[r][c] = 0; b[r][c] = 0; for (int h = 0; h < HOP; h++) pipe[h][r][c] = 0; end
    end else if (go) begin
      ah[ap] <= adata; th[ap] <= {vbuf, vm}; ap <= (ap + 1) % HA; vh <= {vh[HA-2:0], av}; sh <= {sh[HA-2:0], av && afirst};
      wh[wp] <= wdata; wgh[wp] <= wg; wp <= (wp + 1) % HW; wvh <= {wvh[HW-2:0], wv};
      for (int r = R - 1; r >= 0; r--) for (int c = C - 1; c >= 0; c--) begin
        if (c == 0 && ACT == 1) begin tag = th[(ap - 1 - HOP * r + 2 * HA) % HA]; ain = act[tag[4]][tag[3:0]][r / 8][(r % 8) * 8 +: 8]; end
        else ain = c == 0 ? ah[(ap - 1 - HOP * r + 2 * HA) % HA][r*8 +: 8] : a[r][c == 0 ? 0 : c-1];
        vin = c == 0 ? vh[HOP * r] : v[r][c == 0 ? 0 : c-1];
        sin = c == 0 ? sh[HOP * r] : s[r][c == 0 ? 0 : c-1];
        w = sin ? shadow[r][c] : use_w[r][c];
        bin = r == 0 ? top[c] : b[r == 0 ? 0 : r-1][c];
        a[r][c] = ain; v[r][c] = vin; s[r][c] = sin; use_w[r][c] = w;
        b[r][c] = HOP == 1 ? (vin ? bin + ain * w : bin) : pipe[HOP == 1 ? 0 : HOP-2][r][c];
        for (int k = HOP - 2; k > 0; k--) pipe[k][r][c] = pipe[k-1][r][c];
        pipe[0][r][c] = vin ? bin + ain * w : bin;
      end
      for (int c = 0; c < C; c++) bottom[c*32 +: 32] <= b[R-1][c];
      for (int i = 0; i < LR; i++) for (int c = 0; c < C; c++) if (wvh[HOP * i + c]) begin
        h = (wp - 1 - HOP * i - c + 2 * HW) % HW;
        shadow[int'(wgh[h]) * LR + i][c] = wh[h][(i * C + c) * 8 +: 8];
      end
      for (int u = 0; u < U; u++) if (ACT == 1 && arv[u]) act[int'(arf[u])][int'(arw[u*2 +: 2]) * 4 + u % 4][u / 4] = ard[u*64 +: 64];
    end
  end
  // ---- sums
  generate for (genvar u = 0; u < U; u++) begin : unit
    ctl_t k;
    if (u == 0) assign k = now; else assign k = line[STEP * u];
    logic [W-1:0] din, q [0:NB-1], word; logic [3:0] sel; logic was, z;
    assign clash[u] = (k.rd && k.wr && k.rb == k.wb) || (k.ar && ((k.rd && k.rb == k.ab) || (k.wr && k.wb == k.ab)));
    for (genvar n = 0; n < NB; n++) begin : bank
      logic w_here, r_here, a_here, p_here;
      assign w_here = k.wr && int'(k.wb) == n && !phase, r_here = k.rd && int'(k.rb) == n && go;            // a write is done in the first of two clocks
      assign a_here = k.ar && int'(k.ab) == n && go, p_here = pre && int'(preu) == u && int'(prebank) == n;   // one port: a write, else a sum, else activations
      sram_1rw #(W) macro (clk, rst ? p_here : (w_here || r_here || a_here), rst || w_here, rst ? preaddr : w_here ? k.wa : r_here ? k.ra : k.aa, rst ? W'(predata) : din, q[n]);
    end
    always_ff @(posedge clk) if (rst) begin was <= 0; z <= 1; sel <= 0; end else if (go) begin was <= k.rd; z <= k.first; if (k.rd) sel <= k.rb; end
    logic [3:0] asel;
    always_ff @(posedge clk) if (rst) arv[u] <= 0; else if (go) begin arv[u] <= k.ar; asel <= k.ab; arf[u] <= k.af; arw[u*2 +: 2] <= k.aq; end
    assign ard[u*64 +: 64] = 64'(q[int'(asel)]);
    assign word = q[int'(sel)];
    if (ORG == 0) begin
      assign top[u] = z ? 0 : word; assign outv[u] = was && z && go; assign out[u*32 +: 32] = word;
      wire [31:0] d [0:XW]; assign d[0] = bottom[u*32 +: 32]; assign din = d[XW];
      for (genvar x = 0; x < XW; x++) begin : late_write logic [$bits(din)-1:0] held; always_ff @(posedge clk) if (go) held <= d[x]; assign d[x+1] = held; end
    end else if (ORG == 1) begin
      logic [31:0] late, first; logic latez, latev;                                                        // the two holding registers of a pair
      always_ff @(posedge clk) if (rst) begin latev <= 0; latez <= 1; end else if (go) begin late <= word[63:32]; latez <= z; latev <= was; first <= bottom[2*u*32 +: 32]; end
      assign top[2*u] = z ? 0 : word[31:0]; assign top[2*u+1] = latez ? 0 : late;
      assign outv[2*u] = was && z && go; assign outv[2*u+1] = latev && latez && go;
      assign out[2*u*32 +: 32] = word[31:0]; assign out[(2*u+1)*32 +: 32] = late;
      wire [63:0] d [0:XW]; assign d[0] = {bottom[(2*u+1)*32 +: 32], first}; assign din = d[XW];
      for (genvar x = 0; x < XW; x++) begin : late_write logic [$bits(din)-1:0] held; always_ff @(posedge clk) if (go) held <= d[x]; assign d[x+1] = held; end
    end else begin
      logic [31:0] late, first; logic latez, latev;
      always_ff @(posedge clk) if (rst) begin latev <= 0; latez <= 1; end else if (go) begin late <= word[63:32]; latez <= z; latev <= was; first <= bottom[u*32 +: 32]; end
      assign top[u] = was ? (z ? 0 : word[31:0]) : (latez ? 0 : late);
      assign outv[u] = go && ((was && z) || (latev && latez)); assign out[u*32 +: 32] = was ? word[31:0] : late;
      wire [63:0] d [0:XW]; assign d[0] = {bottom[u*32 +: 32], first}; assign din = d[XW];
      for (genvar x = 0; x < XW; x++) begin : late_write logic [$bits(din)-1:0] held; always_ff @(posedge clk) if (go) held <= d[x]; assign d[x+1] = held; end
    end
  end endgenerate
endmodule
