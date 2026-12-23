// One weight-stationary array with everything that feeds it.
//
//   mesh        R x C cells, two weight registers a cell, one clock a column and HOP a row: 1 for INT8, 3 for BF16 (the adder's depth)
//   loader      LR rows of weights a clock on a bus, skewed so each write rides just behind the swap wave
//   sums        one SRAM column a mesh column, A one-access macros each: a read or a write a clock, never both
//   feeder      one activation vector of R bytes a clock at most, skewed by row
//   closing     one adder a column: a block kept as several sums is added up as its sums are read out
//   order       ring that takes 256-byte HBM stripes in any order and gives weight groups back in the order they are used
//
// Time inside the array moves only while ce is high. ce drops when the weight group due in this clock has not arrived.
// Tile k asks for its first sums and activations at (k + 1) P. Group g of tile k goes on the bus at k P + g (HOP LR + 1): each
// write lands after tile k - 1 has swapped that cell and before tile k does. With one bus the due times must differ, which the assertion bus_clash checks.
// The skew registers are written as a ring of past bus beats; a cell in lane i, column c sees the beat of HOP i + c clocks ago.
module array_top #(parameter R = 64, C = 64, LR = 8, A = 1, SLOTS = 256, RING = 64, SP = 8, HOP = 1, ACCS = 1024)
 (input  logic clk, rst,
  input  int   tiles, P, VS, M,                          // tiles in the program, clocks a tile, clocks a vector, vectors a tile
  // program: what tile k does
  output int   prog_k, input logic prog_real, prog_first, input int prog_slot,
  input  int   prog_acc, input logic prog_acc_first, prog_acc_last,     // what the sum read out by a first tile belongs to
  output int   load_k, input logic load_real,
  // activations: vector m of tile k, one clock after it is asked for
  output logic act_ask, output int act_k, act_m, input logic signed [7:0] act [R],
  // HBM stripes into the ring, up to SP a clock
  input  logic stripe_valid [SP], input int stripe_entry [SP], stripe_part [SP], input logic signed [7:0] stripe [SP][256],
  output int   head,                                       // weight groups used so far
  // finished sums, column by column
  output logic drain_valid [C], output logic signed [31:0] drain [C],
  output logic final_valid [C], output logic signed [31:0] final_sum [C],
  output logic running, output int stalls, clocks, output logic bus_clash, port_clash);

  localparam G = R / LR, PARTS = LR * C / 256, HA = HOP * (R - 1) + 2, HW = HOP * LR + C, OUT = HOP * R;
  int t;
  logic ce;

  // ---- order ring
  logic signed [7:0] ring [RING][LR][C];
  logic [RING-1:0][PARTS-1:0] have;
  // ---- loader
  int due [G], next_k [G];
  logic want; int want_g;
  always_comb begin
    want = 0; want_g = 0; load_k = 0; bus_clash = 0;
    for (int g = 0; g < G; g++) if (due[g] == 0 && next_k[g] < tiles) begin
      if (want) bus_clash = 1;
      want = 1; want_g = g; load_k = next_k[g];
    end
  end
  assign ce = running && !(want && load_real && have[head % RING] != '1);

  // ---- sequencer: vector m of tile k, one clock ahead of the mesh
  int vk, vm, vwait; logic vec;
  assign vec = running && vwait == 0 && vk < tiles;
  assign prog_k = vk; assign act_k = vk; assign act_m = vm; assign act_ask = vec && ce;
  assign running = t < (tiles + 1) * P + OUT + C + 5 && !rst;

  // ---- skew rings
  logic signed [7:0] ahist [HA][R]; logic [HA-1:0] vhist, shist; int ap;             // activations
  logic signed [7:0] whist [HW][LR][C]; logic [HW-1:0] whv; int whg [HW]; int wp;      // weights
  // ---- sums
  logic signed [31:0] mem [A][C][SLOTS];
  logic signed [31:0] top [C];
  typedef struct packed {logic v, first, wr; logic [15:0] addr; logic bank; logic [15:0] acc; logic af, al;} ctl_t;
  ctl_t [C-1:0] rc, wc; ctl_t [OUT:0] wline;
  ctl_t now;
  logic topz [C]; logic signed [31:0] bottom [C];
  always_comb begin
    now = '0;
    now.v = vec; now.first = prog_first; now.wr = prog_real;
    now.addr = 16'(prog_slot * ((M + A - 1) / A) + vm / A); now.bank = (A == 2) && vm[0];
    now.acc = 16'(prog_acc * M + vm); now.af = prog_acc_first; now.al = prog_acc_last;
  end

  // ---- mesh
  logic signed [7:0] a [R][C], use_w [R][C], shadow [R][C]; logic v [R][C], s [R][C];
  logic signed [31:0] b [R][C], pipe [HOP][R][C];           // pipe: sums inside a cell's adder
  logic signed [31:0] acc [ACCS][C];

  always_ff @(posedge clk) begin
    for (int c = 0; c < C; c++) begin drain_valid[c] = 0; final_valid[c] = 0; end
    if (rst) begin
      t <= 0; head <= 0; vk <= 0; vm <= 0; vwait <= P; ap <= 0; wp <= 0; stalls <= 0; clocks <= 0; port_clash <= 0;
      for (int g = 0; g < G; g++) begin due[g] <= g * (HOP * LR + 1); next_k[g] <= 0; end
      have <= '0; vhist <= '0; shist <= '0; whv <= '0; rc <= '0; wc <= '0; wline <= '0;
      for (int c = 0; c < C; c++) topz[c] = 1;
      for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) begin v[r][c] = 0; s[r][c] = 0; end
    end else begin
      for (int q = 0; q < SP; q++) if (stripe_valid[q]) begin
        for (int x = 0; x < 256; x++) ring[stripe_entry[q]][(stripe_part[q] * 256 + x) / C][x % C] = stripe[q][x];
        have[stripe_entry[q]][stripe_part[q]] <= 1;
      end
      if (running) clocks <= clocks + 1;
      if (running && !ce) stalls <= stalls + 1;
      if (ce) begin
        t <= t + 1;
        // sequencer
        if (vwait != 0) vwait <= vwait - 1;
        else if (vk < tiles) begin
          if (vm == M - 1) begin vm <= 0; vk <= vk + 1; vwait <= P - 1 - (M - 1) * VS; end
          else begin vm <= vm + 1; vwait <= VS - 1; end
        end
        // loader
        for (int g = 0; g < G; g++) if (due[g] == 0) begin due[g] <= P - 1; next_k[g] <= next_k[g] + 1; end else due[g] <= due[g] - 1;
        wp <= (wp + 1) % HW;
        whv[(wp + 1) % HW] <= want && load_real; whg[(wp + 1) % HW] <= want_g;
        if (want && load_real) begin
          whist[(wp + 1) % HW] <= ring[head % RING]; have[head % RING] <= '0; head <= head + 1;
        end
        // feeder
        ap <= (ap + 1) % HA;
        vhist[(ap + 1) % HA] <= vec && prog_real; shist[(ap + 1) % HA] <= vec && prog_real && vm == 0;
        // sums: read control enters column 0 now, write control HOP R + 1 clocks later
        rc <= {rc[C-2:1], now, now}; wc <= {wc[C-2:1], wline[OUT], wline[OUT]}; wline <= {wline[OUT-1:0], now};
        for (int c = 0; c < C; c++) bottom[c] = b[R-1][c];
        // mesh: from the last cell back, so every cell reads what its neighbours held before this clock (registers, written with = for
        // the simulator's sake and used only here)
        for (int r = R - 1; r >= 0; r--) begin
          for (int c = C - 1; c >= 0; c--) begin
            automatic logic signed [7:0] ain = c == 0 ? (r == 0 ? act[0] : ahist[(ap - HOP * r + 1 + HA) % HA][r]) : a[r][c-1];
            automatic logic vin = c == 0 ? vhist[(ap - HOP * r + HA) % HA] : v[r][c-1];
            automatic logic sin = c == 0 ? shist[(ap - HOP * r + HA) % HA] : s[r][c-1];
            automatic logic signed [7:0] w = sin ? shadow[r][c] : use_w[r][c];
            automatic logic signed [31:0] bin = r == 0 ? (topz[c] ? 0 : top[c]) : b[r-1][c];
            a[r][c] = ain; v[r][c] = vin; s[r][c] = sin; use_w[r][c] = w;
            b[r][c] = HOP == 1 ? (vin ? bin + 32'(ain) * 32'(w) : bin) : pipe[HOP-1][r][c];      // out of the adder's last stage
            for (int h = HOP - 1; h > 1; h--) pipe[h][r][c] = pipe[h-1][r][c];
            if (HOP > 1) pipe[1][r][c] = vin ? bin + 32'(ain) * 32'(w) : bin;
          end
        end
        // the sums' SRAM columns, after the mesh has used what they showed this clock
        for (int c = 0; c < C; c++) begin
          automatic ctl_t rd = c == 0 ? now : rc[c], wr = c == 0 ? wline[OUT] : wc[c];
          if (rd.v) begin
            top[c] = mem[rd.bank][c][rd.addr]; topz[c] = rd.first;
            drain_valid[c] = rd.first; drain[c] = top[c];
            if (rd.first) begin                                     // the closing adder
              acc[rd.acc][c] = (rd.af ? 0 : acc[rd.acc][c]) + top[c];
              final_valid[c] = rd.al; final_sum[c] = acc[rd.acc][c];
            end
          end
          if (wr.v && wr.wr) begin
            mem[wr.bank][c][wr.addr] = bottom[c];
            if (rd.v && rd.bank == wr.bank) port_clash <= 1;       // one access a macro a clock
          end
        end
        ahist[(ap + 1) % HA] <= act;
        // skewed write of shadow weights: lane i, column c takes the beat of i + c clocks ago
        for (int i = 0; i < LR; i++) for (int c = 0; c < C; c++) begin
          automatic int h = (wp - HOP * i - c + 2 * HW) % HW;
          if (whv[h]) shadow[whg[h] * LR + i][c] = whist[h][i][c];
        end
      end
    end
  end
endmodule
