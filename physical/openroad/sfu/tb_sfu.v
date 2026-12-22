// Self-checking testbench for sfu.v: streams every vector (op, x, expected y from the bit-accurate model
// sfu_model.py, which is itself checked exhaustively against float64 in accuracy_exhaustive.json), one per cycle,
// and compares each result bit for bit. Works on RTL and on the routed netlist with SDF (define GLS; the clock
// period comes from +period=<ps>, default 3138).
`timescale 1ps/1ps
module tb_sfu;
  reg clk = 0, rst_n = 0, valid_i = 0;
  reg [1:0] op_i = 0;
  reg [31:0] x_i = 0;
  wire valid_o;
  wire [31:0] y_o;
  integer period, half, fd, n, i, rd, errors, checked, head, sent;
  reg [31:0] xs [0:2000000];
  reg [31:0] ys [0:2000000];
  reg [1:0]  ops[0:2000000];
  reg [8*256-1:0] vecfile, vcdfile;
`ifdef GLS
  // the routed netlist has bit-blasted ports: sfu_wrap (gls.sh writes it) restores the buses around it as dut.u
  sfu_wrap dut(.clk(clk), .rst_n(rst_n), .valid_i(valid_i), .op_i(op_i), .x_i(x_i), .valid_o(valid_o), .y_o(y_o));
  reg [8*256-1:0] sdffile;
  initial if ($value$plusargs("sdf=%s", sdffile)) $sdf_annotate(sdffile, dut.u);
`else
  sfu dut(.clk(clk), .rst_n(rst_n), .valid_i(valid_i), .op_i(op_i), .x_i(x_i), .valid_o(valid_o), .y_o(y_o));
`endif
  initial begin
    if (!$value$plusargs("period=%d", period)) period = 3138;
    half = period / 2;
    forever #(half) clk = ~clk;
  end
  initial begin
    if (!$value$plusargs("vec=%s", vecfile)) vecfile = "vectors4_l12.txt";
    fd = $fopen(vecfile, "r"); n = 0;
    while (!$feof(fd)) begin
      rd = $fscanf(fd, "%d %h %h\n", ops[n], xs[n], ys[n]);
      if (rd == 3) n = n + 1;
    end
    $fclose(fd);
    if ($test$plusargs("max")) begin : lim integer m; if ($value$plusargs("max=%d", m) && m < n) n = m; end
    errors = 0; checked = 0; head = 0; sent = 0;
    if ($value$plusargs("vcd=%s", vcdfile)) begin $dumpfile(vcdfile); $dumpvars(0, dut); end
    if ($value$plusargs("idle=%d", i)) begin   // clock only, valid low: the idle-power window
      repeat (3) @(posedge clk); #(half / 2) rst_n = 1; repeat (i) @(posedge clk);
      $display("SFU TB: idle %0d cycles", i); $finish;
    end
    repeat (3) @(posedge clk);
    #(half / 2) rst_n = 1;
    @(posedge clk);
    // drive inputs a quarter period after each rising edge (well inside setup/hold windows)
    for (i = 0; i < n; i = i + 1) begin
      #(half / 2); valid_i = 1; op_i = ops[i]; x_i = xs[i];
      @(posedge clk);
    end
    #(half / 2); valid_i = 0;
    repeat (12) @(posedge clk);
    $display("SFU TB: %0d vectors, %0d checked, %0d mismatches", n, checked, errors);
    if (errors == 0 && checked == n && n > 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
  always @(negedge clk) if (rst_n && valid_o === 1'b1) begin
    // sampled at the falling edge: half a period after the output register updates (GLS: after clk-to-q)
    if (y_o !== ys[checked]) begin
      errors = errors + 1;
      if (errors <= 10) $display("MISMATCH #%0d op=%0d x=%08h got=%08h exp=%08h", checked, ops[checked], xs[checked], y_o, ys[checked]);
    end
    checked = checked + 1;
  end
endmodule
