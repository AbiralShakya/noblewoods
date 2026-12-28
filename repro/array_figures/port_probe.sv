// A second top beside tile_schedule/rtl/tb.sv: what the ports of the first column pairs' sum macros are asked in every clock, one line each.
// clock pair | read: bank address first | write: bank address | enable, write enable of bank 0 and of bank 1, as the macros' own pins see them
module port_probe;
  parameter PAIRS = 2;
  int f;
  initial f = $fopen(`TRACE_FILE, "w");
  for (genvar u = 0; u < PAIRS; u++) begin : p
    always @(posedge tb.clk) if (!tb.rst)
      $fwrite(f, "%0d %0d %b %0d %0d %b %b %0d %0d %b %b %b %b\n", tb.clocks, u, tb.dut.unit[u].k.rd, tb.dut.unit[u].k.rb, tb.dut.unit[u].k.ra, tb.dut.unit[u].k.first,
              tb.dut.unit[u].k.wr, tb.dut.unit[u].k.wb, tb.dut.unit[u].k.wa,
              tb.dut.unit[u].bank[0].macro.en, tb.dut.unit[u].bank[0].macro.we, tb.dut.unit[u].bank[1].macro.en, tb.dut.unit[u].bank[1].macro.we);
  end
endmodule
