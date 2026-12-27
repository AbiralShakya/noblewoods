// The 4 KiB OpenRAM macro as it behaves: address and data taken at the rising edge, read data out after the falling edge.
module sram_512x64 (input clk0, input csb0, input web0, input [8:0] addr0, input [63:0] din0, output reg [63:0] dout0);
  parameter TD = 0;                                         // ps after the falling edge
  reg [63:0] mem [0:511]; reg [63:0] din; reg [8:0] ad; reg cs, we;
  always @(posedge clk0) begin cs = ~csb0; we = ~web0; ad = addr0; din = din0; if (cs & we) mem[ad] = din; end
  always @(negedge clk0) if (cs & ~we) dout0 <= #TD mem[ad];
endmodule
