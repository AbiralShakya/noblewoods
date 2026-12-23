`timescale 1ps/1ps
module tb; parameter R=5, N=2000; reg clk=0; always #6000 clk=~clk; reg [95:0] x=0; wire [31:0] y; reg [127:0] v [0:N+19]; integer t, bad=0;
 fp32_lane
`ifndef MAPPED
 #(.R(R))
`endif
 u (.clk(clk), .x(x), .y(y)); reg [8*200:1] f;
 initial begin if(!$value$plusargs("v=%s",f)) f="v.hex"; $readmemh(f,v); @(negedge clk);
  for(t=0;t<N+10;t=t+1) begin x=v[t][127:32]; @(posedge clk); #5900; if(t>=R+1 && t<N) if(y!==v[t-R-1][31:0]) bad=bad+1; @(negedge clk); end
  $display("checked %0d, %0d mismatches", N-R-1, bad); $finish; end
endmodule
