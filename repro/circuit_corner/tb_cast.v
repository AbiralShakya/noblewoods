`timescale 1ps/1ps
module tb; parameter N=3000; reg clk=0; always #6000 clk=~clk; reg [31:0] x=0; reg [2:0] op=0; wire [31:0] y; reg [66:0] v [0:N+9]; integer t, bad=0; reg [8*200:1] f;
 `CAST u (.clk(clk), .x(x), .op(op), .y(y));
 initial begin if(!$value$plusargs("v=%s",f)) f="c.hex"; $readmemh(f,v); @(negedge clk);
  for(t=0;t<N+3;t=t+1) begin {op,x}=v[t][66:32]; @(posedge clk); #5900; if(t>=2 && t<N) if(y!==v[t-2][31:0]) begin bad=bad+1; if(bad<5) $display("op %0d x %h got %h want %h", v[t-2][66:64], v[t-2][63:32], y, v[t-2][31:0]); end @(negedge clk); end
  $display("checked %0d, %0d mismatches", N-2, bad); $finish; end
endmodule
