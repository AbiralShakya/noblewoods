`timescale 1ps/1ps
// One operation a clock through a routed lane_cell. +idle: clock only. L: clocks from x to y.
module tb; parameter FP=32,N=400,P=3138,L=1;
 reg clk=0; always #(P/2) clk=~clk;
 reg [95:0] x=0; wire [31:0] y; reg [95:0] xv[0:N+7]; reg [31:0] yv[0:N+7];
 lane_cell_wrap u(.clk(clk),.x(x),.y(y));
 integer t, bad=0, n=0; reg idle; reg [8*200:1] vcd, dir, sdf;
 initial begin idle=$test$plusargs("idle"); if(!$value$plusargs("dir=%s",dir)) dir=".";
  $readmemh({dir,"/x.hex"},xv); $readmemh({dir,"/y.hex"},yv);
  if($value$plusargs("sdf=%s",sdf)) $sdf_annotate(sdf,u.u);
  repeat(16) @(negedge clk);
  if($value$plusargs("vcd=%s",vcd)) $dumpfile(vcd);
  for(t=0;t<N+8;t=t+1) begin
   x = idle?0:xv[t];
   if(t==20 && $test$plusargs("vcd")) $dumpvars(0,u);
   if(t==N && $test$plusargs("vcd")) $dumpoff;
   @(posedge clk); #(P/2-50); if(!idle && t>=L && t<N) begin n=n+1; if(y!==yv[t-L]) bad=bad+1; end @(negedge clk);
  end
  $display("checked %0d vectors, %0d mismatches",n,bad); $finish; end
endmodule
