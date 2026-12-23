`timescale 1ps/1ps
module tb; parameter S=14,MODE=0,FRAC=2,N=3000; localparam P=3138; reg clk=0; always #(P/2) clk=~clk;
 reg [S-1:0] s=0; reg [7:0] xs=0,ws=0; reg [31:0] r=0; wire [31:0] y;
`ifdef GLS
 block_foot_wrap
`else
 block_foot #(.S(S),.MODE(MODE),.FRAC(FRAC))
`endif
  u(.clk(clk),.s(s),.xs(xs),.ws(ws),.r(r),.y(y));
 reg [S+47:0] iv[0:N-1]; reg [31:0] ov[0:N-1]; integer t,bad=0; reg idle; reg [8*200:1] vcd,dir,sdf;
 initial begin idle=$test$plusargs("idle"); if(!$value$plusargs("dir=%s",dir)) dir="."; $readmemh({dir,"/i.hex"},iv); $readmemh({dir,"/o.hex"},ov);
`ifdef GLS
  if($value$plusargs("sdf=%s",sdf)) $sdf_annotate(sdf,u.u);
`endif
  if($value$plusargs("vcd=%s",vcd)) $dumpfile(vcd);
  @(negedge clk);
  for(t=0;t<(($test$plusargs("vcd"))?500:N);t=t+1) begin {s,xs,ws,r}=idle?0:iv[t]; if(t==20&&$test$plusargs("vcd")) $dumpvars(0,u); @(posedge clk); #(P/2-50);
   if(!idle&&t>=5) if(y!==ov[t-3-MODE]) begin bad=bad+1; if(bad<4) $display("t%0d y %h want %h in %h",t,y,ov[t-3-MODE],iv[t-3-MODE]); end @(negedge clk); end
  $display("checked %0d vectors, %0d mismatches",t-5,bad); $finish; end
endmodule
