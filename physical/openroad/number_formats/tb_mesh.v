`timescale 1ps/1ps
module tb; parameter FMT=0,W=32,GEM=0,N=400,P=3138,START=8; localparam AB=(FMT==2)?4:8, WB=(FMT==1||FMT==2)?4:8, DW=GEM?W:WB, R=4,C=4;
 reg clk=0; always #(P/2) clk=~clk;
 reg [R*AB-1:0] a=0; reg [C*W-1:0] b=0; reg [C*DW-1:0] d=0; reg [C*8-1:0] ctl=0; wire [C*W-1:0] q; wire [C*DW-1:0] dq; wire [C*8-1:0] ctlq; wire [R*AB-1:0] aq;
`ifdef GLS
 format_mesh_wrap
`else
 format_mesh #(.FMT(FMT),.W(W),.GEM(GEM))
`endif
  u(.clk(clk),.a(a),.b(b),.d(d),.ctl(ctl),.q(q),.dq(dq),.ctlq(ctlq),.aq(aq));
 reg [R*AB-1:0] av[0:N+40]; reg [C*W-1:0] bv[0:N+40]; reg [C*DW-1:0] dv[0:15]; reg [C*8-1:0] cv[0:15]; reg [C*W-1:0] qv[0:N+40];
 integer t, bad=0, n=0; reg idle; reg [8*200:1] vcd, dir, sdf;
 initial begin idle=$test$plusargs("idle"); if(!$value$plusargs("dir=%s",dir)) dir=".";
  $readmemh({dir,"/a.hex"},av); $readmemh({dir,"/b.hex"},bv); $readmemh({dir,"/d.hex"},dv); $readmemh({dir,"/c.hex"},cv); $readmemh({dir,"/q.hex"},qv);
`ifdef GLS
  if($value$plusargs("sdf=%s",sdf)) $sdf_annotate(sdf,u.u);
`endif
  @(negedge clk);
  for(t=0;t<16;t=t+1) begin d=dv[t]; ctl=cv[t]; @(negedge clk); end
  if($value$plusargs("vcd=%s",vcd)) begin $dumpfile(vcd); end
  for(t=0;t<N+8;t=t+1) begin
   a = idle?0:av[t]; b = idle?0:bv[t];
   if(t==20 && $test$plusargs("vcd")) $dumpvars(0,u);
   if(t==N && $test$plusargs("vcd")) $dumpoff;
   @(posedge clk); #(P/2-50); if(!idle && t>=START && t<N) begin n=n+1; if(q!==qv[t]) bad=bad+1; end @(negedge clk);
  end
  $display("checked %0d vectors, %0d mismatches",n,bad); $finish; end
endmodule
