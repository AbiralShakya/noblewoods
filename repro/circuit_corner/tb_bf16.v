`timescale 1ps/1ps
// Loads the weights, then one sum per column and clock. +idle: clock only. HALF is half the simulated period.
module tb; parameter STAGES=2, N=300, HALF=6000; localparam L=STAGES+1;
 reg clk=0; always #HALF clk=~clk;
 reg [31:0] a=0; reg [63:0] b=0, d=0; reg [15:0] ctl=0; wire [63:0] q, dq; wire [15:0] ctlq; wire [31:0] aq;
`ifdef GLS
 bf16_mesh_wrap
`else
 bf16_mesh #(.STAGES(STAGES))
`endif
  u(.clk(clk),.a(a),.b(b),.d(d),.ctl(ctl),.q(q),.dq(dq),.ctlq(ctlq),.aq(aq));
 reg [31:0] av[0:N+59]; reg [63:0] bv[0:N+59], qv[0:N+59], dv[0:1]; integer t, bad=0, n=0; reg idle; reg [8*200:1] vcd, dir, sdf;
 initial begin idle=$test$plusargs("idle"); if(!$value$plusargs("dir=%s",dir)) dir=".";
  $readmemh({dir,"/a.hex"},av); $readmemh({dir,"/b.hex"},bv); $readmemh({dir,"/q.hex"},qv); $readmemh({dir,"/d.hex"},dv);
`ifdef GLS
  if($value$plusargs("sdf=%s",sdf)) $sdf_annotate(sdf,u.u);
`endif
  // the chain moves a row every 2 clocks into the first bank (load, prop 0); then prop 1 computes from it
  @(negedge clk); ctl=16'h0101; d=dv[0]; @(negedge clk); @(negedge clk); d=dv[1]; @(negedge clk); ctl=16'h0202; d=0; repeat(14) @(negedge clk);
  if($value$plusargs("vcd=%s",vcd)) $dumpfile(vcd);
  for(t=0;t<N+12;t=t+1) begin
   a=idle?0:av[t]; b=idle?0:bv[t]; if(t==20 && $test$plusargs("vcd")) $dumpvars(0,u); if(t==N && $test$plusargs("vcd")) $dumpoff;
   @(posedge clk); #(HALF-50); if(!idle && t>=2*L+2 && t<N) begin n=n+1; if(q!==qv[t]) bad=bad+1; end @(negedge clk);
  end
  $display("checked %0d vectors, %0d mismatches",n,bad); $finish; end
endmodule
