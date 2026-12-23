// Block foot: one block's exact integer sum s (S bits, value s x 2^-FRAC) times its two block scales, rounded to fp32 and
// added to the running fp32 sum r. MODE 0: scales are powers of two (OCP E8M0), arriving as 8-bit exponents.
// MODE 1: scales are E4M3 significands and exponents (NVFP4). Four pipeline stages (five in MODE 1), round to nearest even, subnormal
// results flushed, no NaN/Inf (scales bounded by the caller).
module block_foot #(parameter S=14, MODE=0, FRAC=2) (input clk, input signed [S-1:0] s, input [7:0] xs, input [7:0] ws,
                    input [31:0] r, output reg [31:0] y);
  localparam M = S + (MODE ? 8 : 0);
  reg neg1; reg [M-1:0] mag1; reg signed [10:0] e1;
  wire [S-1:0] ma = s[S-1] ? -s : s;
  wire [3:0] sx = {|xs[6:3],xs[2:0]}, sw = {|ws[6:3],ws[2:0]};
  wire [4:0] ex4 = (|xs[6:3]?xs[6:3]:4'd1) + (|ws[6:3]?ws[6:3]:4'd1);
  wire [7:0] sp = sx*sw;
  // MODE 1 has a stage of its own for the product of the two scales
  reg [S-1:0] ma0; reg neg0; reg [7:0] sp0; reg [4:0] ex0; reg [31:0] r0;
  always @(posedge clk) begin ma0 <= ma; neg0 <= s[S-1]; sp0 <= sp; ex0 <= ex4; r0 <= r; end
  always @(posedge clk) begin
    neg1 <= MODE ? neg0 : s[S-1];
    if (MODE) begin mag1 <= ma0*sp0; e1 <= $signed({6'b0,ex0}) - 20 - FRAC; end   // 2^(ea-7-3) each
    else      begin mag1 <= ma;    e1 <= $signed({3'b0,xs}) + $signed({3'b0,ws}) - 254 - FRAC; end
  end
  // stage 2: normalise, round to 24 bits
  integer i; reg [5:0] lz; always @* begin lz=0; for(i=0;i<M;i=i+1) if (mag1[i]) lz=i; end
  localparam X = (M>26)?M:26;
  wire [X-1:0] nm = {mag1,{(X-M){1'b0}}} << (M-1-lz);
  wire up = (X>26) ? (nm[X-25] & (|(nm << 25) | nm[X-24])) : 1'b0;
  wire [24:0] rm = {1'b0,nm[X-1 -: 24]} + up;
  reg z2, neg2; reg [23:0] m2; reg signed [10:0] e2;
  always @(posedge clk) begin z2 <= ~|mag1; neg2 <= neg1; m2 <= rm[24]?rm[24:1]:rm[23:0];
    e2 <= e1 + $signed({5'b0,lz}) + rm[24] + 127; end
  // stage 3: align and add
  reg [31:0] r2, r1; always @(posedge clk) begin r1 <= MODE ? r0 : r; r2 <= r1; end
  wire bz = z2 | (e2<=0);
  wire [7:0] ea = r2[30:23], eb = bz ? 8'd0 : e2[7:0];
  wire [23:0] fa = |ea ? {1'b1,r2[22:0]} : 24'd0, fb = bz ? 24'd0 : m2;
  wire sw3 = {eb,fb} > {ea,fa};
  wire [7:0] eh = sw3?eb:ea, el = sw3?ea:eb; wire [23:0] fh = sw3?fb:fa, fl = sw3?fa:fb;
  wire sh3 = sw3?neg2:r2[31], sl3 = sw3?r2[31]:neg2;
  wire [7:0] df = eh-el; wire [50:0] wide = {fl,27'b0} >> ((df>8'd27) ? 5'd27 : df[4:0]);
  wire [26:0] al = {wide[50:25], |wide[24:0]};
  reg [27:0] m3; reg [7:0] e3; reg s3;
  always @(posedge clk) begin m3 <= (sh3==sl3) ? {1'b0,fh,3'b0}+al : {1'b0,fh,3'b0}-al; e3 <= eh; s3 <= sh3; end
  // stage 4: normalise, round
  integer j; reg [4:0] l4; always @* begin l4=0; for(j=0;j<28;j=j+1) if (m3[j]) l4=j; end
  wire [27:0] n4 = m3 << (5'd27-l4); wire u4 = n4[3] & (|n4[2:0] | n4[4]);
  wire [24:0] r4 = {1'b0,n4[27:4]} + u4; wire signed [9:0] e4 = $signed({2'b0,e3}) + $signed({5'b0,l4}) - 26 + r4[24];
  always @(posedge clk) y <= (~|m3 || e4<=0) ? 32'd0 : {s3, e4[7:0], r4[24] ? 23'd0 : r4[22:0]};
endmodule
