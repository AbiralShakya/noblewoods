// A vector lane's casts from Berkeley HardFloat 1 with one register per stage: op 0 INT32 to FP32, 1 INT8 to FP32, 2 FP32 to INT32, 3 FP32 to INT8 (saturating),
// 4 FP32 to BF16, 5 BF16 to FP32. Ties to even. Operand register, one register inside, result register.
module lane_cast_hf (input clk, input [31:0] x, input [2:0] op, output reg [31:0] y);
  reg [31:0] xr; reg [2:0] o0, o1; always @(posedge clk) begin xr <= x; o0 <= op; o1 <= o0; end
  // integer in: absolute value, leading zeros and shift; then round
  wire [31:0] ix = (o0 == 1) ? {{24{xr[7]}}, xr[7:0]} : xr; wire iz, is; wire signed [7:0] ie; wire [32:0] ig;
  iNToRawFN #(32) ir (.signedIn(1'b1), .in(ix), .isZero(iz), .sign(is), .sExp(ie), .sig(ig));
  reg rz, rs; reg signed [7:0] re; reg [32:0] rg; always @(posedge clk) {rz, rs, re, rg} <= {iz, is, ie, ig};
  wire [32:0] fr; wire [4:0] e0, e1; wire [31:0] fi;
  roundAnyRawFNToRecFN #(6, 32, 8, 24, `flRoundOpt_sigMSBitAlwaysZero | `flRoundOpt_neverUnderflows) rd (.control(1'b1), .invalidExc(1'b0), .infiniteExc(1'b0), .in_isNaN(1'b0), .in_isInf(1'b0),
    .in_isZero(rz), .in_sign(rs), .in_sExp(re), .in_sig(rg), .roundingMode(3'b0), .out(fr), .exceptionFlags(e0));
  recFNToFN #(8,24) fo (.in(fr), .out(fi));
  // float in: to integer in one stage, then clamp
  wire [32:0] xf; fNToRecFN #(8,24) rx (.in(xr), .out(xf)); wire [31:0] n; wire [2:0] e2; recFNToIN #(8,24,32) ti (.control(1'b1), .in(xf), .roundingMode(3'b0), .signedOut(1'b1), .out(n), .intExceptionFlags(e2));
  reg [31:0] nr; always @(posedge clk) nr <= n; wire hi = !nr[31] && |nr[30:7], lo = nr[31] && !(&nr[30:7]);
  // float in: unpack, then round to 8 significant bits
  wire an, ai, az, as; wire signed [9:0] ae; wire [24:0] ag; recFNToRawFN #(8,24) rw (.in(xf), .isNaN(an), .isInf(ai), .isZero(az), .sign(as), .sExp(ae), .sig(ag));
  reg [38:0] a1; always @(posedge clk) a1 <= {an, ai, az, as, ae, ag}; wire [16:0] br; wire [15:0] b;
  roundAnyRawFNToRecFN #(8, 24, 8, 8, `flRoundOpt_sigMSBitAlwaysZero) rb (.control(1'b1), .invalidExc(1'b0), .infiniteExc(1'b0), .in_isNaN(a1[38]), .in_isInf(a1[37]), .in_isZero(a1[36]), .in_sign(a1[35]),
    .in_sExp(a1[34:25]), .in_sig(a1[24:0]), .roundingMode(3'b0), .out(br), .exceptionFlags(e1));
  recFNToFN #(8,8) bo (.in(br), .out(b)); reg [15:0] w; always @(posedge clk) w <= xr[15:0];
  always @(posedge clk) case (o1) 0, 1: y <= fi; 2: y <= nr; 3: y <= hi ? 32'd127 : lo ? -32'd128 : nr; 4: y <= {16'b0, b}; default: y <= {w, 16'b0}; endcase
endmodule
