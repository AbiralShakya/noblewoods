// The stored blocks of data/openroad/nangate45_gemmini_blocks.json, written again in Verilog from Gemmini's PE.scala (8c3f992), CharacterizeMeshBlock.scala, RocketFloatMac.scala and Rocket Chip's
// MulAddRecFNPipe (ece7b9a), with the same modules, so that keeping or dissolving the hierarchy means the same. FMT 1: BF16 x BF16 + FP32, two registers in the multiply-add. FMT 0: INT8, 32-bit sum, none.
// CHAIN 1: weights and tags step down the array in registers, as in Gemmini. CHAIN 0: a weight comes over a bus into the cell's shadow register, as in our slices.
module MulAddRecFNPipe (input clk, input validin, input [1:0] op, input [32:0] a, input [32:0] b, input [32:0] c, input [2:0] rm, output [32:0] out);
  wire [23:0] ma, mb; wire [47:0] mc; wire [5:0] cs; wire signed [9:0] se; wire [4:0] cd; wire [25:0] hi;
  mulAddRecFNToRaw_preMul #(8,24) pre (.control(1'b1), .op(op), .a(a), .b(b), .c(c), .roundingMode(rm), .mulAddA(ma), .mulAddB(mb), .mulAddC(mc),
    .intermed_compactState(cs), .intermed_sExp(se), .intermed_CDom_CAlignDist(cd), .intermed_highAlignedSigC(hi));
  wire [48:0] sum = ({24'b0,ma} * mb) + mc;
  reg [48:0] mr; reg [46:0] ms; reg [2:0] r1, r2m; reg v1; reg [41:0] r2;
  always @(posedge clk) begin v1 <= validin; if (validin) begin mr <= sum; ms <= {cs,se,cd,hi}; r1 <= rm; end end
  wire iv, nan, inf, zero, sign; wire signed [9:0] oe; wire [26:0] os; wire [4:0] f;
  mulAddRecFNToRaw_postMul #(8,24) post (.intermed_compactState(ms[46:41]), .intermed_sExp(ms[40:31]), .intermed_CDom_CAlignDist(ms[30:26]), .intermed_highAlignedSigC(ms[25:0]),
    .mulAddResult(mr), .roundingMode(r1), .invalidExc(iv), .out_isNaN(nan), .out_isInf(inf), .out_isZero(zero), .out_sign(sign), .out_sExp(oe), .out_sig(os));
  always @(posedge clk) if (v1) begin r2 <= {iv,nan,inf,zero,sign,oe,os}; r2m <= r1; end
  roundRawFNToRecFN #(8,24,0) rnd (.control(1'b1), .invalidExc(r2[41]), .infiniteExc(1'b0), .in_isNaN(r2[40]), .in_isInf(r2[39]), .in_isZero(r2[38]),
    .in_sign(r2[37]), .in_sExp(r2[36:27]), .in_sig(r2[26:0]), .roundingMode(r2m), .out(out), .exceptionFlags(f));
endmodule
module MacUnit_bf16 (input clk, input valid, input [15:0] a, input [15:0] b, input [31:0] c, output [31:0] d);
  wire [16:0] ar, br; wire [32:0] cr, aw, bw, o; wire [4:0] fa, fb;
  fNToRecFN #(8,8) ra (.in(a), .out(ar)); fNToRecFN #(8,8) rb (.in(b), .out(br)); fNToRecFN #(8,24) rc (.in(c), .out(cr));
  recFNToRecFN #(8,8,8,24) wa (.control(1'b1), .in(ar), .roundingMode(3'b0), .out(aw), .exceptionFlags(fa));
  recFNToRecFN #(8,8,8,24) wb (.control(1'b1), .in(br), .roundingMode(3'b0), .out(bw), .exceptionFlags(fb));
  MulAddRecFNPipe mac (.clk(clk), .validin(valid), .op(2'b0), .a(aw), .b(bw), .c(cr), .rm(3'b0), .out(o));
  recFNToFN #(8,24) back (.in(o), .out(d));
endmodule
module MacUnit_int8 (input signed [7:0] a, input signed [7:0] b, input signed [31:0] c, output signed [31:0] d);
  wire signed [15:0] p = a * b; assign d = c + p;
endmodule
module PE #(parameter FMT = 1, W = 16, CHAIN = 1) (input clk, input [W-1:0] a, input [31:0] b, input [31:0] d, input [6:0] ctl, input id, input last, input valid,
    output [W-1:0] oa, output [31:0] ob, output [31:0] oc, output [6:0] octl, output oid, output olast, output ovalid);
  reg [W-1:0] c1, c2; reg last_s; wire prop = ctl[0];
  always @(posedge clk) if (valid) begin last_s <= prop; if (prop) c1 <= d[W-1:0]; else c2 <= d[W-1:0]; end
  generate if (FMT) begin : f MacUnit_bf16 mac_unit (.clk(clk), .valid(valid), .a(a), .b(prop ? c2 : c1), .c(b), .d(ob)); end
  else begin : i MacUnit_int8 mac_unit (.a(a), .b(prop ? c2 : c1), .c(b), .d(ob)); end endgenerate
  assign oa = a; assign oc = {{(32-W){1'b0}}, prop ? c1 : c2}; assign octl = ctl; assign oid = id; assign olast = last; assign ovalid = valid;
endmodule
module MeshBlock (clock, reset, in_a, in_b, in_d, in_t, out_a, out_b, out_c, out_t);
  parameter FMT = 1, CHAIN = 1, N = 8; localparam W = FMT ? 16 : 8, L = FMT ? 2 : 0, V = L + 1;
  input clock, reset; input [N*W-1:0] in_a; input [N*32-1:0] in_b, in_d; input [N*10-1:0] in_t;                  // tag: valid, last, id, control
  output [N*W-1:0] out_a; output [N*32-1:0] out_b, out_c; output [N*10-1:0] out_t;
  genvar r, c, k;
  wire [W-1:0] ah [0:N-1][0:N]; wire [31:0] bv [0:N][0:N-1], dv [0:N][0:N-1]; wire [9:0] tv [0:N][0:N-1];
  generate for (r = 0; r < N; r = r + 1) begin : gr
    assign ah[r][0] = in_a[r*W +: W]; assign out_a[r*W +: W] = ah[r][N];
    for (c = 0; c < N; c = c + 1) begin : gc
      reg [W-1:0] ar; reg [31:0] br; reg [L:0] vb; wire [31:0] dd; wire [9:0] td;
      always @(posedge clock) ar <= ah[r][c];
      wire bvalid; if (L == 0) assign bvalid = tv[r][c][9]; else begin : gb reg [L-1:0] s; always @(posedge clock) s <= {s, tv[r][c][9]}; assign bvalid = s[L-1]; end
      always @(posedge clock) if (bvalid) br <= bv[r][c];
      if (CHAIN) begin : ch
        for (k = 0; k < V; k = k + 1) begin : gk
          reg [31:0] d; reg [9:0] t; wire [31:0] di; wire [9:0] ti;
          if (k == 0) begin : z assign di = dv[r][c]; assign ti = tv[r][c]; end else begin : z assign di = gk[k-1].d; assign ti = gk[k-1].t; end
          always @(posedge clock) begin if (ti[9]) d <= di; t[9:7] <= ti[9:7]; if (ti[9]) t[6:0] <= ti[6:0]; end
        end
        assign dd = gk[V-1].d; assign td = gk[V-1].t;
      end else begin : bus                                                             // the bus's end: no chain. The tag still steps with the wave, one bit each of valid and swap
        reg [1:0] t; always @(posedge clock) t <= {tv[r][c][9], tv[r][c][0]};
        assign dd = in_d[c*32 +: 32]; assign td = {t[1], 8'b0, t[0]};
      end
      PE #(FMT, W, CHAIN) pe (.clk(clock), .a(ar), .b(br), .d(dd), .ctl(td[6:0]), .id(td[7]), .last(td[8]), .valid(td[9]), .oa(ah[r][c+1]), .ob(bv[r+1][c]), .oc(dv[r+1][c]),
        .octl(tv[r+1][c][6:0]), .oid(tv[r+1][c][7]), .olast(tv[r+1][c][8]), .ovalid(tv[r+1][c][9]));
    end end
    for (c = 0; c < N; c = c + 1) begin : ge
      assign bv[0][c] = in_b[c*32 +: 32]; assign dv[0][c] = in_d[c*32 +: 32]; assign tv[0][c] = in_t[c*10 +: 10];
      assign out_b[c*32 +: 32] = bv[N][c]; assign out_c[c*32 +: 32] = dv[N][c]; assign out_t[c*10 +: 10] = tv[N][c];
    end endgenerate
endmodule

// The two parts whose difference is the finding: 24 x 24 bits, and the 8 x 8 that are never zero, each added to 48 bits and registered.
module part_mul24 (input clock, input reset, input [23:0] a, w, input [47:0] c, output reg [48:0] q); always @(posedge clock) q <= ({24'b0,a}*w) + c; endmodule
module part_mul8 (input clock, input reset, input [7:0] a, w, input [47:0] c, output reg [48:0] q); always @(posedge clock) q <= {({8'b0,a}*w),32'b0} + c; endmodule
