// The other timed units of a vector lane, each between registers: CVFPU's casts (FP32, BF16, INT8, INT32; 3 registers) and its iterative FP32 divide and square root.
module lane_cast (input logic clk, rst_n, input logic [31:0] x, input logic [11:0] c, input logic v, output logic [31:0] y, output logic vo);
  logic [31:0] xr, r; logic [11:0] cr; logic vr, rv;
  always_ff @(posedge clk) begin xr <= x; cr <= c; vr <= v & rst_n; y <= r; vo <= rv; end
  fpnew_cast_multi #(.FpFmtConfig(5'b10001), .IntFmtConfig(4'b1010), .NumPipeRegs(3), .PipeConfig(fpnew_pkg::DISTRIBUTED)) u (.clk_i(clk), .rst_ni(rst_n), .operands_i(xr), .is_boxed_i('1),
    .rnd_mode_i(fpnew_pkg::roundmode_e'(cr[2:0])), .op_i(cr[3] ? fpnew_pkg::F2F : cr[4] ? fpnew_pkg::F2I : fpnew_pkg::I2F), .op_mod_i(cr[5]), .src_fmt_i(cr[6] ? fpnew_pkg::FP32 : fpnew_pkg::FP16ALT),
    .dst_fmt_i(cr[7] ? fpnew_pkg::FP32 : fpnew_pkg::FP16ALT), .int_fmt_i(cr[8] ? fpnew_pkg::INT32 : fpnew_pkg::INT8), .tag_i(1'b0), .mask_i(1'b1), .aux_i(1'b0), .in_valid_i(vr), .in_ready_o(), .flush_i(1'b0),
    .result_o(r), .status_o(), .extension_bit_o(), .tag_o(), .mask_o(), .aux_o(), .out_valid_o(rv), .out_ready_i(1'b1), .busy_o(), .reg_ena_i('0), .early_out_valid_o());
endmodule
module lane_div (input logic clk, rst_n, input logic [63:0] x, input logic sq, v, output logic [31:0] y, output logic vo, rdy);
  logic [1:0][31:0] xr; logic sr, vr, rv; logic [31:0] r;
  always_ff @(posedge clk) begin xr <= x; sr <= sq; vr <= v & rst_n; y <= r; vo <= rv; end
  fpnew_divsqrt_th_32 #(.NumPipeRegs(3), .PipeConfig(fpnew_pkg::DISTRIBUTED)) u (.clk_i(clk), .rst_ni(rst_n), .operands_i(xr), .is_boxed_i('1), .rnd_mode_i(fpnew_pkg::RNE),
    .op_i(sr ? fpnew_pkg::SQRT : fpnew_pkg::DIV), .tag_i(1'b0), .mask_i(1'b1), .aux_i(1'b0), .in_valid_i(vr), .in_ready_o(rdy), .flush_i(1'b0), .result_o(r), .status_o(), .extension_bit_o(), .tag_o(),
    .mask_o(), .aux_o(), .out_valid_o(rv), .out_ready_i(1'b1), .busy_o(), .reg_ena_i('0), .early_out_valid_o());
endmodule
