// CVFPU's multi-format fused multiply-add (openhwgroup/cvfpu, fpnew_fma_multi) as a BF16 x BF16 + FP32 cell: its ports are arrays and enumerations, so it needs these lines.
// Two registers, distributed by its own rule: before the unpacking and in the middle.
module cvfpu_bf16 (input logic clk, input logic [15:0] a, input logic [15:0] w, input logic [31:0] c, output logic [31:0] y);
  import fpnew_pkg::*;
  fpnew_fma_multi #(.FpFmtConfig(5'b10001), .NumPipeRegs(2), .PipeConfig(DISTRIBUTED)) fma (
    .clk_i(clk), .rst_ni(1'b1), .operands_i({c, 16'hFFFF, w, 16'hFFFF, a}), .is_boxed_i('1), .rnd_mode_i(RNE), .op_i(FMADD), .op_mod_i(1'b0),
    .src_fmt_i(FP16ALT), .src2_fmt_i(FP32), .dst_fmt_i(FP32), .tag_i(1'b0), .mask_i(1'b0), .aux_i(1'b0), .in_valid_i(1'b1), .in_ready_o(), .flush_i(1'b0),
    .result_o(y), .status_o(), .extension_bit_o(), .tag_o(), .mask_o(), .aux_o(), .out_valid_o(), .out_ready_i(1'b1), .busy_o(), .reg_ena_i('0), .early_out_valid_o());
endmodule
