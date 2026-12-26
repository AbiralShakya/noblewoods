// CVFPU's FP32 fused multiply-add (openhwgroup/cvfpu, fpnew_fma) with three registers, distributed by its own rule: the multiply-add of our vector lane.
module cvfpu_fp32 (input logic clk, input logic [31:0] a, input logic [31:0] w, input logic [31:0] c, output logic [31:0] y);
  import fpnew_pkg::*;
  fpnew_fma #(.FpFormat(FP32), .NumPipeRegs(3), .PipeConfig(DISTRIBUTED)) fma (
    .clk_i(clk), .rst_ni(1'b1), .operands_i({c, w, a}), .is_boxed_i(3'b111), .rnd_mode_i(RNE), .op_i(FMADD), .op_mod_i(1'b0), .tag_i(1'b0), .mask_i(1'b1), .aux_i(1'b0),
    .in_valid_i(1'b1), .in_ready_o(), .flush_i(1'b0), .result_o(y), .status_o(), .extension_bit_o(), .tag_o(), .mask_o(), .aux_o(), .out_valid_o(), .out_ready_i(1'b1), .busy_o(),
    .reg_ena_i('0), .early_out_valid_o());
endmodule
