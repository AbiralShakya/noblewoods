// The path that sets a vector lane's clock: CVFPU's FP32 fused multiply-add with REGS distributed pipeline registers (3 is the engine's bank
// default), between operand and result registers. The divider, casts and integer unit of the full lane are left out.
module fma_lane #(parameter REGS=3) (input logic clk, rst_n, input logic [95:0] x, input logic [3:0] op, input logic v, output logic [31:0] y, output logic vo);
  logic [2:0][31:0] xr; logic [3:0] opr; logic vr, rv; logic [31:0] r;
  always_ff @(posedge clk) begin xr <= x; opr <= op; vr <= v & rst_n; y <= r; vo <= rv; end
  fpnew_fma #(.FpFormat(fpnew_pkg::FP32), .NumPipeRegs(REGS), .PipeConfig(fpnew_pkg::DISTRIBUTED)) u (.clk_i(clk), .rst_ni(rst_n), .operands_i(xr), .is_boxed_i(3'b111),
    .rnd_mode_i(fpnew_pkg::RNE), .op_i(fpnew_pkg::operation_e'({2'b0, opr[1:0]})), .op_mod_i(opr[2]), .tag_i(1'b0), .mask_i(1'b1), .aux_i(1'b0), .in_valid_i(vr), .in_ready_o(), .flush_i(1'b0),
    .result_o(r), .status_o(), .extension_bit_o(), .tag_o(), .mask_o(), .aux_o(), .out_valid_o(rv), .out_ready_i(1'b1), .busy_o(), .reg_ena_i('0), .early_out_valid_o());
endmodule
