// Full-swing launch and capture lane for the ASAP7 RVT 7.5-track library.
// The driven net is the on-die channel. Package transceivers have separate boundaries.
module nw_parallel_link #(parameter LANES = 16) (
    input wire clk,
    input wire [LANES-1:0] din,
    output wire [LANES-1:0] dout
);
    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : lane
            wire launched, inverted, channel, received;
            DFFHQNx1_ASAP7_75t_R launch (.CLK(clk), .D(din[i]), .QN(launched));
            INVx3_ASAP7_75t_R first_driver (.A(launched), .Y(inverted));
            INVx11_ASAP7_75t_R final_driver (.A(inverted), .Y(channel));
            BUFx2_ASAP7_75t_R receiver (.A(channel), .Y(received));
            DFFHQNx1_ASAP7_75t_R capture (.CLK(clk), .D(received), .QN(dout[i]));
        end
    endgenerate
endmodule
