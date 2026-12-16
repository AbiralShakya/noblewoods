// nw_link_lane_nangate45.v -- one bank of parallel-link lanes, structural (Nangate45 cells)
//
// A lane is the boundary logic of a single-ended parallel link bit:
//   TX: launch flop (DFF_X1) -> driver chain (INV_X4 -> INV_X16, non-inverting, fanout-4 taper)
//       -> tx_out pin (the wire / bond / bump of the link is outside the cell)
//   RX: rx_in pin -> receiver (BUF_X2) -> capture flop (DFF_X1)
// The cells are instantiated by name so synthesis cannot restructure the lane; ORFS placement,
// CTS and routing then give its real placed area and how tightly lanes stack along the bank
// edge (pins at the lane pitch). TX and RX banks are separate designs because the two ends of
// a link sit on different dies (3D/2.5D) or at opposite ends of a wire (2D).

module nw_link_tx_bank #(parameter LANES = 32) (
    input  wire             clk,
    input  wire [LANES-1:0] din,
    output wire [LANES-1:0] tx_out
);
    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : g_lane
            wire q, n1;
            DFF_X1  u_launch (.D(din[i]), .CK(clk), .Q(q), .QN());
            INV_X4  u_drv1   (.A(q),  .ZN(n1));
            INV_X16 u_drv2   (.A(n1), .ZN(tx_out[i]));
        end
    endgenerate
endmodule

module nw_link_rx_bank #(parameter LANES = 32) (
    input  wire             clk,
    input  wire [LANES-1:0] rx_in,
    output wire [LANES-1:0] dout
);
    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : g_lane
            wire r;
            BUF_X2  u_rcv     (.A(rx_in[i]), .Z(r));
            DFF_X1  u_capture (.D(r), .CK(clk), .Q(dout[i]), .QN());
        end
    endgenerate
endmodule
