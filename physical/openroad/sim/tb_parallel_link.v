`timescale 1ps/1ps
module tb_parallel_link;
    parameter PERIOD_PS = 500;
    parameter CYCLES = 128;
    reg clk = 0;
    reg [15:0] din = 0;
    reg [15:0] expected = 0;
    wire [15:0] dout;
    reg [31:0] state = 32'h95fa30b2;
    integer pattern, cycle;
    nw_parallel_link dut (.clk(clk), .din(din), .dout(dout));

    always #(PERIOD_PS / 2) clk = ~clk;

    initial begin
        if (!$value$plusargs("pattern=%d", pattern))
            $fatal(1, "specify pattern 0 (held), 1 (alternating) or 2 (PRBS)");
        repeat (3) @(negedge clk);
        $dumpfile("activity.vcd");
        $dumpvars(0, dut);
        for (cycle = 0; cycle < CYCLES; cycle = cycle + 1) begin
            case (pattern)
                0: din = 0;
                1: din = {16{cycle[0]}};
                2: begin
                    state = state ^ (state << 13);
                    state = state ^ (state >> 17);
                    state = state ^ (state << 5);
                    din = state[15:0];
                end
                default: $fatal(1, "unknown pattern");
            endcase
            @(posedge clk);
            #1;
            if (dout !== expected)
                $fatal(1, "capture at cycle %0d: got %h, expected %h", cycle, dout, expected);
            expected = din;
            @(negedge clk);
        end
        @(posedge clk);
        #1;
        if (dout !== expected)
            $fatal(1, "last capture: got %h, expected %h", dout, expected);
        @(negedge clk);
        $display("Checked %0d useful lane bits over %0d clock slots", CYCLES * 16, CYCLES + 1);
        $finish;
    end
endmodule
