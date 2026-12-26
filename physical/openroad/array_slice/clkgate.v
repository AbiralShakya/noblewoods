// NanGate45's clock gate, which its Liberty file describes with a state table that lib2verilog.py does not read
module CLKGATE_X1 (input CK, input E, output GCK); reg q; always @(CK or E) if (!CK) q = E; and (GCK, CK, q); specify (CK => GCK) = 0; endspecify endmodule
module CLKGATE_X2 (input CK, input E, output GCK); reg q; always @(CK or E) if (!CK) q = E; and (GCK, CK, q); specify (CK => GCK) = 0; endspecify endmodule
module CLKGATE_X4 (input CK, input E, output GCK); reg q; always @(CK or E) if (!CK) q = E; and (GCK, CK, q); specify (CK => GCK) = 0; endspecify endmodule
module CLKGATE_X8 (input CK, input E, output GCK); reg q; always @(CK or E) if (!CK) q = E; and (GCK, CK, q); specify (CK => GCK) = 0; endspecify endmodule
