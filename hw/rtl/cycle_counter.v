// Free-running cycle counter for seizure_accel's timestamp port (SPEC.md, Phase 7, H1;
// decisions D73, D75).
//
// The HLS IP reads `timestamp`, an ap_none input, at its first input word, around the CNN
// and after its last output word, and reports the differences as cycles_total and
// cycles_compute. Phase 8's block design drives that port from this counter, clocked and
// reset with the IP itself (same clock, so no clock-domain crossing), so the differences
// count the IP's clock cycles. The IP subtracts modulo 2^32, so even a wrap would give the
// right difference for any interval shorter than 2^32 cycles (43 s at 100 MHz); 64 bits
// do not wrap in practice (5,800 years at 100 MHz).
//
// The X_INTERFACE attributes tell Vivado's block design (a module reference, Task 8.1)
// that clk is a clock and rst_n its active-low reset, rather than leaving it to infer
// them from the port names (decisions D82). Other tools ignore them.
`timescale 1ns / 1ps
`default_nettype none

module cycle_counter #(
    parameter integer WIDTH = 64
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst_n" *)
    input  wire             clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire             rst_n,  // synchronous, active low: the IP's ap_rst_n
    output reg  [WIDTH-1:0] count
);
    always @(posedge clk) begin
        if (!rst_n) begin
            count <= {WIDTH{1'b0}};
        end else begin
            count <= count + 1'b1;
        end
    end
endmodule

`default_nettype wire
