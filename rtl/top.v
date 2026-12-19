// USB104 A7 top level: 100 MHz oscillator -> /2 -> BUFG -> 50 MHz system clock.
`default_nettype none
module top (
    input  wire       clk,        // E3, 100 MHz
    input  wire [1:0] btn,        // btn[0] = reset (active high)
    input  wire       uart_rx,    // U12 (FTDI TXD -> FPGA)
    output wire       uart_tx,    // V12 (FPGA -> FTDI RXD)
    output wire [3:0] led
);
    reg div = 1'b0;
    always @(posedge clk) div <= ~div;
    wire clk50;
    BUFG bufg_i (.I(div), .O(clk50));

    reg [2:0]  btn_s = 3'b000;
    reg [15:0] rst_cnt = 16'd0;
    always @(posedge clk50) begin
        btn_s <= {btn_s[1:0], btn[0]};
        if (btn_s[2]) rst_cnt <= 16'd0;
        else if (!rst_cnt[15]) rst_cnt <= rst_cnt + 16'd1;
    end

    soc #(.UART_DIV(434)) soc_i (   // 50 MHz / 115200
        .clk(clk50), .resetn(rst_cnt[15]),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led)
    );
endmodule
`default_nettype wire
