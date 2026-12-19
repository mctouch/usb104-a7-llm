// Diagnostic: pure-RTL UART beacon at 115200 from the raw 100 MHz clock (no CPU, no BUFG divider).
module uart_test(input wire clk, input wire uart_rx, output reg uart_tx = 1'b1, output wire [3:0] led);
    reg [9:0]  div = 0;      // 100e6/115200 = 868
    reg [3:0]  bitn = 0;
    reg [2:0]  chn = 0;
    reg [23:0] gap = 0;
    reg [9:0]  sh = 10'h3ff;
    reg [25:0] hb = 0;
    reg        rx_seen = 0;
    wire [7:0] ch = chn == 0 ? "U" : chn == 1 ? "S" : chn == 2 ? "B" : chn == 3 ? "1" : chn == 4 ? "0" : chn == 5 ? "4" : chn == 6 ? (rx_seen ? "+" : "-") : 8'h0a;
    always @(posedge clk) begin
        hb <= hb + 1;
        if (!uart_rx) rx_seen <= 1;
        if (bitn == 0) begin
            if (gap != 0) gap <= gap - 1;
            else begin sh <= {1'b1, ch, 1'b0}; bitn <= 10; div <= 0; end
        end else begin
            uart_tx <= sh[0];
            if (div == 867) begin
                div <= 0; sh <= {1'b1, sh[9:1]}; bitn <= bitn - 1;
                if (bitn == 1) begin
                    uart_tx <= 1'b1;
                    chn <= chn + 1;
                    gap <= (chn == 7) ? 24'd5000000 : 24'd2000;
                end
            end else div <= div + 1;
        end
    end
    assign led = {rx_seen, uart_rx, uart_tx, hb[25]};
endmodule
