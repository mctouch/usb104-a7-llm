// Diagnostic: find out which of U12 / V12 is driven by the FTDI (host -> FPGA) without ever
// risking contention.  Both pins start as inputs; the pin on which the host is seen
// transmitting (>= 16 falling edges) is the FPGA's RX, and only then is the other pin driven.
module uart_detect(input wire clk, inout wire pin_u12, inout wire pin_v12, output wire [3:0] led);
    reg [2:0] su = 3'b111, sv = 3'b111;
    reg [4:0] eu = 0, ev = 0;
    reg       det = 0, tx_on_v = 0;
    reg       txd = 1'b1;
    assign pin_u12 = (det && !tx_on_v) ? txd : 1'bz;
    assign pin_v12 = (det &&  tx_on_v) ? txd : 1'bz;

    reg [9:0]  div = 0;
    reg [3:0]  bitn = 0;
    reg [3:0]  chn = 0;
    reg [23:0] gap = 0;
    reg [9:0]  sh = 10'h3ff;
    wire [7:0] ch = chn == 0 ? "R" : chn == 1 ? "X" : chn == 2 ? "=" : chn == 3 ? (tx_on_v ? "U" : "V") :
                    chn == 4 ? "1" : chn == 5 ? "2" : chn == 6 ? " " : chn == 7 ? "T" : chn == 8 ? "X" : chn == 9 ? "=" :
                    chn == 10 ? (tx_on_v ? "V" : "U") : chn == 11 ? "1" : chn == 12 ? "2" : 8'h0a;
    always @(posedge clk) begin
        su <= {su[1:0], pin_u12};
        sv <= {sv[1:0], pin_v12};
        if (!det) begin
            if (su[2] && !su[1] && !(&eu)) eu <= eu + 1;
            if (sv[2] && !sv[1] && !(&ev)) ev <= ev + 1;
            if (eu >= 16 && ev == 0) begin det <= 1; tx_on_v <= 1; end   // host talks on U12 -> we drive V12
            if (ev >= 16 && eu == 0) begin det <= 1; tx_on_v <= 0; end   // host talks on V12 -> we drive U12
            gap <= 24'd10000000;
        end else if (bitn == 0) begin
            if (gap != 0) gap <= gap - 1;
            else begin sh <= {1'b1, ch, 1'b0}; bitn <= 10; div <= 0; end
        end else begin
            txd <= sh[0];
            if (div == 867) begin
                div <= 0; sh <= {1'b1, sh[9:1]}; bitn <= bitn - 1;
                if (bitn == 1) begin
                    txd <= 1'b1;
                    chn <= (chn == 13) ? 4'd0 : chn + 4'd1;
                    gap <= (chn == 13) ? 24'd5000000 : 24'd2000;
                end
            end else div <= div + 1;
        end
    end
    assign led = {det, tx_on_v, |eu, |ev};
endmodule
