// SoC: PicoRV32 (RV32IM) + 32 KiB RAM + UART + cycle counter + llm_accel custom IP.
//   0x0000_0000 RAM            0x1000_0000 VRAM (int16)      0x2000_0000 BMEM (int9)
//   0x4000_0000 UART data      0x4000_0004 UART status {rx_valid, tx_busy}
//   0x4000_0010 cycles[31:0] (latches hi)   0x4000_0014 cycles[63:32]   0x4000_0018 LED
//   0x5000_0000 MAC registers
`default_nettype none
module simple_uart #(parameter DIV = 434) (
    input  wire       clk,
    input  wire       resetn,
    input  wire       rx,
    output reg        tx = 1'b1,
    input  wire [7:0] tx_data,
    input  wire       tx_wr,
    output wire       tx_busy,
    output reg  [7:0] rx_data = 0,
    output reg        rx_valid = 0,
    input  wire       rx_rd
);
    reg [9:0]  tx_sh = 10'h3ff;
    reg [3:0]  tx_cnt = 0;
    reg [15:0] tx_div = 0;
    assign tx_busy = (tx_cnt != 0);
    always @(posedge clk) begin
        if (!resetn) begin
            tx_cnt <= 0; tx <= 1'b1;
        end else if (tx_cnt == 0) begin
            if (tx_wr) begin
                tx_sh  <= {1'b1, tx_data, 1'b0};
                tx_cnt <= 4'd10;
                tx_div <= 0;
            end
        end else begin
            tx <= tx_sh[0];
            if (tx_div == DIV - 1) begin
                tx_div <= 0;
                tx_sh  <= {1'b1, tx_sh[9:1]};
                tx_cnt <= tx_cnt - 4'd1;
                if (tx_cnt == 4'd1) tx <= 1'b1;
            end else tx_div <= tx_div + 16'd1;
        end
    end

    reg [2:0]  rx_s = 3'b111;
    reg [3:0]  rx_cnt = 0;      // 0 idle, 1 start, 2..9 data, 10 stop
    reg [15:0] rx_div = 0;
    reg [7:0]  rx_sh = 0;
    always @(posedge clk) begin
        rx_s <= {rx_s[1:0], rx};
        if (rx_rd) rx_valid <= 1'b0;
        if (!resetn) begin
            rx_cnt <= 0; rx_valid <= 1'b0;
        end else if (rx_cnt == 0) begin
            if (!rx_s[2]) begin rx_cnt <= 4'd1; rx_div <= DIV / 2; end
        end else if (rx_div != 0) begin
            rx_div <= rx_div - 16'd1;
        end else begin
            rx_div <= DIV - 1;
            if (rx_cnt == 4'd1) begin
                rx_cnt <= rx_s[2] ? 4'd0 : 4'd2;          // false start -> idle
            end else if (rx_cnt == 4'd10) begin
                rx_cnt <= 0;
                if (rx_s[2]) begin rx_data <= rx_sh; rx_valid <= 1'b1; end
            end else begin
                rx_sh  <= {rx_s[2], rx_sh[7:1]};
                rx_cnt <= rx_cnt + 4'd1;
            end
        end
    end
endmodule

module soc #(
    parameter RAM_WORDS = 8192,
    parameter RAM0_HEX = "build/ram0.hex",
    parameter RAM1_HEX = "build/ram1.hex",
    parameter RAM2_HEX = "build/ram2.hex",
    parameter RAM3_HEX = "build/ram3.hex",
    parameter WROM_HEX = "build/wrom.hex",
    parameter UART_DIV = 434
) (
    input  wire       clk,
    input  wire       resetn,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire [3:0] led
);
    wire        mem_valid, mem_instr;
    wire [31:0] mem_addr, mem_wdata;
    wire [3:0]  mem_wstrb;
    reg  [31:0] mem_rdata;
    wire        mem_ready;

    picorv32 #(
        .ENABLE_COUNTERS(0), .ENABLE_COUNTERS64(0), .ENABLE_REGS_16_31(1), .ENABLE_REGS_DUALPORT(1),
        .LATCHED_MEM_RDATA(0), .TWO_STAGE_SHIFT(0), .BARREL_SHIFTER(1), .TWO_CYCLE_COMPARE(0),
        .TWO_CYCLE_ALU(0), .COMPRESSED_ISA(0), .CATCH_MISALIGN(0), .CATCH_ILLINSN(0),
        .ENABLE_PCPI(0), .ENABLE_MUL(0), .ENABLE_FAST_MUL(1), .ENABLE_DIV(1),
        .ENABLE_IRQ(0), .ENABLE_TRACE(0), .REGS_INIT_ZERO(0),
        .PROGADDR_RESET(32'h0000_0000), .STACKADDR(4 * RAM_WORDS)
    ) cpu (
        .clk(clk), .resetn(resetn), .trap(),
        .mem_valid(mem_valid), .mem_instr(mem_instr), .mem_ready(mem_ready),
        .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(mem_rdata),
        .mem_la_read(), .mem_la_write(), .mem_la_addr(), .mem_la_wdata(), .mem_la_wstrb(),
        .pcpi_valid(), .pcpi_insn(), .pcpi_rs1(), .pcpi_rs2(),
        .pcpi_wr(1'b0), .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0),
        .irq(32'd0), .eoi(), .trace_valid(), .trace_data()
    );

    wire sel_ram = (mem_addr[31:28] == 4'h0);
    wire sel_vr  = (mem_addr[31:28] == 4'h1);
    wire sel_bm  = (mem_addr[31:28] == 4'h2);
    wire sel_io  = (mem_addr[31:28] == 4'h4);
    wire sel_mac = (mem_addr[31:28] == 4'h5);

    // ---- RAM: four byte lanes, each a plain single-write-enable memory ----
    reg [7:0] ram0 [0:RAM_WORDS-1];
    reg [7:0] ram1 [0:RAM_WORDS-1];
    reg [7:0] ram2 [0:RAM_WORDS-1];
    reg [7:0] ram3 [0:RAM_WORDS-1];
    initial begin
        $readmemh(RAM0_HEX, ram0);
        $readmemh(RAM1_HEX, ram1);
        $readmemh(RAM2_HEX, ram2);
        $readmemh(RAM3_HEX, ram3);
    end
    wire        ram_acc = mem_valid && !mem_ready && sel_ram;
    wire [12:0] ram_idx = mem_addr[14:2];
    reg         ram_ready = 0;
    reg  [31:0] ram_rdata = 0;
    always @(posedge clk) begin
        ram_ready <= ram_acc;
        ram_rdata[7:0]   <= ram0[ram_idx];
        ram_rdata[15:8]  <= ram1[ram_idx];
        ram_rdata[23:16] <= ram2[ram_idx];
        ram_rdata[31:24] <= ram3[ram_idx];
        if (ram_acc && mem_wstrb[0]) ram0[ram_idx] <= mem_wdata[7:0];
        if (ram_acc && mem_wstrb[1]) ram1[ram_idx] <= mem_wdata[15:8];
        if (ram_acc && mem_wstrb[2]) ram2[ram_idx] <= mem_wdata[23:16];
        if (ram_acc && mem_wstrb[3]) ram3[ram_idx] <= mem_wdata[31:24];
    end

    // ---- IO ----
    wire        io_acc = mem_valid && !mem_ready && sel_io;
    wire        io_wr  = io_acc && (mem_wstrb != 4'd0);
    wire        io_rd  = io_acc && (mem_wstrb == 4'd0);
    wire [7:0]  rx_data;
    wire        rx_valid, tx_busy;
    reg         io_ready = 0;
    reg  [31:0] io_rdata = 0;
    reg  [63:0] cycles = 0;
    reg  [31:0] cyc_hi_latch = 0;
    reg  [3:0]  led_r = 0;
    simple_uart #(.DIV(UART_DIV)) uart (
        .clk(clk), .resetn(resetn), .rx(uart_rx), .tx(uart_tx),
        .tx_data(mem_wdata[7:0]), .tx_wr(io_wr && mem_addr[7:0] == 8'h00), .tx_busy(tx_busy),
        .rx_data(rx_data), .rx_valid(rx_valid), .rx_rd(io_rd && mem_addr[7:0] == 8'h00)
    );
    always @(posedge clk) begin
        cycles   <= cycles + 64'd1;
        io_ready <= io_acc;
        if (io_wr && mem_addr[7:0] == 8'h18) led_r <= mem_wdata[3:0];
        if (io_rd && mem_addr[7:0] == 8'h10) cyc_hi_latch <= cycles[63:32];
        case (mem_addr[7:0])
            8'h00:   io_rdata <= {24'd0, rx_data};
            8'h04:   io_rdata <= {30'd0, rx_valid, tx_busy};
            8'h10:   io_rdata <= cycles[31:0];
            8'h14:   io_rdata <= cyc_hi_latch;
            default: io_rdata <= 32'd0;
        endcase
    end

    // ---- custom IP ----
    wire        acc_ready, acc_busy;
    wire [31:0] acc_rdata;
    llm_accel #(.WROM_HEX(WROM_HEX)) accel (
        .clk(clk), .resetn(resetn),
        .req(mem_valid && (sel_vr || sel_bm || sel_mac)),
        .sel(sel_vr ? 2'd0 : sel_bm ? 2'd1 : 2'd2),
        .addr(mem_addr[20:2]), .we(mem_wstrb != 4'd0), .wdata(mem_wdata),
        .ready(acc_ready), .rdata(acc_rdata), .busy(acc_busy)
    );

    assign mem_ready = ram_ready | io_ready | acc_ready;
    always @* begin
        mem_rdata = ram_rdata;
        if (io_ready)  mem_rdata = io_rdata;
        if (acc_ready) mem_rdata = acc_rdata;
    end

    assign led = {led_r[0], !uart_tx, acc_busy, cycles[24]};
endmodule
`default_nettype wire
