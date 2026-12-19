// llm_accel: custom transformer co-processor IP for the USB104-A7 LLM SoC.
//
// Memories
//   VRAM   4096 x 16  activations / gains (two write-mirrored copies -> two read ports)
//   WROM 262144 x 9   int9 weights, initialised from the bitstream
//   KVRAM 163840 x 9  attention key/value cache (5 layers x 512 positions x 64)
//   ERAM    512 x 21  softmax numerators
//
// Ops (written to CTRL):
//   1 MAC   for i<M: acc = sum_{j<N} VRAM[A+j] * Bmem[B + i*BSI + j*BSJ]
//                    r = (acc + round) >>> SH
//                    VRAM[O+i] = sat16(r)                      (default)
//                    VRAM[O+i] = sat16(sat16(r) + VRAM[C+i])   (CFG.ADD  : residual add)
//                    KVRAM[O+i] = sat9(r)                      (CFG.OKV  : straight into the KV cache)
//           Bmem = WROM/KVRAM (9 bit) or VRAM (CFG.BSEL).  Covers matrix-vector products,
//           attention scores, value mixing, RoPE rotations, embedding fetch, sum of squares.
//   2 EXP   e[t] = EXP2[y & 255] >> (y >> 8), y = ((omax - VRAM[A+t]) * K) >> 10 (0 if y > YCUT)
//           -> ERAM[t], SUM = sum e[t]          (omax = max output of the preceding MAC op)
//   3 NORM  VRAM[O+t] = min(32767, (ERAM[t] * RECIP) >> 22)
//   4 SCALE VRAM[O+j] = sat16((((VRAM[A+j] * VRAM[B+j]) * RECIP >>> 17) + round) >>> SH)   (RMSNorm)
//   5 SILU  VRAM[O+j] = sat16((silu(VRAM[A+j]) * VRAM[B+j] + 2048) >>> 12)                 (gated FFN)
//
// CPU side: simple req/ready slave.  Any access stalls while an op is running, so firmware
// never polls.
`default_nettype none
module llm_accel #(
    parameter WROM_HEX = "build/wrom.hex",
    parameter EXP2_HEX = "build/exp2.hex",
    parameter SIG_HEX  = "build/sig.hex"
) (
    input  wire        clk,
    input  wire        resetn,
    input  wire        req,     // held high until ready
    input  wire [1:0]  sel,     // 0 VRAM, 1 BMEM (WROM | KVRAM), 2 registers / ERAM
    input  wire [18:0] addr,    // entry index / register number
    input  wire        we,
    input  wire [31:0] wdata,
    output reg         ready,
    output reg  [31:0] rdata,
    output wire        busy
);
    // ---------------- memories ----------------
    reg [15:0] vram_a [0:4095];
    reg [15:0] vram_b [0:4095];
    reg [8:0]  wrom   [0:262143];
    reg [8:0]  kvram  [0:163839];
    reg [20:0] eram   [0:511];
    reg [20:0] exp2   [0:255];
    reg [25:0] sigrom [0:127];     // {delta[10:0], base[14:0]} of the Q15 sigmoid table
    initial $readmemh(WROM_HEX, wrom);
    initial $readmemh(EXP2_HEX, exp2);
    initial $readmemh(SIG_HEX, sigrom);

    // ---------------- registers ----------------
    localparam S_IDLE = 4'd0, S_RUN = 4'd1, S_FLUSH = 4'd2, S_SHIFT = 4'd3, S_WRITE = 4'd4,
               S_EXP = 4'd5, S_NORM = 4'd6, S_EW = 4'd7, S_DRAIN = 4'd8;
    reg [3:0]  st = S_IDLE;
    reg [11:0] r_a = 0, r_c = 0;
    reg [17:0] r_o = 0;
    reg [18:0] r_b = 0;
    reg [7:0]  r_bsj = 0, r_bsi = 0;
    reg [9:0]  r_n = 0, r_m = 0;
    reg [4:0]  r_sh = 0;
    reg        r_bsel = 0, r_add = 0, r_okv = 0, r_silu = 0;
    reg [15:0] r_k = 0;
    reg [19:0] r_ycut = 0;
    reg [17:0] r_recip = 0;

    reg [11:0] a_ptr = 0, c_ptr = 0;
    reg [17:0] o_ptr = 0;
    reg [18:0] b_ptr = 0, row_ptr = 0;
    reg [9:0]  j_cnt = 0, i_cnt = 0;
    reg [3:0]  fl = 0;
    reg        v1 = 0, v2 = 0, v3 = 0;
    reg signed [15:0] opa = 0, opb = 0;
    reg signed [31:0] prod = 0;
    reg signed [47:0] acc = 0, acc_last = 0, shreg = 0;
    reg signed [15:0] omax = 0;

    assign busy = (st != S_IDLE);

    // ---------------- CPU access sequencing ----------------
    reg  phase = 0;
    wire start_acc = req && !busy && !phase && !ready;
    wire reg_wr    = start_acc && we && (sel == 2'd2);
    wire ctl_wr    = reg_wr && (addr[4:0] == 5'd8);
    wire mac_start = ctl_wr && (wdata[2:0] == 3'd1);
    wire exp_start = ctl_wr && (wdata[2:0] == 3'd2);
    wire nrm_start = ctl_wr && (wdata[2:0] == 3'd3);
    wire ew_start  = ctl_wr && (wdata[2:0] == 3'd4 || wdata[2:0] == 3'd5);
    wire cpu_v_we  = start_acc && we && (sel == 2'd0);
    wire cpu_kv_we = start_acc && we && (sel == 2'd1) && addr[18];

    // ---------------- memory read ports ----------------
    wire [11:0] va_raddr = !busy ? addr[11:0] : (st == S_SHIFT) ? c_ptr : a_ptr;
    wire [18:0] b_raddr  = busy ? b_ptr : addr;
    reg  [15:0] va_q = 0, vb_q = 0;
    reg  [8:0]  wrom_q = 0, kv_q = 0;
    reg         b18_d = 0;
    always @(posedge clk) begin
        va_q   <= vram_a[va_raddr];
        vb_q   <= vram_b[b_raddr[11:0]];
        wrom_q <= wrom[b_raddr[17:0]];
        kv_q   <= kvram[b_raddr[17:0]];
        b18_d  <= b_raddr[18];
    end
    wire signed [15:0] bmem_q = b18_d ? {{7{kv_q[8]}}, kv_q} : {{7{wrom_q[8]}}, wrom_q};

    // ---------------- write data ----------------
    wire signed [15:0] out_sat =
        (shreg > 48'sd32767)  ? 16'sd32767 :
        (shreg < -48'sd32768) ? -16'sd32768 : shreg[15:0];
    wire [8:0] out_sat9 =
        (shreg > 48'sd255)  ? 9'h0ff :
        (shreg < -48'sd256) ? 9'h100 : shreg[8:0];
    wire signed [16:0] add_w   = {out_sat[15], out_sat} + {va_q[15], va_q};
    wire signed [15:0] add_sat = (add_w > 17'sd32767) ? 16'sd32767 : (add_w < -17'sd32768) ? -16'sd32768 : add_w[15:0];
    wire        mac_we = (st == S_WRITE);

    reg         n2_v = 0;
    reg  [38:0] pn_r = 0;
    wire [16:0] nrm_a   = pn_r[38:22];
    wire [15:0] nrm_sat = (nrm_a > 17'd32767) ? 16'd32767 : nrm_a[15:0];

    reg  [6:0]  ew_v = 0;
    reg  signed [35:0] es = 0;
    wire signed [15:0] ew_sat = (es > 36'sd32767) ? 16'sd32767 : (es < -36'sd32768) ? -16'sd32768 : es[15:0];

    wire        v_we    = (mac_we && !r_okv) | n2_v | ew_v[6] | cpu_v_we;
    wire [11:0] v_waddr = busy ? o_ptr[11:0] : addr[11:0];
    wire [15:0] v_wdata = mac_we ? (r_add ? add_sat : out_sat) : n2_v ? nrm_sat : ew_v[6] ? ew_sat : wdata[15:0];
    always @(posedge clk) begin
        if (v_we) begin
            vram_a[v_waddr] <= v_wdata;
            vram_b[v_waddr] <= v_wdata;
        end
    end
    wire        kv_we    = cpu_kv_we | (mac_we && r_okv);
    wire [17:0] kv_waddr = busy ? o_ptr : addr[17:0];
    wire [8:0]  kv_wdata = busy ? out_sat9 : wdata[8:0];
    always @(posedge clk) begin
        if (kv_we) kvram[kv_waddr] <= kv_wdata;
    end

    // ---------------- softmax helper datapath (EXP / NORM) ----------------
    reg  [8:0]  e_ptr = 0, ew_ptr = 0;
    reg  [20:0] eram_q = 0;
    reg         x1_v = 0, x2_v = 0, x3_v = 0, x4_v = 0, n1_v = 0;
    reg  [16:0] d_r = 0;
    reg  [32:0] pk_r = 0;
    reg  [20:0] lut_r = 0;
    reg  [14:0] ip_r = 0;
    reg         cut_r = 0;
    reg  [29:0] e_sum = 0;
    wire [22:0] y_w = pk_r[32:10];
    wire [20:0] e_w = (cut_r || ip_r >= 15'd21) ? 21'd0 : (lut_r >> ip_r[4:0]);
    wire [8:0]  e_raddr = busy ? e_ptr : addr[8:0];
    always @(posedge clk) begin
        eram_q <= eram[e_raddr];
        if (x4_v) eram[ew_ptr] <= e_w;
    end
    always @(posedge clk) begin
        x1_v  <= (st == S_EXP);
        x2_v  <= x1_v;
        x3_v  <= x2_v;
        x4_v  <= x3_v;
        d_r   <= {omax[15], omax} - {va_q[15], va_q};
        pk_r  <= d_r * r_k;
        lut_r <= exp2[y_w[7:0]];
        ip_r  <= y_w[22:8];
        cut_r <= (y_w > {3'd0, r_ycut});
        if (exp_start) begin
            e_sum  <= 30'd0;
            ew_ptr <= 9'd0;
        end else if (x4_v) begin
            e_sum  <= e_sum + {9'd0, e_w};
            ew_ptr <= ew_ptr + 9'd1;
        end
        n1_v <= (st == S_NORM);
        n2_v <= n1_v;
        pn_r <= eram_q * r_recip;
    end

    // ---------------- element-wise datapath (SCALE / SILU), 7 stages ----------------
    wire               ew_lo = ($signed(va_q) < -16'sd16384);
    wire               ew_hi = ($signed(va_q) >= 16'sd16384);
    wire [14:0]        ew_u  = va_q[14:0] + 15'd16384;
    reg  [25:0]        sig_q = 0;
    reg  [7:0]         fr1 = 0;
    reg                lo1 = 0, hi1 = 0;
    reg  signed [15:0] ea1 = 0, eb1 = 0, ea2 = 0, eb2 = 0, ex2 = 0, eb3 = 0;
    reg  signed [31:0] p1 = 0, q4 = 0;
    reg  signed [18:0] y4 = 0;
    reg  signed [50:0] p2 = 0;
    wire [18:0]        sg_m = sig_q[25:15] * fr1;
    wire [15:0]        sg   = {1'b0, sig_q[14:0]} + {5'd0, sg_m[18:8]};
    wire signed [15:0] sgs  = lo1 ? 16'sd0 : hi1 ? 16'sd32767 : $signed(sg);
    wire signed [50:0] ew_rnd = 51'sd1 <<< (r_sh - 5'd1);
    wire signed [50:0] ew_scl = ((p2 >>> 17) + ew_rnd) >>> r_sh;
    wire signed [50:0] ew_sil = (p2 + 51'sd2048) >>> 12;
    always @(posedge clk) begin
        ew_v  <= {ew_v[5:0], (st == S_EW)};
        // 1: table lookup
        sig_q <= sigrom[ew_u[14:8]];
        fr1   <= ew_u[7:0];
        lo1   <= ew_lo;
        hi1   <= ew_hi;
        ea1   <= va_q;
        eb1   <= vb_q;
        // 2: sigmoid interpolation / operand select
        ex2   <= r_silu ? sgs : eb1;
        ea2   <= ea1;
        eb2   <= eb1;
        // 3: first product
        p1    <= ea2 * ex2;
        eb3   <= eb2;
        // 4: silu rounding / second operand select
        q4    <= r_silu ? ((p1 + 32'sd16384) >>> 15) : p1;
        y4    <= r_silu ? {{3{eb3[15]}}, eb3} : {1'b0, r_recip};
        // 5: second product
        p2    <= q4 * y4;
        // 6: round + shift
        es    <= r_silu ? ew_sil[35:0] : ew_scl[35:0];
    end

    // ---------------- CPU read / handshake ----------------
    always @(posedge clk) begin
        ready <= 1'b0;
        if (!resetn) begin
            phase <= 1'b0;
        end else if (start_acc) begin
            phase <= 1'b1;
        end else if (phase) begin
            phase <= 1'b0;
            ready <= 1'b1;
            case (sel)
                2'd0: rdata <= {{16{va_q[15]}}, va_q};
                2'd1: rdata <= {{16{bmem_q[15]}}, bmem_q};
                default:
                    if (addr[10]) rdata <= {11'd0, eram_q};
                    else case (addr[4:0])
                        5'd9:    rdata <= acc_last[31:0];
                        5'd10:   rdata <= {16'd0, acc_last[47:32]};
                        5'd11:   rdata <= {{16{omax[15]}}, omax};
                        5'd15:   rdata <= {2'd0, e_sum};
                        default: rdata <= 32'd0;
                    endcase
            endcase
        end
    end

    always @(posedge clk) begin
        if (reg_wr) begin
            case (addr[4:0])
                5'd0:  r_a   <= wdata[11:0];
                5'd1:  r_b   <= wdata[18:0];
                5'd2:  r_bsj <= wdata[7:0];
                5'd3:  r_bsi <= wdata[7:0];
                5'd4:  r_o   <= wdata[17:0];
                5'd5:  r_n   <= wdata[9:0];
                5'd6:  r_m   <= wdata[9:0];
                5'd7:  begin r_sh <= wdata[4:0]; r_bsel <= wdata[8]; r_add <= wdata[9]; r_okv <= wdata[10]; end
                5'd8:  r_silu <= (wdata[2:0] == 3'd5);
                5'd12: r_k     <= wdata[15:0];
                5'd13: r_ycut  <= wdata[19:0];
                5'd14: r_recip <= wdata[17:0];
                5'd16: r_c     <= wdata[11:0];
                default: ;
            endcase
        end
    end

    // ---------------- MAC datapath: addr -> BRAM -> operand regs -> product -> accumulate ----
    wire signed [47:0] rnd = (r_sh == 5'd0) ? 48'sd0 : (48'sd1 <<< (r_sh - 5'd1));

    always @(posedge clk) begin
        v1   <= (st == S_RUN);
        v2   <= v1;
        v3   <= v2;
        opa  <= va_q;
        opb  <= r_bsel ? vb_q : bmem_q;
        prod <= opa * opb;
        if (mac_start || st == S_WRITE) acc <= 48'sd0;
        else if (v3) acc <= acc + prod;
    end

    always @(posedge clk) begin
        if (!resetn) begin
            st <= S_IDLE;
        end else begin
            if (n2_v || ew_v[6]) o_ptr <= o_ptr + 18'd1;
            case (st)
                S_IDLE: if (mac_start) begin
                    st      <= S_RUN;
                    a_ptr   <= r_a;
                    b_ptr   <= r_b;
                    row_ptr <= r_b;
                    o_ptr   <= r_o;
                    c_ptr   <= r_c;
                    j_cnt   <= r_n;
                    i_cnt   <= r_m;
                    omax    <= -16'sd32768;
                end else if (exp_start) begin
                    st    <= S_EXP;
                    a_ptr <= r_a;
                    j_cnt <= r_n;
                end else if (nrm_start) begin
                    st    <= S_NORM;
                    e_ptr <= 9'd0;
                    o_ptr <= r_o;
                    j_cnt <= r_n;
                end else if (ew_start) begin
                    st    <= S_EW;
                    a_ptr <= r_a;
                    b_ptr <= r_b;
                    o_ptr <= r_o;
                    j_cnt <= r_n;
                end
                S_RUN: begin
                    a_ptr <= a_ptr + 12'd1;
                    b_ptr <= b_ptr + {11'd0, r_bsj};
                    j_cnt <= j_cnt - 10'd1;
                    if (j_cnt == 10'd1) begin
                        st <= S_FLUSH;
                        fl <= 4'd0;
                    end
                end
                S_FLUSH: begin
                    fl <= fl + 4'd1;
                    if (fl == 4'd2) st <= S_SHIFT;
                end
                S_SHIFT: begin          // VRAM port A reads VRAM[C+i] this cycle (residual operand)
                    shreg    <= (acc + rnd) >>> r_sh;
                    acc_last <= acc;
                    st       <= S_WRITE;
                end
                S_WRITE: begin
                    if (out_sat > omax) omax <= out_sat;
                    o_ptr   <= o_ptr + 18'd1;
                    c_ptr   <= c_ptr + 12'd1;
                    row_ptr <= row_ptr + {11'd0, r_bsi};
                    b_ptr   <= row_ptr + {11'd0, r_bsi};
                    a_ptr   <= r_a;
                    j_cnt   <= r_n;
                    i_cnt   <= i_cnt - 10'd1;
                    st      <= (i_cnt == 10'd1) ? S_IDLE : S_RUN;
                end
                S_EXP: begin
                    a_ptr <= a_ptr + 12'd1;
                    j_cnt <= j_cnt - 10'd1;
                    if (j_cnt == 10'd1) begin st <= S_DRAIN; fl <= 4'd0; end
                end
                S_NORM: begin
                    e_ptr <= e_ptr + 9'd1;
                    j_cnt <= j_cnt - 10'd1;
                    if (j_cnt == 10'd1) begin st <= S_DRAIN; fl <= 4'd0; end
                end
                S_EW: begin
                    a_ptr <= a_ptr + 12'd1;
                    b_ptr <= b_ptr + 19'd1;
                    j_cnt <= j_cnt - 10'd1;
                    if (j_cnt == 10'd1) begin st <= S_DRAIN; fl <= 4'd0; end
                end
                S_DRAIN: begin          // let the streaming pipelines empty
                    fl <= fl + 4'd1;
                    if (fl == 4'd8) st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
