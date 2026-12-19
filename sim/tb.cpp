// Verilator harness for the SoC: bit-level UART model on both directions.
// Usage: Vsoc "<cmd1>\n<cmd2>\n..."   (each line is sent when the firmware emits EOT 0x04)
// UART output is copied to stdout; simulation ends after the last command completes.
#include "Vsoc.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

static const int DIV = 8;  // must match -GUART_DIV

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::vector<std::string> cmds;
  if (argc > 1) {
    std::string all = argv[1], cur;
    for (char c : all) { if (c == '\n') { cmds.push_back(cur + "\n"); cur.clear(); } else cur += c; }
    if (!cur.empty()) cmds.push_back(cur + "\n");
  }
  Vsoc *top = new Vsoc;
  top->uart_rx = 1; top->resetn = 0; top->clk = 0;
  uint64_t cyc = 0, max_cyc = argc > 2 ? strtoull(argv[2], 0, 10) : 4000000000ull;
  // tx decoder (dut -> host)
  int rx_state = 0, rx_cnt = 0, rx_bit = 0; unsigned rx_sh = 0;
  // host -> dut
  std::string out; size_t out_i = 0; int tx_cnt = 0, tx_bit = -1; unsigned tx_sh = 0; int gap = 0;
  size_t next_cmd = 0; bool finishing = false;
  while (cyc < max_cyc) {
    top->clk = 1; top->eval();
    top->clk = 0; top->eval();
    cyc++;
    if (cyc == 20) top->resetn = 1;
    // decode dut tx
    if (rx_state == 0) { if (!top->uart_tx) { rx_state = 1; rx_cnt = DIV + DIV / 2 - 1; rx_bit = 0; rx_sh = 0; } }
    else if (--rx_cnt == 0) {
      if (rx_bit < 8) { rx_sh |= (unsigned)top->uart_tx << rx_bit; rx_bit++; rx_cnt = DIV; }
      else {
        rx_state = 0;
        if (rx_sh == 4) {  // EOT: firmware is waiting for a command
          if (next_cmd < cmds.size()) { out = cmds[next_cmd++]; out_i = 0; gap = 4 * DIV; }
          else finishing = true;
        } else { putchar((int)rx_sh); }
      }
    }
    if (finishing) break;
    // drive dut rx
    if (tx_bit < 0) {
      if (gap > 0) gap--;
      else if (out_i < out.size()) { tx_sh = ((unsigned)(unsigned char)out[out_i++] << 1) | 0x200; tx_bit = 0; tx_cnt = 0; }
    }
    if (tx_bit >= 0) {
      top->uart_rx = (tx_sh >> tx_bit) & 1;
      if (++tx_cnt == DIV) { tx_cnt = 0; if (++tx_bit == 10) { tx_bit = -1; gap = 2 * DIV; top->uart_rx = 1; } }
    }
  }
  fflush(stdout);
  fprintf(stderr, "\n[sim] %llu cycles%s\n", (unsigned long long)cyc, finishing ? "" : " (TIMEOUT)");
  delete top;
  return finishing ? 0 : 1;
}
