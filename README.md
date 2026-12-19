# LLM on the Digilent USB104 A7 (XC7A100T), open toolchain

A real transformer language model (Karpathy's `stories260K`: llama2 architecture, 5 layers,
8 heads, d=64, 512-token BPE vocab, 512-token context) running entirely inside the FPGA and
streaming text over the on-board USB-UART.

- **CPU**: PicoRV32 (RV32IM) soft core, 32 KiB RAM, firmware in `fw/llm.c` (tokenizer,
  sampling, control flow).
- **Custom IP** `rtl/llm_accel.v`, a transformer co-processor:
  - MAC engine (matrix-vector, attention scores, value mixing, RoPE, embedding fetch,
    residual add, direct write into the KV cache)
  - EXP / NORM streaming softmax
  - SCALE (RMSNorm) and SILU (gated FFN) element-wise units
  - memories: 262144 x 9 weight ROM (in the bitstream), 163840 x 9 KV cache, 4096 x 16 VRAM
- **Numerics**: integer only. int9 weights (per-tensor power-of-two scale), Q-format
  activations; see the header of `model/export.py`.
- **Clock**: 50 MHz (100 MHz oscillator / 2). nextpnr reports ~83 MHz Fmax.

## Measured (Dec 2026, this board)

| | |
|---|---|
| Speed | 98.3 tok/s average over 1801 tokens in 5 generations, from the on-chip cycle counter (87.8 tok/s for the one that ran the full 512 tokens; 148 tok/s for a 24-token run in RTL simulation) |
| Hardware vs golden model | self-test checksums and 5 generations byte-identical |
| Integer vs float32 reference | cross-entropy 1.1709 vs 1.1687 (+0.19 %), top-1 agreement 97.2 % (640 tokens) |
| Utilisation | 5267 LUT (8 %), 1603 FF, 14 DSP48E1, 116/135 RAMB36 (85 %) |

## Use

```sh
make program                         # load build/top.bit over JTAG (volatile)
.venv/bin/python host/fpga_llm.py    # interactive; -p "Once upon a time" for one-shot
.venv/bin/python host/fpga_llm.py --verify   # self-test + bit-exact check against build/golden
make sim                             # Verilator: real firmware + RTL vs golden model
```

Sampling options: `--temp 0.8 --minp 0.05 --seed N --len N`. Any key aborts a generation.
Raw UART protocol (115200 8N1): a text line is a prompt; `/go`, `/temp <percent>`,
`/ycut <n>`, `/seed <n>`, `/len <n>`, `/test`. The board ends every reply with `>` + 0x04.

## Verification chain

1. `model/ref.py` float32 numpy port of llama2.c (ground truth).
2. `sim/golden.c` integer model, the same `fw/llm.c` compiled for the host with a bit-exact
   software model of the IP. `model/check_int.py` scores it against (1).
3. `make sim`: the firmware binary on the RTL in Verilator must print exactly what (2) prints.
4. `fpga_llm.py --verify`: the board must print exactly what (2) prints. The power-on self-test
   checksums the weight ROM as read from BRAM, the KV RAM, VRAM, every IP op against CPU
   arithmetic, and CPU mul/div.

## Rebuild

`make all` (about 2.5 min): export weights, firmware (riscv64-elf-gcc), yosys, nextpnr-xilinx,
fasm2frames, xc7frames2bit. Developed on macOS arm64. It needs:

- `brew install riscv64-elf-gcc riscv64-elf-binutils openfpgaloader`
- the [openXC7 toolchain](https://github.com/openXC7/distribution/releases) and
  [oss-cad-suite](https://github.com/YosysHQ/oss-cad-suite-build/releases) (yosys, verilator)
  unpacked side by side in one directory, the latter as `oss-cad-suite/`. The Makefile looks
  for that directory one level above the checkout; point it elsewhere with `make TC=/path`.
- a Python venv: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`

No bitstream is checked in; `make program` builds it first.

Board notes: the UART is on the second FTDI channel (`/dev/cu.usbserial-210398*1` on macOS,
override with `--port`). On silicon the FPGA receives on U12 and transmits on V12, the reverse
of the labels in Digilent's master XDC. `diag/uart_detect.v` is the contention-free probe that
established this.

## Licence

MIT, see `LICENSE`. PicoRV32 (ISC) and the llama2.c reference and stories260K weights (MIT) are
third-party; see `THIRD_PARTY.md`.
