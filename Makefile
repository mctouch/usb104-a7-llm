# USB104 A7 LLM SoC - firmware, golden model, simulation, bitstream
TC      ?= $(abspath ..)
export PATH := $(TC)/bin:$(TC)/libexec:$(TC)/oss-cad-suite/bin:$(PATH)
# GNU make 3.81 (macOS default) execs simple recipe lines directly and ignores the PATH exported
# above when looking the tool up, so toolchain commands are run through $(T).
T       := env PATH="$(PATH)"
PY      := env -u PYTHONPATH .venv/bin/python
RAMB    := 32768
RTL     := rtl/soc.v rtl/llm_accel.v rtl/vendor/picorv32.v
PART    := xc7a100tcsg324-1
DB      := $(TC)/share/nextpnr/external/prjxray-db/artix7
FREQ    := 50
.DELETE_ON_ERROR:

all: build/golden build/vl/Vsoc build/top.bit

build/wrom.hex build/exp2.hex build/sig.hex fw/model_data.h: model/export.py model/stories260K.bin
	$(PY) model/export.py

build/golden: sim/golden.c fw/llm.c fw/hal.h fw/model_data.h
	cc -O2 -Wall -Wextra -o $@ sim/golden.c

build/fw.elf: fw/start.S fw/llm.c fw/hal.h fw/model_data.h fw/link.ld
	cpp -P -DRAM_BYTES=$(RAMB) fw/link.ld > build/link.ld
	riscv64-elf-gcc -march=rv32im -mabi=ilp32 -O2 -ffreestanding -nostdlib -fno-builtin -Wall -Wextra \
	  -Wl,-T,build/link.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments -o $@ fw/start.S fw/llm.c -lgcc

build/ram0.hex: build/fw.elf fw/mkhex.py
	riscv64-elf-objcopy -O binary build/fw.elf build/fw.bin
	$(PY) fw/mkhex.py build/fw.bin build/ram $$(( $(RAMB) / 4 ))

build/vl/Vsoc: $(RTL) sim/tb.cpp build/ram0.hex build/wrom.hex
	$(T) verilator --cc --exe --build -j 8 -O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-WIDTH -Wno-UNUSED \
	  -Wno-PINMISSING -Wno-CASEINCOMPLETE -Wno-TIMESCALEMOD -GUART_DIV=8 --top-module soc -Mdir build/vl -o Vsoc $(RTL) sim/tb.cpp >build/vl.log 2>&1

build/top.json: rtl/top.v $(RTL) build/ram0.hex build/wrom.hex
	$(T) yosys -l build/synth.log -q -p 'read_verilog rtl/top.v $(RTL); synth_xilinx -flatten -abc9 -arch xc7 -top top; write_json $@'
	@! grep -i 'conflicting drivers' build/synth.log

build/top.fasm: build/top.json rtl/top.xdc
	$(T) nextpnr-xilinx --device $(PART) -o xdc=rtl/top.xdc -o fasm=$@ --json build/top.json --report build/report.json \
	  --freq $(FREQ) --threads 8 >build/pnr.log 2>&1 || (tail -30 build/pnr.log; false)

build/top.bit: build/top.fasm
	$(T) fasm2frames --part $(PART) --db-root $(DB) build/top.fasm > build/top.frames
	$(T) xc7frames2bit --part_file $(DB)/$(PART)/part.yaml --part_name $(PART) --frm_file build/top.frames --output_file $@
	@test $$(stat -f %z $@) -gt 3800000 || (echo "bitstream truncated"; false)

program: build/top.bit
	openFPGALoader -c digilent --fpga-part xc7a100tcsg324 build/top.bit

sim: build/vl/Vsoc build/golden
	$(PY) host/simcheck.py

.PHONY: all program sim
