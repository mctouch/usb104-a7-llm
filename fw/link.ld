MEMORY { RAM (rwx) : ORIGIN = 0x00000000, LENGTH = RAM_BYTES }
ENTRY(_start)
SECTIONS {
  .text : { KEEP(*(.init)) *(.text .text.*) } > RAM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss (NOLOAD) : { . = ALIGN(4); _bss_start = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); _bss_end = .; } > RAM
  _end = .;
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  ASSERT(_end + 1024 <= _stack_top, "firmware too big for RAM (need 1 KiB stack)")
}
