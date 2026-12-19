// Host golden model: bit-exact software model of the SoC memories and the MAC engine.
//   golden                 -> interactive/console mode on stdin/stdout (same as the FPGA UART)
//   golden --logits f.txt  -> teacher-force the token ids in f.txt (one sequence per line),
//                             write int16 logits (Q9) to stdout
#define HOST
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../fw/hal.h"

static int16_t V[VRAM_N];
static int16_t B[262144 + KV_N];
static int64_t acc_last;
static int32_t omax_last;

int32_t vr(uint32_t i) { if (i >= VRAM_N) { fprintf(stderr, "vr oob %u\n", i); exit(2); } return V[i]; }
void vw(uint32_t i, int32_t v) { if (i >= VRAM_N) { fprintf(stderr, "vw oob %u\n", i); exit(2); } V[i] = (int16_t)v; }
int32_t br(uint32_t i) { if (i >= 262144 + KV_N) { fprintf(stderr, "br oob %u\n", i); exit(2); } return B[i]; }
void bw(uint32_t i, int32_t v) {
  if (i < KV_BASE || i >= KV_BASE + KV_N) { fprintf(stderr, "bw oob %u\n", i); exit(2); }
  B[i] = (int16_t)(((v & 0x1ff) ^ 0x100) - 0x100);  /* 9-bit storage */
}
static uint32_t mac_c_reg;
void mac_c(uint32_t c) { mac_c_reg = c; }
void mac(uint32_t a, uint32_t b, uint32_t bsj, uint32_t bsi, uint32_t flags, uint32_t o, uint32_t n, uint32_t m, uint32_t sh) {
  omax_last = -32768;
  for (uint32_t i = 0; i < m; i++) {
    int64_t acc = 0;
    for (uint32_t j = 0; j < n; j++) {
      uint32_t bi = b + i * bsi + j * bsj;
      acc += (int64_t)vr(a + j) * ((flags & F_BSEL) ? vr(bi) : br(bi));
    }
    int64_t r = sh ? (acc + ((int64_t)1 << (sh - 1))) >> sh : acc;
    int32_t r16 = r > 32767 ? 32767 : (r < -32768 ? -32768 : (int32_t)r);
    if (r16 > omax_last) omax_last = r16;
    acc_last = acc;
    if (flags & F_OKV) {
      bw(KV_BASE + o + i, r > 255 ? 255 : (r < -256 ? -256 : (int32_t)r));
    } else if (flags & F_ADD) {
      int32_t t = r16 + vr(mac_c_reg + i);
      vw(o + i, t > 32767 ? 32767 : (t < -32768 ? -32768 : t));
    } else {
      vw(o + i, r16);
    }
  }
}
static const int16_t *sig_tab;
void ew_op(uint32_t a, uint32_t b, uint32_t o, uint32_t n, uint32_t silu, uint32_t rr, uint32_t sh) {
  for (uint32_t j = 0; j < n; j++) {
    int32_t x = vr(a + j), y = vr(b + j);
    int64_t r;
    if (silu) {
      int32_t sg;
      if (x < -16384) sg = 0;
      else if (x >= 16384) sg = 32767;
      else { uint32_t u = (uint32_t)(x + 16384), i = u >> 8, fr = u & 255; sg = sig_tab[i] + (((sig_tab[i + 1] - sig_tab[i]) * (int32_t)fr) >> 8); }
      int32_t si = (x * sg + 16384) >> 15;
      r = ((int64_t)si * y + 2048) >> 12;
    } else {
      int64_t p2 = (int64_t)(x * y) * (int64_t)rr;
      r = ((p2 >> 17) + ((int64_t)1 << (sh - 1))) >> sh;
    }
    vw(o + j, r > 32767 ? 32767 : (r < -32768 ? -32768 : (int32_t)r));
  }
}
int32_t mac_omax(void) { return omax_last; }
uint32_t mac_acc_lo(void) { return (uint32_t)acc_last; }
uint32_t mac_acc_hi(void) { return (uint32_t)(acc_last >> 32) & 0xffff; }
static uint32_t E[512], e_sum;
static const uint32_t *exp2_tab;
void exp_op(uint32_t a, uint32_t n, uint32_t k, uint32_t ycut) {
  e_sum = 0;
  for (uint32_t t = 0; t < n; t++) {
    uint32_t y = ((uint32_t)(omax_last - vr(a + t)) * k) >> 10, ip = y >> 8;
    uint32_t e = (y <= ycut && ip < 21) ? exp2_tab[y & 255] >> ip : 0;
    E[t] = e; e_sum += e;
  }
}
uint32_t exp_sum(void) { return e_sum; }
uint32_t eram(uint32_t i) { return E[i & 511]; }
void norm_op(uint32_t o, uint32_t n, uint32_t recip) {
  for (uint32_t t = 0; t < n; t++) {
    uint32_t a = (uint32_t)(((uint64_t)E[t] * recip) >> 22);
    vw(o + t, a > 32767 ? 32767 : (int32_t)a);
  }
}
void putch(int c) { putchar(c); }
int getch(void) { int c = getchar(); if (c == EOF) { fflush(stdout); exit(0); } return c; }
int rx_pending(void) { return 0; }
uint32_t cyc_lo(void) { return 0; }
uint32_t cyc_hi(void) { return 0; }
void led(uint32_t v) { (void)v; }

#include "../fw/llm.c"

int main(int argc, char **argv) {
  exp2_tab = EXP2;
  sig_tab = SIG;
  const char *rom = getenv("WROM") ? getenv("WROM") : "build/wrom.bin";
  FILE *f = fopen(rom, "rb");
  if (!f || fread(B, 2, 262144, f) != 262144) { fprintf(stderr, "cannot read %s\n", rom); return 1; }
  fclose(f);
  if (argc == 3 && !strcmp(argv[1], "--logits")) {
    FILE *t = fopen(argv[2], "r");
    vram_init();
    static char buf[1 << 16];
    while (fgets(buf, sizeof buf, t)) {
      uint32_t pos = 0;
      for (char *p = strtok(buf, " \n"); p; p = strtok(NULL, " \n")) {
        forward((uint32_t)atoi(p), pos++);
        fwrite(V + V_LOG, 2, NV, stdout);
      }
    }
    return 0;
  }
  llm_main();
  return 0;
}
