// Hardware abstraction shared by the firmware (MMIO on the FPGA SoC) and the
// host golden model (plain C arrays + a bit-exact software model of the MAC IP).
#pragma once
#include <stdint.h>

#define KV_BASE 0x40000u /* BMEM index where the 9-bit KV-cache RAM starts */
#define VRAM_N  4096
#define F_BSEL 1u /* MAC: B operand from VRAM (int16) instead of WROM/KVRAM (int9) */
#define F_ADD  2u /* MAC: out = sat16(sat16(r) + VRAM[C+i])  (residual add) */
#define F_OKV  4u /* MAC: out goes to KVRAM[O+i] with 9-bit saturation (O is KV-relative) */
#define KV_N    163840

#ifdef HOST
int32_t  vr(uint32_t idx);
void     vw(uint32_t idx, int32_t v);
int32_t  br(uint32_t idx);
void     bw(uint32_t idx, int32_t v);
void     mac(uint32_t a, uint32_t b, uint32_t bsj, uint32_t bsi, uint32_t flags,
             uint32_t o, uint32_t n, uint32_t m, uint32_t sh);
void     mac_c(uint32_t c);
void     ew_op(uint32_t a, uint32_t b, uint32_t o, uint32_t n, uint32_t silu, uint32_t r, uint32_t sh);
int32_t  mac_omax(void);
uint32_t mac_acc_lo(void);
uint32_t mac_acc_hi(void);
void     exp_op(uint32_t a, uint32_t n, uint32_t k, uint32_t ycut);
uint32_t exp_sum(void);
uint32_t eram(uint32_t i);
void     norm_op(uint32_t o, uint32_t n, uint32_t recip);
void     putch(int c);
int      getch(void);     /* blocking; host exits at EOF */
int      rx_pending(void);
uint32_t cyc_lo(void);
uint32_t cyc_hi(void);
void     led(uint32_t v);
#else
#define MMIO(a) (*(volatile uint32_t *)(a))
#define VRAM_BASE 0x10000000u
#define BMEM_BASE 0x20000000u
#define UART_DATA MMIO(0x40000000u)
#define UART_STAT MMIO(0x40000004u)
#define CYC_LO    MMIO(0x40000010u)
#define CYC_HI    MMIO(0x40000014u)
#define LED_REG   MMIO(0x40000018u)
#define MAC_A     MMIO(0x50000000u)
#define MAC_B     MMIO(0x50000004u)
#define MAC_BSJ   MMIO(0x50000008u)
#define MAC_BSI   MMIO(0x5000000cu)
#define MAC_O     MMIO(0x50000010u)
#define MAC_N     MMIO(0x50000014u)
#define MAC_M     MMIO(0x50000018u)
#define MAC_CFG   MMIO(0x5000001cu)
#define MAC_CTRL  MMIO(0x50000020u)
#define MAC_ACCLO MMIO(0x50000024u)
#define MAC_ACCHI MMIO(0x50000028u)
#define MAC_OMAX  MMIO(0x5000002cu)
#define MAC_K     MMIO(0x50000030u)
#define MAC_YCUT  MMIO(0x50000034u)
#define MAC_RECIP MMIO(0x50000038u)
#define MAC_SUM   MMIO(0x5000003cu)
#define MAC_C     MMIO(0x50000040u)
#define ERAM_BASE 0x50001000u

/* Every access to VRAM/BMEM/MAC registers stalls on the bus while the MAC engine is
   busy, so no polling is needed anywhere. */
static inline int32_t vr(uint32_t idx) { return (int32_t)MMIO(VRAM_BASE + 4 * idx); }
static inline void vw(uint32_t idx, int32_t v) { MMIO(VRAM_BASE + 4 * idx) = (uint32_t)v; }
static inline int32_t br(uint32_t idx) { return (int32_t)MMIO(BMEM_BASE + 4 * idx); }
static inline void bw(uint32_t idx, int32_t v) { MMIO(BMEM_BASE + 4 * idx) = (uint32_t)v; }
static inline void mac(uint32_t a, uint32_t b, uint32_t bsj, uint32_t bsi, uint32_t flags,
                       uint32_t o, uint32_t n, uint32_t m, uint32_t sh) {
  MAC_A = a; MAC_B = b; MAC_BSJ = bsj; MAC_BSI = bsi; MAC_O = o; MAC_N = n; MAC_M = m;
  MAC_CFG = sh | (flags << 8);
  MAC_CTRL = 1;
}
static inline void mac_c(uint32_t c) { MAC_C = c; }
/* element-wise: silu ? sat16((silu(V[a+j]) * V[b+j] + 2048) >> 12)
                      : sat16((((V[a+j] * V[b+j]) * r >> 17) + round) >> sh) */
static inline void ew_op(uint32_t a, uint32_t b, uint32_t o, uint32_t n, uint32_t silu, uint32_t r, uint32_t sh) {
  MAC_A = a; MAC_B = b; MAC_O = o; MAC_N = n; MAC_RECIP = r; MAC_CFG = sh;
  MAC_CTRL = silu ? 5 : 4;
}
static inline int32_t mac_omax(void) { return (int32_t)MAC_OMAX; }
static inline uint32_t mac_acc_lo(void) { return MAC_ACCLO; }
static inline uint32_t mac_acc_hi(void) { return MAC_ACCHI; }
/* softmax helper: e[t] = 2^-(((omax - V[a+t]) * k) >> 10)/256 in Q20 -> ERAM, with running sum */
static inline void exp_op(uint32_t a, uint32_t n, uint32_t k, uint32_t ycut) {
  MAC_A = a; MAC_N = n; MAC_K = k; MAC_YCUT = ycut; MAC_CTRL = 2;
}
static inline uint32_t exp_sum(void) { return MAC_SUM; }
static inline uint32_t eram(uint32_t i) { return MMIO(ERAM_BASE + 4 * i); }
/* V[o+t] = min(32767, (e[t] * recip) >> 22) */
static inline void norm_op(uint32_t o, uint32_t n, uint32_t recip) {
  MAC_O = o; MAC_N = n; MAC_RECIP = recip; MAC_CTRL = 3;
}
static inline void putch(int c) { while (UART_STAT & 1) ; UART_DATA = (uint32_t)c; }
static inline int rx_pending(void) { return (UART_STAT >> 1) & 1; }
static inline int getch(void) { while (!rx_pending()) ; return (int)(UART_DATA & 0xff); }
static inline uint32_t cyc_lo(void) { return CYC_LO; }
static inline uint32_t cyc_hi(void) { return CYC_HI; }
static inline void led(uint32_t v) { LED_REG = v; }
#endif
