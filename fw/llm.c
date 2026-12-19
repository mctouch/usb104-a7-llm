// Integer-only llama2-architecture transformer (stories260K) for the USB104 A7 SoC.
// The same file is compiled for the PicoRV32 firmware and for the host golden model,
// so the FPGA token stream can be compared bit-for-bit against the host.
#include "hal.h"
#include "model_data.h"

// ---- VRAM layout (int16 entries) -------------------------------------------------
enum {
  V_X = 0, V_XB = 64, V_Q = 128, V_K = 192, V_Q2 = 224, V_AO = 288,
  V_H1 = 384, V_H3 = 556, V_HB = 728, V_TMP = 900, V_ONE = 901, V_ROT = 904,
  V_ATT = 1024, V_LOG = 1536, V_RMSW = 2048
};

static uint16_t toks[SEQ + 8];
static char line[200];
static uint32_t rng_state = 0x1234567u;
static uint32_t cfg_temp = 205;   // temperature * 256 (0.8)
static uint32_t cfg_ycut = 1106;  // min-p cutoff in 1/256 octaves (p < 0.05*pmax dropped)
static uint32_t cfg_len = SEQ;
static int32_t logit_max;

static inline int32_t sat16(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : v); }

static uint32_t isqrt32(uint32_t v) {
  uint32_t r = 0, b = 1u << 30;
  while (b > v) b >>= 2;
  while (b) {
    if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1;
    b >>= 2;
  }
  return r;
}

// Constant VRAM contents the datapath needs: RMSNorm gains, the embedding scale and the zero
// background of the RoPE rotation matrix.  (Re)written after anything that scribbles on VRAM.
static void vram_init(void) {
  for (uint32_t i = 0; i < (2 * NL + 1) * DIM; i++) vw(V_RMSW + i, RMS_W[i]);
  for (uint32_t i = 0; i < 64; i++) vw(V_ROT + i, 0);
  vw(V_ONE, 1 << (10 - EMB_SH));
}

// xb = g * x / rms(x); x, xb Q10, gains g Q12 at VRAM[gain].  The sum of squares and the
// scaling both run in the co-processor; the CPU only does one sqrt and one divide.
static void rmsnorm(uint32_t src, uint32_t dst, uint32_t gain) {
  mac(src, src, 1, 0, F_BSEL, V_TMP, DIM, 1, 0);
  uint32_t ms = (mac_acc_hi() << 26) | (mac_acc_lo() >> 6);  // mean square, Q20
  ms += 10;                                                  // eps = 1e-5
  uint32_t zh = 0;
  while (!(ms & 0xC0000000u)) { ms <<= 2; zh++; }
  uint32_t s = isqrt32(ms);          // [2^15, 2^16)
  ew_op(src, gain, dst, DIM, 0, 0x80000000u / s, 16 - zh);
}

static void forward(uint32_t tok, uint32_t pos) {
  mac(V_ONE, EMB_OFF + tok * DIM, 1, 1, 0, V_X, 1, DIM, 0);  // x = emb[tok], Q10
  const int16_t *rope = ROPE + pos * HS;
  for (uint32_t f = 0; f < HS / 2; f++) {  // 8x8 block-diagonal rotation for this position
    int32_t c = rope[2 * f], s = rope[2 * f + 1];
    uint32_t r = V_ROT + 18 * f;
    vw(r, c); vw(r + 1, -s); vw(r + 8, s); vw(r + 9, c);
  }
  uint32_t T = pos + 1;
  for (uint32_t l = 0; l < NL; l++) {
    const uint8_t *sh = W_SH + l * T_N;
    const uint32_t *wo = W_OFF + l * T_N;
    uint32_t kvl = KV_BASE + l * SEQ * 64;   // this layer's KV cache: [pos][k(32) | v(32)]
    uint32_t kvo = (l * SEQ + pos) * 64;     // KV-relative slot of the current position

    rmsnorm(V_X, V_XB, V_RMSW + (2 * l) * DIM);
    mac(V_XB, wo[T_WQ], 1, DIM, 0, V_Q, DIM, DIM, sh[T_WQ] + 1);             // q, Q9
    mac(V_XB, wo[T_WK], 1, DIM, 0, V_K, DIM, KVD, sh[T_WK] + 1);             // k, Q9
    mac(V_XB, wo[T_WV], 1, DIM, F_OKV, kvo + 32, DIM, KVD, sh[T_WV] + 4);    // v -> cache, Q6
    for (uint32_t h = 0; h < NH; h++)                                         // RoPE(q), Q9
      mac(V_Q + h * HS, V_ROT, 1, HS, F_BSEL, V_Q2 + h * HS, HS, HS, 15);
    for (uint32_t g = 0; g < KVD / HS; g++)                                   // RoPE(k) -> cache, Q3
      mac(V_K + g * HS, V_ROT, 1, HS, F_BSEL | F_OKV, kvo + g * HS, HS, HS, 21);

    for (uint32_t h = 0; h < NH; h++) {
      uint32_t g = (h >> 1) * HS;
      mac(V_Q2 + h * HS, kvl + g, 1, 64, 0, V_ATT, HS, T, 7);       // q.k over all positions -> Q5
      exp_op(V_ATT, T, 4179u, 0xFFFFFu);                            // exp((s - max)/sqrt(HS)), Q20
      norm_op(V_ATT, T, 0x80000000u / (exp_sum() >> 6));            // softmax -> Q15
      mac(V_ATT, kvl + 32 + g, 64, 1, 0, V_AO + h * HS, T, HS, 9);  // att.v -> Q12
    }
    mac_c(V_X);
    mac(V_AO, wo[T_WO], 1, DIM, F_ADD, V_X, DIM, DIM, sh[T_WO] + 2);          // x += wo.ao, Q10

    rmsnorm(V_X, V_XB, V_RMSW + (2 * l + 1) * DIM);
    mac(V_XB, wo[T_W1], 1, DIM, 0, V_H1, DIM, HID, sh[T_W1] - 1);            // Q11
    mac(V_XB, wo[T_W3], 1, DIM, 0, V_H3, DIM, HID, sh[T_W3] - 1);            // Q11
    ew_op(V_H1, V_H3, V_HB, HID, 1, 0, 0);                                    // silu(h1)*h3, Q10
    mac_c(V_X);
    mac(V_HB, wo[T_W2], 1, HID, F_ADD, V_X, HID, DIM, sh[T_W2]);              // x += w2.hb, Q10
  }
  rmsnorm(V_X, V_XB, V_RMSW + (2 * NL) * DIM);
  mac(V_XB, EMB_OFF, 1, DIM, 0, V_LOG, DIM, NV, EMB_SH + 1);  // logits, Q9
  logit_max = mac_omax();
}

static uint32_t rng(void) {
  uint32_t x = rng_state;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return rng_state = x;
}

static uint32_t sample(void) {
  if (cfg_temp == 0) {
    for (uint32_t i = 0; i < NV; i++) if (vr(V_LOG + i) == logit_max) return i;
    return 0;
  }
  // p ~ exp((l - max)/temp): k = (0.5/ln2)*256*1024 / (temp*256); min-p cut-off via ycut
  exp_op(V_LOG, NV, 189092u / cfg_temp, cfg_ycut);
  uint32_t r = (uint32_t)(((uint64_t)rng() * exp_sum()) >> 32);
  uint32_t cum = 0, last = 0;
  for (uint32_t i = 0; i < NV; i++) {
    uint32_t e = eram(i);
    if (!e) continue;
    cum += e;
    last = i;
    if (r < cum) return i;
  }
  return last;
}

// ---- console helpers ---------------------------------------------------------------
static void puts_(const char *s) { while (*s) putch(*s++); }
static void puthex(uint32_t v, int digits) {
  for (int i = digits - 1; i >= 0; i--) putch("0123456789abcdef"[(v >> (4 * i)) & 15]);
}
static void putdec(uint32_t v) {
  char b[12]; int n = 0;
  do { b[n++] = (char)('0' + v % 10); v /= 10; } while (v);
  while (n) putch(b[--n]);
}

// ---- tokenizer (port of llama2.c encode/decode) --------------------------------------
static int tok_cmp(const uint8_t *s, uint32_t n, uint32_t id) {
  const uint8_t *t = VOCAB_STR + VOCAB_OFF[id];
  uint32_t tn = VOCAB_OFF[id + 1] - VOCAB_OFF[id];
  uint32_t m = n < tn ? n : tn;
  for (uint32_t i = 0; i < m; i++) if (s[i] != t[i]) return s[i] < t[i] ? -1 : 1;
  return n == tn ? 0 : (n < tn ? -1 : 1);
}
static int tok_lookup(const uint8_t *s, uint32_t n) {
  int lo = 0, hi = NV - 1;
  while (lo <= hi) {
    int mid = (lo + hi) >> 1;
    int c = tok_cmp(s, n, VOCAB_SORT[mid]);
    if (c == 0) return VOCAB_SORT[mid];
    if (c < 0) hi = mid - 1; else lo = mid + 1;
  }
  return -1;
}
static uint32_t encode(const char *text) {
  uint32_t n = 0;
  toks[n++] = 1;  // BOS
  if (!text[0]) return n;
  toks[n++] = (uint16_t)tok_lookup((const uint8_t *)" ", 1);
  for (const uint8_t *p = (const uint8_t *)text; *p && n < SEQ / 2; p++) {
    int id = tok_lookup(p, 1);
    toks[n++] = (uint16_t)(id >= 0 ? id : *p + 3);
  }
  for (;;) {
    int best = -1, best_id = 0, best_rank = -32768;
    for (uint32_t i = 0; i + 1 < n; i++) {
      uint8_t buf[16];
      uint32_t la = VOCAB_OFF[toks[i] + 1] - VOCAB_OFF[toks[i]];
      uint32_t lb = VOCAB_OFF[toks[i + 1] + 1] - VOCAB_OFF[toks[i + 1]];
      if (la + lb > sizeof buf) continue;
      for (uint32_t k = 0; k < la; k++) buf[k] = VOCAB_STR[VOCAB_OFF[toks[i]] + k];
      for (uint32_t k = 0; k < lb; k++) buf[la + k] = VOCAB_STR[VOCAB_OFF[toks[i + 1]] + k];
      int id = tok_lookup(buf, la + lb);
      if (id >= 0 && VOCAB_RANK[id] > best_rank) { best = (int)i; best_id = id; best_rank = VOCAB_RANK[id]; }
    }
    if (best < 0) break;
    toks[best] = (uint16_t)best_id;
    for (uint32_t i = (uint32_t)best + 1; i + 1 < n; i++) toks[i] = toks[i + 1];
    n--;
  }
  return n;
}
static void put_token(uint32_t prev, uint32_t t) {
  if (t >= 3 && t < 259) {  // raw byte token
    uint32_t c = t - 3;
    if ((c >= 32 && c < 127) || c == '\n' || c == '\t') putch((int)c);
    return;
  }
  const uint8_t *s = VOCAB_STR + VOCAB_OFF[t];
  uint32_t n = VOCAB_OFF[t + 1] - VOCAB_OFF[t];
  if (prev == 1 && n && s[0] == ' ') { s++; n--; }
  while (n--) putch(*s++);
}

// ---- generation ----------------------------------------------------------------------
static void generate(const char *prompt) {
  uint32_t np = encode(prompt);
  uint32_t tok = toks[0], pos = 0, ngen = 0;
  uint32_t c0l = cyc_lo(), c0h = cyc_hi();
  while (pos < cfg_len) {
    led(pos);
    forward(tok, pos);
    uint32_t next = pos + 1 < np ? toks[pos + 1] : sample();
    pos++;
    if (next == 1 || next == 2) break;
    put_token(tok, next);
    tok = next;
    ngen++;
    if (rx_pending()) break;  // any key aborts
  }
  uint32_t c1l = cyc_lo(), c1h = cyc_hi();
  uint32_t dl = c1l - c0l, dh = c1h - c0h - (c1l < c0l);
  puts_("\n[tok="); putdec(ngen);
  puts_(" prompt="); putdec(np);
  puts_(" cyc=0x"); puthex(dh, 8); puthex(dl, 8);
  puts_("]\n");
}

static int32_t sigmoid_q15(int32_t h) {  // h Q11; CPU reference for the SILU unit (self-test only)
  if (h < -16384) return 0;
  if (h >= 16384) return 32767;
  uint32_t u = (uint32_t)(h + 16384);
  uint32_t i = u >> 8, fr = u & 255;
  return SIG[i] + (((SIG[i + 1] - SIG[i]) * (int32_t)fr) >> 8);
}

// ---- power-on self test: every result is a checksum the host golden model reproduces --
static void selftest(void) {
  uint32_t s1 = 0, s2 = 0;
  for (uint32_t i = 0; i < 262144; i++) {  // weight ROM contents, order-sensitive
    uint32_t v = (uint32_t)br(i);
    s1 += v;
    s2 = (s2 << 1 | s2 >> 31) ^ (v + i);
  }
  puts_("ST rom="); puthex(s1, 8); putch('.'); puthex(s2, 8);

  uint32_t x = 0x2545F491u, s = 0;  // KV RAM write/read-back over the full depth
  for (uint32_t i = 0; i < KV_N; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; bw(KV_BASE + i, (int32_t)(x & 0x1ff) - 256); }
  for (uint32_t i = 0; i < KV_N; i++) { uint32_t v = (uint32_t)br(KV_BASE + i); s = (s << 1 | s >> 31) ^ (v + i); }
  puts_(" kv="); puthex(s, 8);

  s = 0;  // VRAM + MAC engine in all addressing modes, checked against CPU arithmetic too
  for (uint32_t i = 0; i < VRAM_N; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; vw(i, (int32_t)(x & 0xffff) - 32768); }
  for (uint32_t i = 0; i < VRAM_N; i++) s = (s << 1 | s >> 31) ^ ((uint32_t)vr(i) + i);
  puts_(" vram="); puthex(s, 8);
  uint32_t bad = 0;
  s = 0;
  for (uint32_t t = 0; t < 24; t++) {
    uint32_t n = 1 + (t * 37) % 200, m = 1 + (t * 5) % 9, shv = (t * 7) % 20, bsel = (t % 3 == 2);
    uint32_t bsj = 1 + t % 5, bsi = 3 + t, a = 100 + t * 11, add = (t % 4 == 3), c = 3000 + 13 * t;
    uint32_t b = bsel ? 16 + t : (t & 1 ? KV_BASE + 4096 * t + 7 : 1000 * t + 3);
    uint32_t o = 1900 + t;
    mac_c(c);
    mac(a, b, bsj, bsi, bsel | (add ? F_ADD : 0), o, n, m, shv);
    int32_t omax = mac_omax();
    uint32_t alo = mac_acc_lo(), ahi = mac_acc_hi();
    int32_t cmax = -32768;
    int64_t acc = 0;
    for (uint32_t i = 0; i < m; i++) {  // reference with the CPU's own multiplier
      acc = 0;
      for (uint32_t j = 0; j < n; j++) {
        uint32_t bi = b + i * bsi + j * bsj;
        acc += (int64_t)(vr(a + j) * (bsel ? vr(bi) : br(bi)));
      }
      int64_t r = shv ? (acc + ((int64_t)1 << (shv - 1))) >> shv : acc;
      int32_t r16 = r > 32767 ? 32767 : (r < -32768 ? -32768 : (int32_t)r);
      if (r16 > cmax) cmax = r16;
      if (add) { r16 += vr(c + i); r16 = r16 > 32767 ? 32767 : (r16 < -32768 ? -32768 : r16); }
      if (vr(o + i) != r16) bad++;
      s = (s << 1 | s >> 31) ^ (uint32_t)vr(o + i);
    }
    if (omax != cmax || alo != (uint32_t)acc || (ahi & 0xffff) != ((uint32_t)(acc >> 32) & 0xffff)) bad++;
    s ^= alo + ahi;
  }
  for (uint32_t t = 0; t < 6; t++) {  // MAC results written straight into the KV cache (9-bit saturation)
    uint32_t n = 2 + t * 9, m = 8 + t, shv = 14 + t, o = 70000 + 5000 * t, a = 2100 + 31 * t, b = 40 + 17 * t;
    mac(a, b, 1, 2, F_BSEL | F_OKV, o, n, m, shv);
    for (uint32_t i = 0; i < m; i++) {
      int64_t acc = 0;
      for (uint32_t j = 0; j < n; j++) acc += (int64_t)(vr(a + j) * vr(b + i * 2 + j));
      int64_t r = (acc + ((int64_t)1 << (shv - 1))) >> shv;
      int32_t r9 = r > 255 ? 255 : (r < -256 ? -256 : (int32_t)r);
      if (br(KV_BASE + o + i) != r9) bad++;
      s = (s << 1 | s >> 31) ^ (uint32_t)br(KV_BASE + o + i);
    }
  }
  puts_(" mac="); puthex(s, 8); putch('/'); putdec(bad);

  s = 0; bad = 0;  // element-wise unit: RMSNorm scaling and SiLU gate against CPU arithmetic
  for (uint32_t t = 0; t < 8; t++) {
    uint32_t n = 5 + t * 23, a = 1100 + 40 * t, b = 2500 + 70 * t, o = 3400 + 10 * t, silu = t & 1;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    uint32_t rr = 32769 + (x & 0x7fff) + (t == 6 ? 0x8000 - (x & 0x7fff) - 1 : 0), shv = 2 + (t * 3) % 15;
    if (silu && t != 7) for (uint32_t j = 0; j < n; j++) vw(a + j, vr(a + j) >> 1);  // mostly inside the +-8 sigmoid range
    ew_op(a, b, o, n, silu, rr, shv);
    for (uint32_t j = 0; j < n; j++) {
      int32_t p = vr(a + j), q = vr(b + j);
      int64_t r;
      if (silu) r = ((int64_t)((p * sigmoid_q15(p) + 16384) >> 15) * q + 2048) >> 12;
      else r = ((((int64_t)(p * q) * (int64_t)rr) >> 17) + ((int64_t)1 << (shv - 1))) >> shv;
      int32_t r16 = r > 32767 ? 32767 : (r < -32768 ? -32768 : (int32_t)r);
      if (vr(o + j) != r16) bad++;
      s = (s << 1 | s >> 31) ^ (uint32_t)vr(o + j);
    }
  }
  puts_(" ew="); puthex(s, 8); putch('/'); putdec(bad);

  s = 0; bad = 0;  // softmax helper (EXP + NORM ops) against the same math done by the CPU
  vw(V_TMP, 1);
  for (uint32_t t = 0; t < 6; t++) {
    uint32_t n = t == 5 ? 512 : 3 + t * 97, kk = t % 3 == 0 ? 4179u : (t % 3 == 1 ? 300u : 7272u);
    uint32_t yc = (t & 1) ? 1106u : 0xFFFFFu, mask = t < 3 ? 0x3ffu : 0xffffu;
    for (uint32_t i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; vw(V_LOG + i, (int32_t)(x & mask) - (int32_t)(mask >> 1)); }
    mac(V_TMP, V_LOG, 1, 1, F_BSEL, V_ATT, 1, n, 0);  // copy through the MAC: omax = max of the vector
    int32_t mx = mac_omax();
    exp_op(V_ATT, n, kk, yc);
    uint32_t sum = exp_sum(), csum = 0;
    for (uint32_t i = 0; i < n; i++) {
      uint32_t y = ((uint32_t)(mx - vr(V_LOG + i)) * kk) >> 10, ip = y >> 8;
      uint32_t e = (y <= yc && ip < 21) ? EXP2[y & 255] >> ip : 0;
      csum += e;
      if (eram(i) != e) bad++;
      s = (s << 1 | s >> 31) ^ eram(i);
    }
    if (sum != csum) bad++;
    uint32_t recip = 0x80000000u / (sum >> 6);
    norm_op(V_ATT, n, recip);
    for (uint32_t i = 0; i < n; i++) {
      uint32_t a = (uint32_t)(((uint64_t)eram(i) * recip) >> 22);
      if (a > 32767) a = 32767;
      if ((uint32_t)vr(V_ATT + i) != a) bad++;
      s = (s << 1 | s >> 31) ^ (uint32_t)vr(V_ATT + i);
    }
    s ^= sum;
  }
  puts_(" smax="); puthex(s, 8); putch('/'); putdec(bad);

  s = 0;  // CPU mul/div/shift
  for (uint32_t i = 0; i < 2000; i++) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; uint32_t a = x;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; uint32_t b = x | 1;
    s += a * b;
    s ^= (uint32_t)(((uint64_t)a * b) >> 32);
    s += (uint32_t)(((int64_t)(int32_t)a * (int32_t)b) >> 32);
    s ^= (uint32_t)(((int64_t)(int32_t)a * (int64_t)(uint64_t)b) >> 32);
    s += a / b; s ^= a % b;
    s += (uint32_t)((int32_t)a / (int32_t)b); s ^= (uint32_t)((int32_t)a % (int32_t)b);
    s += (uint32_t)((int32_t)a >> (b & 31)); s ^= a << (a & 31);
  }
  puts_(" cpu="); puthex(s, 8); putch('\n');
  vram_init();
}

static uint32_t parse_u(const char *p) {
  uint32_t v = 0;
  while (*p == ' ') p++;
  while (*p >= '0' && *p <= '9') v = v * 10 + (uint32_t)(*p++ - '0');
  return v;
}

void llm_main(void) {
  puts_("\nUSB104-A7 LLM: stories260K (llama2 arch, 5L/8H/d64, int9 weights) on PicoRV32 + transformer co-processor IP\n");
  selftest();
  for (;;) {
    putch('>'); putch(4);  // EOT = ready for a command
    uint32_t n = 0;
    for (;;) {
      int c = getch();
      if (c == '\n' || c == '\r') break;
      if (n < sizeof line - 1) line[n++] = (char)c;
    }
    line[n] = 0;
    if (!line[0]) continue;                                                               // empty line: re-prompt (host sync)
    if (line[0] == '/') {
      if (line[1] == 'g') { generate(""); continue; }                                     // /go : unconditional story
      if (line[1] == 's') rng_state = parse_u(line + 5) | 1;                              // /seed N
      else if (line[1] == 't' && line[3] == 'm') {                                        // /temp percent (0 = greedy)
        cfg_temp = parse_u(line + 5) * 256 / 100;
        if (cfg_temp && cfg_temp < 26) cfg_temp = 26;
      }
      else if (line[1] == 'y') { cfg_ycut = parse_u(line + 5); if (cfg_ycut > 0xFFFFFu) cfg_ycut = 0xFFFFFu; }  // /ycut N
      else if (line[1] == 'l') { cfg_len = parse_u(line + 4); if (cfg_len > SEQ || !cfg_len) cfg_len = SEQ; }  // /len N
      else if (line[1] == 't') selftest();                                                // /test
      puts_("ok\n");
    } else {
      generate(line);
    }
  }
}
