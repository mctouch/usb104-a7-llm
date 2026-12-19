"""Float32 numpy reference of Karpathy's llama2.c forward pass (stories260K).

Used as ground truth for the fixed-point FPGA model: produces per-step logits and
records the dynamic range of every intermediate so Q-formats can be chosen from data.
"""
import struct
import numpy as np


class Model:
    def __init__(self, path):
        raw = open(path, "rb").read()
        dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack("7i", raw[:28])
        shared = vocab > 0
        vocab = abs(vocab)
        self.dim, self.hidden, self.L, self.H, self.KVH, self.V, self.S = dim, hidden, n_layers, n_heads, n_kv, vocab, seq
        self.hs = dim // n_heads
        self.kvd = self.hs * n_kv
        w = np.frombuffer(raw[28:], dtype=np.float32)
        p = 0

        def take(*shape):
            nonlocal p
            n = int(np.prod(shape))
            a = w[p:p + n].reshape(shape).copy()
            p += n
            return a

        L = n_layers
        self.emb = take(vocab, dim)
        self.rms_att = take(L, dim)
        self.wq = take(L, dim, dim)
        self.wk = take(L, self.kvd, dim)
        self.wv = take(L, self.kvd, dim)
        self.wo = take(L, dim, dim)
        self.rms_ffn = take(L, dim)
        self.w1 = take(L, hidden, dim)
        self.w2 = take(L, dim, hidden)
        self.w3 = take(L, hidden, dim)
        self.rms_final = take(dim)
        p += seq * self.hs  # legacy freq_cis real+imag
        self.wcls = self.emb if shared else take(vocab, dim)
        assert p == len(w) or not shared, (p, len(w))
        self.stats = {}

    def _st(self, name, a):
        m = float(np.max(np.abs(a)))
        if m > self.stats.get(name, 0.0):
            self.stats[name] = m

    @staticmethod
    def rmsnorm(x, wt):
        ss = np.float32(np.mean(x * x) + 1e-5)
        return wt * (x / np.sqrt(ss))

    def run(self, tokens, kq=None, vq=None):
        """Teacher-forced pass over `tokens`; returns logits[len(tokens), V]."""
        hs, kvd, H = self.hs, self.kvd, self.H
        kv_mul = H // self.KVH
        T = len(tokens)
        kc = np.zeros((self.L, T, kvd), np.float32)
        vc = np.zeros((self.L, T, kvd), np.float32)
        out = np.zeros((T, self.V), np.float32)
        freqs = 1.0 / (10000.0 ** (np.arange(0, hs, 2, dtype=np.float32) / hs))
        for pos, tok in enumerate(tokens):
            x = self.emb[tok].copy()
            ang = pos * freqs
            c, s = np.cos(ang), np.sin(ang)
            for l in range(self.L):
                self._st("x", x)
                xb = self.rmsnorm(x, self.rms_att[l])
                self._st("xb_att", xb)
                q = self.wq[l] @ xb
                k = self.wk[l] @ xb
                v = self.wv[l] @ xb
                for vec in (q, k):
                    a = vec.reshape(-1, hs // 2, 2)
                    a0 = a[..., 0] * c - a[..., 1] * s
                    a1 = a[..., 0] * s + a[..., 1] * c
                    a[..., 0], a[..., 1] = a0, a1
                self._st("q", q); self._st(f"k{l}", k); self._st(f"v{l}", v)
                if kq: k = kq(k, l)
                if vq: v = vq(v, l)
                kc[l, pos], vc[l, pos] = k, v
                xb = np.zeros(self.dim, np.float32)
                for h in range(H):
                    g = (h // kv_mul) * hs
                    att = kc[l, :pos + 1, g:g + hs] @ q[h * hs:(h + 1) * hs] / np.sqrt(hs)
                    self._st("score", att)
                    att = np.exp(att - att.max()); att /= att.sum()
                    xb[h * hs:(h + 1) * hs] = att @ vc[l, :pos + 1, g:g + hs]
                self._st("attn_out", xb)
                d = self.wo[l] @ xb
                self._st("wo_out", d)
                x = x + d
                xb = self.rmsnorm(x, self.rms_ffn[l])
                self._st("xb_ffn", xb)
                h1 = self.w1[l] @ xb
                h3 = self.w3[l] @ xb
                self._st("h1", h1); self._st("h3", h3)
                hb = h1 / (1.0 + np.exp(-h1)) * h3
                self._st("hb", hb)
                d = self.w2[l] @ hb
                self._st("w2_out", d)
                x = x + d
            self._st("x", x)
            xf = self.rmsnorm(x, self.rms_final)
            self._st("x_final", xf)
            out[pos] = self.wcls @ xf
            self._st("logits", out[pos])
        return out


def load_vocab(path, n):
    raw = open(path, "rb").read()
    p = 4
    toks, scores = [], []
    for _ in range(n):
        sc, ln = struct.unpack("fi", raw[p:p + 8]); p += 8
        toks.append(raw[p:p + ln]); p += ln
        scores.append(sc)
    return toks, scores


def sample_story(m, n, seed, temp=1.0):
    """Sample n tokens from the float model (slow O(n^2) but only used offline)."""
    rng = np.random.default_rng(seed)
    toks = [1]
    for _ in range(n - 1):
        lg = m.run(toks)[-1].astype(np.float64) / temp
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        t = int(rng.choice(len(pr), p=pr))
        if t == 1:
            break
        toks.append(t)
    return toks


if __name__ == "__main__":
    import sys, json, os
    here = os.path.dirname(os.path.abspath(__file__))
    m = Model(os.path.join(here, "stories260K.bin"))
    vocab, scores = load_vocab(os.path.join(here, "tok512.bin"), m.V)
    print("cfg", dict(dim=m.dim, hidden=m.hidden, L=m.L, H=m.H, KVH=m.KVH, V=m.V, S=m.S))
    for name in ("emb", "wq", "wk", "wv", "wo", "w1", "w2", "w3", "rms_att", "rms_ffn", "rms_final"):
        a = getattr(m, name)
        if a.ndim == 3:
            print(f"{name:10s} per-layer max|w|:", np.round(np.abs(a).reshape(a.shape[0], -1).max(1), 3))
        else:
            print(f"{name:10s} max|w| {np.abs(a).max():.3f}")
    seqs = []
    for seed in range(4):
        t = sample_story(m, 160, seed)
        seqs.append(t)
        print(f"--- seed {seed} ({len(t)} tok):", b"".join(vocab[i] for i in t[1:]).decode("utf8", "replace")[:160].replace("\n", " "))
    m.stats = {}
    for t in seqs:
        m.run(t)
    print("--- activation max|.| over", sum(map(len, seqs)), "tokens")
    for k_, v_ in sorted(m.stats.items()):
        print(f"{k_:10s} {v_:9.3f}")
    json.dump(seqs, open(os.path.join(here, "calib_tokens.json"), "w"))
