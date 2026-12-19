"""Empirical quantisation study: how much does int8 weights / low-bit KV cache cost?"""
import json, os, copy, numpy as np
from ref import Model
here = os.path.dirname(os.path.abspath(__file__))
m0 = Model(os.path.join(here, "stories260K.bin"))
seqs = json.load(open(os.path.join(here, "calib_tokens.json")))
WN = ("emb", "wq", "wk", "wv", "wo", "w1", "w2", "w3")

def ce_top1(m, **kw):
    ce, n, agree = 0.0, 0, 0
    for t, ref in zip(seqs, REF):
        lg = m.run(t, **kw).astype(np.float64)
        lp = lg - lg.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        tgt = np.array(t[1:])
        ce += -lp[np.arange(len(tgt)), tgt].sum(); n += len(tgt)
        agree += (lg.argmax(1) == ref.argmax(1)).sum()
    return ce / n, agree / sum(map(len, seqs))

def qw(a, bits, per_row):
    lim = 2 ** (bits - 1) - 1
    if per_row:
        mx = np.abs(a).max(-1, keepdims=True)
    else:
        mx = np.abs(a).reshape(a.shape[0], -1).max(1).reshape((-1,) + (1,) * (a.ndim - 1)) if a.ndim == 3 else np.abs(a).max()
    s = np.floor(np.log2(lim / mx))
    return np.clip(np.round(a * 2.0 ** s), -lim - 1, lim) / 2.0 ** s

def qmodel(bits, per_row):
    m = copy.copy(m0)
    for n_ in WN:
        setattr(m, n_, qw(getattr(m0, n_), bits, per_row).astype(np.float32))
    m.wcls = m.emb
    return m

def fq(frac, bits):
    lim = 2 ** (bits - 1)
    return lambda a, l: np.clip(np.round(a * 2.0 ** frac), -lim, lim - 1) / 2.0 ** frac

REF = [m0.run(t) for t in seqs]
print("float                         CE %.4f top1-agree %.3f" % ce_top1(m0))
for bits, pr in ((8, False), (8, True), (9, False), (16, False)):
    print("weights int%-2d per_row=%-5s    CE %.4f top1-agree %.3f" % ((bits, pr) + ce_top1(qmodel(bits, pr))))
m8 = qmodel(8, False)
for kb, kf, vb, vf in ((8, 2, 8, 5), (9, 3, 9, 6), (16, 9, 8, 5), (16, 9, 9, 6), (16, 9, 16, 12), (12, 6, 8, 5)):
    print("w int8 + K int%-2d Q%-2d V int%-2d Q%-2d  CE %.4f top1-agree %.3f" % ((kb, kf, vb, vf) + ce_top1(m8, kq=fq(kf, kb), vq=fq(vf, vb))))
