"""Compare the integer golden model (sim/golden --logits) against the float32 reference:
teacher-forced cross-entropy and top-1 agreement on the calibration stories."""
import json, os, subprocess, sys
import numpy as np
from ref import Model

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
m = Model(os.path.join(here, "stories260K.bin"))
seqs = json.load(open(os.path.join(here, sys.argv[1] if len(sys.argv) > 1 else "calib_tokens.json")))
tf = os.path.join(root, "build", "tf_tokens.txt")
open(tf, "w").write("\n".join(" ".join(map(str, s)) for s in seqs) + "\n")
raw = subprocess.run([os.path.join(root, "build", "golden"), "--logits", tf], cwd=root, capture_output=True, check=True).stdout
q = np.frombuffer(raw, "<i2").reshape(-1, m.V).astype(np.float64) / 512.0


def ce(lg, tgt):
    lp = lg - lg.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    return -lp[np.arange(len(tgt)), tgt]


p = 0
cf, ci, agree, n, err = [], [], 0, 0, []
for s in seqs:
    ref = m.run(s).astype(np.float64)
    qi = q[p:p + len(s)]; p += len(s)
    tgt = np.array(s[1:])
    cf.append(ce(ref[:-1], tgt)); ci.append(ce(qi[:-1], tgt))
    agree += (ref.argmax(1) == qi.argmax(1)).sum(); n += len(s)
    err.append(np.abs(ref - qi).max(1))
cf, ci, err = np.concatenate(cf), np.concatenate(ci), np.concatenate(err)
print(f"tokens {n} | float CE {cf.mean():.4f} | int CE {ci.mean():.4f} ({(ci.mean()/cf.mean()-1)*100:+.2f}%) | "
      f"top-1 agreement {agree/n*100:.1f}% | max|dlogit| mean {err.mean():.3f} worst {err.max():.3f}")
