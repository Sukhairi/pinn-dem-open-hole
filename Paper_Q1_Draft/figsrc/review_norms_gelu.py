"""Same metrics as review_norms.py for the tuned strong form (GELU, production setting, five seeds).
GELU is the exact erf form used by torch.nn.functional.gelu."""
import os, json, math, statistics as st
import numpy as np
import numpy_dem as N
import review_norms as RN
ROOT = RN.ROOT
erf = np.frompyfunc(math.erf, 1, 1)
def gelu(x): return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)).astype(float))
class GeluMLP:
    def __init__(self, path):
        sd = N.load_state(path); n = len([k for k in sd if k.endswith("weight")])
        self.W = [sd[f"layers.{i}.weight"] for i in range(n)]; self.b = [sd[f"layers.{i}.bias"] for i in range(n)]
    def __call__(self, xh):
        h = 2.0 * xh - 1.0
        for W, b in zip(self.W[:-1], self.b[:-1]): h = gelu(h @ W.T + b)
        return (h @ self.W[-1].T + self.b[-1]) * xh
def fields(path, xy, h=1e-6):
    E, nu, S0, L = 71000.0, 0.33, 60.0, 6.0; U = S0 * L / E; C1, C2 = 1 / (1 - nu ** 2), 1 / (2 * (1 + nu))
    net = GeluMLP(path); xh = xy / L; u = net(xh); ex, ey = np.array([[h, 0.0]]), np.array([[0.0, h]])
    du = (net(xh + ex) - net(xh - ex)) / (2 * h); dv = (net(xh + ey) - net(xh - ey)) / (2 * h)
    exx, eyy, g = du[:, 0], dv[:, 1], du[:, 1] + dv[:, 0]
    return dict(ux=u[:, 0] * U, uy=u[:, 1] * U, sxx=C1 * (exx + nu * eyy) * S0, syy=C1 * (eyy + nu * exx) * S0, sxy=C2 * g * S0)
rows = [RN.metrics(fields(os.path.join(ROOT, "results", "fields_tune", f"t2_gelu_seed{s}_net.pt"), RN.xy)) for s in range(5)]
res = {m: st.median(r[m] for r in rows) for m in rows[0]}
print({m: round(v, 4) for m, v in res.items()})
json.dump(res, open(os.path.join(ROOT, "Paper_Q1_Draft", "review_data", "norms_gelu.json"), "w"), indent=1)
