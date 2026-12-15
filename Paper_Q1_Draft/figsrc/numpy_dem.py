"""Torch-free evaluation of the trained DEM networks (Geometri/hasil_geometri/*.pt).

The .pt files are zip archives with a pickled state dict. They are read with a
small custom unpickler, the tanh network and hard ansatz of geom_model.py are
re-implemented in numpy, and strains are obtained by central differences in
the normalised coordinates (step 1e-6, float64, error far below plotting
resolution). The port is validated against the stored FEM/DEM profile CSVs.
"""
import math, os, pickle, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.abspath(os.path.join(HERE, "..", "..", "Geometri"))
sys.path.insert(0, GEO)
import geom_model as G  # noqa: E402


class _Storage:
    def __init__(self, key): self.key = key


def _rebuild(storage, offset, size, stride, *a, **k):
    return ("T", storage, offset, tuple(size), tuple(stride))


def load_state(path):
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    pkl = [n for n in names if n.endswith("data.pkl")][0]
    root = pkl[: -len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return _rebuild
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if mod == "torch" and name.endswith("Storage"):
                return type(name, (), {"dt": np.float64 if "Double" in name else np.float32})
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, stype, key, _, numel = pid
            return (stype, key, numel)

    obj = U(zf.open(pkl)).load()
    out = {}
    for k, (_, st, off, size, stride) in obj.items():
        stype, key, numel = st
        raw = np.frombuffer(zf.read(f"{root}data/{key}"), dtype=stype.dt)
        n = int(np.prod(size)) if size else 1
        out[k] = raw[off: off + n].reshape(size).astype(np.float64)
    return out


class Net:
    def __init__(self, path, g, ansatz):
        sd = load_state(path)
        n = len([k for k in sd if k.endswith("weight")])
        self.W = [sd[f"lin.{i}.weight"] for i in range(n)]
        self.b = [sd[f"lin.{i}.bias"] for i in range(n)]
        self.g, self.ansatz = g, ansatz

    def _rin(self, phi):
        g = self.g
        c, s = np.cos(phi), np.sin(phi)
        a, b = g.ah, g.bh
        return a * b / np.sqrt((b * c) ** 2 + (a * s) ** 2)

    def __call__(self, xy):
        g = self.g
        x, y = xy[:, 0:1], xy[:, 1:2]
        feats = [2 * x - 1, 2 * y - 1]
        if self.ansatz == "log":
            X, Y = x - g.cx, y - g.cy
            rho = np.maximum(np.sqrt(X * X + Y * Y), 1e-14)
            phi = np.arctan2(Y, X)
            xi = np.log(rho / self._rin(phi)) / math.log(1.0 / g.feat)
            feats += [2 * xi - 1, np.cos(2 * phi), np.sin(2 * phi)]
        h = np.concatenate(feats, 1)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W.T + b)
        o = h @ self.W[-1].T + self.b[-1]
        if self.ansatz == "baku":
            return np.concatenate([x * o[:, 0:1], y * o[:, 1:2]], 1)
        return np.concatenate([x * (o[:, 0:1] - G.MAT["nu"]), y * (1.0 + o[:, 1:2])], 1)


def fields(case_name, seed=0, ansatz="log", tag="", xy_mm=None, h=1e-6):
    """Return dict(ux,uy,sxx,syy,sxy) in mm and MPa at xy_mm (N,2)."""
    case = G.KASUS[case_name]
    g, _, _ = G.domain_points(case, 8, 8, 4, 2.0)
    suffix = ("" if ansatz == "log" else f"_{ansatz}") + tag
    p = os.path.join(GEO, "hasil_geometri", case_name, f"{case_name}{suffix}_seed{seed}.pt")
    net = Net(p, g, ansatz)
    L, E, nu, s0 = case["L"], G.MAT["E"], G.MAT["nu"], G.MAT["sigma0"]
    xh = np.asarray(xy_mm, float) / L
    u = net(xh)
    ex = np.array([[h, 0.0]]); ey = np.array([[0.0, h]])
    du = (net(xh + ex) - net(xh - ex)) / (2 * h)   # d(uh,vh)/dx
    dv = (net(xh + ey) - net(xh - ey)) / (2 * h)   # d(uh,vh)/dy
    exx, eyy = du[:, 0], dv[:, 1]
    gxy = du[:, 1] + dv[:, 0]
    C1, C2 = 1.0 / (1 - nu ** 2), 1.0 / (2 * (1 + nu))
    U_REF = s0 * L / E
    return dict(ux=u[:, 0] * U_REF, uy=u[:, 1] * U_REF,
                sxx=C1 * (exx + nu * eyy) * s0, syy=C1 * (eyy + nu * exx) * s0,
                sxy=C2 * gxy * s0)
