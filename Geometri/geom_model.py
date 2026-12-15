"""Geometry-generalised quadrature for the case studies on the 180 mm plate.

The ablation study of the manuscript runs on the 6 mm quarter plate with a
circular hole, and `DEM/dem_model.py` is written for that geometry: the hole
radius enters as a scalar constant `RH` and the domain is mapped by one
transfinite polar rule from the hole arc to the outer square. This module keeps
that map, generalises it, and adds the block decomposition the case studies
need. It does not reimplement the energy, the network or the training loop:
those are imported from `dem_model`, byte-identical to the ablation study.

Three things change relative to the ablation geometry.

1. The feature is star-shaped rather than circular. The inner boundary becomes
   a function R_in(phi) about a feature centre, which covers the circle, both
   ellipses, the U-notch arc and the V-notch wall with one expression.

2. The domain is decomposed into three blocks instead of one. With L / R = 180
   a single rule spanning hole to outer boundary cannot resolve the near field:
   the stress decays over about 3 R, which is 1.7 % of the domain. The near
   block carries a graded polar rule out to a distance `s1` from the feature,
   and the remaining L-shaped region is covered exactly by two rectangles.
   Every block carries its own tensor Gauss rule, so the composite rule is
   exact for the geometry and the three areas sum to the analytic area.

3. The feature may sit at a corner other than the origin. The notch cases place
   it at (L, 0) with the angular range [pi/2, pi], which turns the notch into
   the same star-shaped-feature problem as a hole at the origin.

Non-dimensionalisation is unchanged: xhat = x / L, uhat = u E / (sigma0 L),
sigmahat = sigma / sigma0, so the domain is the unit square and the feature is
small. `dem_model.configure` is called with the case's geometry so that the
material constants and the reference scaling stay consistent.

Verification, run by `selftest()` and by `jalankan_geometri.py check`, compares
the composite rule against closed forms for the area and the first moments of
every case. No training is run until those pass.

Usage as a library:

    import geom_model as G
    case = G.KASUS["ellipsA"]
    q = G.make_quadrature(case, n_rho=48, n_theta=48, n_far=24)
"""

import math
import numpy as np

# ----------------------------------------------------------------------
# Case definitions. Lengths in mm, exactly as specified for the case studies.
# ----------------------------------------------------------------------
# kind        "hole"  feature at the origin, angular range [0, pi/2]
#             "notch" feature at (L, 0), angular range [pi/2, pi]
# a, b        semi-axes in mm. For "hole": a along x, b along y, so the
#             perpendicular-to-load semi-axis is a and Kirsch gives
#             Kt = 1 + 2 a / b for an infinite plate.
# rn          notch size in mm (arc radius for U, leg length for V)
# probe_d     distance in mm from the feature apex at which sigma_yy is read
#             along the ligament y = 0. Defined for every case so that the five
#             cases are comparable on one pointwise quantity, and it is the
#             primary quantity for the V-notch, whose apex is singular.

MAT = dict(E=71000.0, nu=0.33, sigma0=60.0)
L_CASE = 180.0
L_LAMA = 6.0

KASUS = {
    "lingkaran": dict(kind="hole", a=1.0, b=1.0, L=L_CASE, probe_d=0.1,
                      kt_analitik=3.0,
                      nama="Lubang lingkaran R = 1 mm", nama_en="Circular hole R = 1 mm, 180 mm plate"),
    "ellipsA":   dict(kind="hole", a=1.0, b=0.5, L=L_CASE, probe_d=0.1,
                      kt_analitik=5.0,
                      nama="Ellips A, sumbu-x 1 mm, sumbu-y 0.5 mm", nama_en="Ellipse A, 1 mm along x, 0.5 mm along y, 180 mm plate"),
    "ellipsB":   dict(kind="hole", a=1.0, b=2.0, L=L_CASE, probe_d=0.1,
                      kt_analitik=2.0,
                      nama="Ellips B, sumbu-x 1 mm, sumbu-y 2 mm", nama_en="Ellipse B, 1 mm along x, 2 mm along y, 180 mm plate"),
    "unotch":    dict(kind="notch", profil="U", rn=1.0, L=L_CASE, probe_d=0.1,
                      kt_analitik=None,
                      nama="U-notch tepi kanan, radius 1 mm", nama_en="Edge U-notch, root radius 1 mm"),
    "vnotch":    dict(kind="notch", profil="V", rn=1.0, L=L_CASE, probe_d=0.1,
                      kt_analitik=None,
                      nama="V-notch tepi kanan, sudut total 90 derajat", nama_en="Edge V-notch, 90 degree included angle"),

    # Varian 6 mm. Ini benchmark lama studi ablasi, dipakai atas saran promotor
    # sebagai pembanding kedua. Fiturnya berukuran sama, 1 mm, tetapi domainnya
    # 30 kali lebih kecil, jadi rasio L / a turun dari 180 ke 6. kt_analitik tetap
    # nilai pelat tak hingga (Kirsch, 1898, untuk lingkaran a = b; Inglis, 1913,
    # untuk ellips a != b, K_t = 1 + 2a/b, yang reduksi ke Kirsch saat a = b);
    # pada rasio ini pelatnya jelas berhingga, sehingga FEM akan berada di atas
    # nilai pelat tak hingga (studi ablasi mengukur 3.2401 untuk lingkaran
    # terhadap 3.00 dari Kirsch). Yang dinilai tetap FEM, kt_analitik hanya
    # jangkar pelat-tak-hingga, bukan acuan medan.
    "lingkaran6": dict(kind="hole", a=1.0, b=1.0, L=L_LAMA, probe_d=0.1,
                       kt_analitik=3.0,
                       nama="Lubang lingkaran R = 1 mm, pelat 6 mm", nama_en="Circular hole R = 1 mm, 6 mm plate"),
    "ellipsA6":   dict(kind="hole", a=1.0, b=0.5, L=L_LAMA, probe_d=0.1,
                       kt_analitik=5.0,
                       nama="Ellips A, sumbu-x 1 mm, sumbu-y 0.5 mm, pelat 6 mm", nama_en="Ellipse A, 1 mm along x, 0.5 mm along y, 6 mm plate"),
    "ellipsB6":   dict(kind="hole", a=1.0, b=2.0, L=L_LAMA, probe_d=0.1,
                       kt_analitik=2.0,
                       nama="Ellips B, sumbu-x 1 mm, sumbu-y 2 mm, pelat 6 mm", nama_en="Ellipse B, 1 mm along x, 2 mm along y, 6 mm plate"),

    # Rasio antara. Maksud pelat 180 mm adalah mendekati pelat tak hingga
    # supaya solusi pelat-tak-hingga (Kirsch untuk kasus ini, lingkaran) berlaku
    # dan dapat dipakai memvalidasi metode. Untuk maksud itu 180 lebih besar
    # daripada yang diperlukan, sementara biayanya nyata: fraksi luas fitur
    # turun seperti (a/L)^2, dan akurasi tegangan DEM turun bersamanya. Ketiga
    # rasio di bawah dipakai mencari rasio terkecil yang solusi pelat-tak-
    # hingga-nya sudah berlaku dalam toleransi yang dinyatakan.
    "lingkaran12": dict(kind="hole", a=1.0, b=1.0, L=12.0, probe_d=0.1,
                        kt_analitik=3.0, nama="Lubang lingkaran R = 1 mm, pelat 12 mm", nama_en="Circular hole R = 1 mm, 12 mm plate"),
    "lingkaran24": dict(kind="hole", a=1.0, b=1.0, L=24.0, probe_d=0.1,
                        kt_analitik=3.0, nama="Lubang lingkaran R = 1 mm, pelat 24 mm", nama_en="Circular hole R = 1 mm, 24 mm plate"),
    "lingkaran48": dict(kind="hole", a=1.0, b=1.0, L=48.0, probe_d=0.1,
                        kt_analitik=3.0, nama="Lubang lingkaran R = 1 mm, pelat 48 mm", nama_en="Circular hole R = 1 mm, 48 mm plate"),
}

# Kelompok kasus, supaya perintah tidak perlu menyebut satu per satu. Nama
# kelompok boleh dipakai di posisi nama kasus pada kedua runner.
GRUP = {
    "semua": ["lingkaran", "ellipsA", "ellipsB", "unotch", "vnotch",
              "lingkaran6", "ellipsA6", "ellipsB6",
              "lingkaran12", "lingkaran24", "lingkaran48"],
    "besar": ["lingkaran", "ellipsA", "ellipsB", "unotch", "vnotch"],
    "kecil": ["lingkaran6", "ellipsA6", "ellipsB6"],
    "rasio": ["lingkaran6", "lingkaran12", "lingkaran24", "lingkaran48",
              "lingkaran"],
    "aktif": ["lingkaran6", "ellipsA6", "ellipsB6",
              "lingkaran", "ellipsA", "ellipsB"],
}


def nama_analitik(nama):
    """'Kirsch' bila kasus ini lingkaran (a = b), 'Inglis' bila ellips (a != b).

    kt_analitik pada KASUS memakai rumus tunggal K_t = 1 + 2 a / b untuk
    keduanya, karena Kirsch (1898) adalah kasus khusus a = b dari rumus
    Inglis (1913) yang lebih umum. Fungsi ini hanya memilih nama yang benar
    untuk dicetak, tidak mengubah nilai kt_analitik itu sendiri.
    """
    case = KASUS[nama]
    if case.get("kind") != "hole":
        return None
    return "Kirsch" if abs(case["a"] - case["b"]) < 1e-12 else "Inglis"


def perluas(nama):
    """Nama kasus atau nama kelompok menjadi daftar nama kasus."""
    if nama in GRUP:
        return list(GRUP[nama])
    if nama not in KASUS:
        raise SystemExit(f"kasus tidak dikenal: {nama}. Kasus: "
                         f"{', '.join(KASUS)}. Kelompok: {', '.join(GRUP)}.")
    return [nama]

# Size of the near-feature block, in units of the feature size. The stress
# perturbation of a hole decays as (R/r)^2, so at 10 R it is 1 % of the remote
# stress; that is where the graded block is cut and the smooth far field takes
# over.
S1_FACTOR = 10.0


# ----------------------------------------------------------------------
# Geometry description in non-dimensional coordinates
# ----------------------------------------------------------------------
class Geometri:
    """Star-shaped feature plus the three-block decomposition of the square.

    All attributes are non-dimensional, that is divided by L. `phi` is measured
    about the feature centre `cx, cy`.
    """

    def __init__(self, case):
        self.case = case
        self.kind = case["kind"]
        L = case["L"]
        self.L = L
        if self.kind == "hole":
            self.ah = case["a"] / L
            self.bh = case["b"] / L
            self.cx, self.cy = 0.0, 0.0
            self.phi0, self.phi1 = 0.0, 0.5 * math.pi
            self.feat = max(self.ah, self.bh)
            self.apex = np.array([self.ah, 0.0])      # hole crown, on y = 0
        else:
            self.rn = case["rn"] / L
            self.profil = case["profil"]
            self.cx, self.cy = 1.0, 0.0
            self.phi0, self.phi1 = 0.5 * math.pi, math.pi
            self.feat = self.rn
            self.apex = np.array([1.0 - self.rn, 0.0])  # notch root, on y = 0
        self.s1 = min(S1_FACTOR * self.feat, 0.5)

    # -- inner boundary -------------------------------------------------
    def r_in(self, phi):
        """Distance from the feature centre to the feature boundary."""
        if self.kind == "hole":
            c, s = np.cos(phi), np.sin(phi)
            return self.ah * self.bh / np.sqrt((self.bh * c) ** 2 + (self.ah * s) ** 2)
        if self.profil == "U":
            return np.full_like(np.asarray(phi, dtype=float), self.rn)
        # V wall: the straight line through (cx - rn, 0) and (cx, rn), which in
        # local polar coordinates is s (sin phi - cos phi) = rn.
        return self.rn / (np.sin(phi) - np.cos(phi))

    def dr_in(self, phi):
        """d R_in / d phi in closed form, used for the arc-length element.

        A finite difference here is accurate only to about 1e-10, which is four
        orders above the tolerance the area checks hold to, so the derivative is
        differentiated by hand instead.
        """
        c, s = np.cos(phi), np.sin(phi)
        if self.kind == "hole":
            a, b = self.ah, self.bh
            den = ((b * c) ** 2 + (a * s) ** 2) ** 1.5
            return -a * b * (a ** 2 - b ** 2) * s * c / den
        if self.profil == "U":
            return np.zeros_like(np.asarray(phi, dtype=float))
        return -self.rn * (c + s) / (s - c) ** 2

    # -- outer boundary of the near block ------------------------------
    def r_out_near(self, phi):
        """Distance from the centre to the local box of half-size s1."""
        c, s = np.abs(np.cos(phi)), np.abs(np.sin(phi))
        return self.s1 / np.maximum(c, s)

    def to_global(self, r, phi):
        return self.cx + r * np.cos(phi), self.cy + r * np.sin(phi)

    # -- exact areas and first moments ----------------------------------
    def area_feature(self):
        if self.kind == "hole":
            return 0.25 * math.pi * self.ah * self.bh
        if self.profil == "U":
            return 0.25 * math.pi * self.rn ** 2
        return 0.5 * self.rn ** 2

    def moments_exact(self):
        """(area, int x dA, int y dA) of the domain, in closed form."""
        A_sq, Mx_sq, My_sq = 1.0, 0.5, 0.5
        if self.kind == "hole":
            a, b = self.ah, self.bh
            A_f = 0.25 * math.pi * a * b
            Mx_f = a * a * b / 3.0
            My_f = a * b * b / 3.0
        elif self.profil == "U":
            r = self.rn
            A_f = 0.25 * math.pi * r ** 2
            Mx_f = A_f * self.cx - r ** 3 / 3.0
            My_f = r ** 3 / 3.0
        else:
            r = self.rn
            A_f = 0.5 * r ** 2
            Mx_f = A_f * (self.cx - r / 3.0)
            My_f = A_f * (r / 3.0)
        return A_sq - A_f, Mx_sq - Mx_f, My_sq - My_f

    # -- rectangles covering the rest of the square ---------------------
    def rectangles(self):
        """Two rectangles whose union with the near block is the whole domain."""
        s = self.s1
        if self.kind == "hole":
            return [((s, 1.0), (0.0, 1.0)), ((0.0, s), (s, 1.0))]
        return [((0.0, 1.0 - s), (0.0, 1.0)), ((1.0 - s, 1.0), (s, 1.0))]


# ----------------------------------------------------------------------
# Quadrature
# ----------------------------------------------------------------------
def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _near_block(g, n_rho, n_theta, rho_power):
    """Graded transfinite polar rule between the feature and the local box.

    The angular range is split at the box corner so that `r_out_near` is smooth
    on each sub-range, which is what makes the Gauss rule exact in phi.
    """
    t, w_t = _gl(0.0, 1.0, n_rho)
    rho = t ** rho_power
    drho = rho_power * t ** (rho_power - 1.0)
    phi_mid = 0.5 * (g.phi0 + g.phi1)
    xs, ws = [], []
    for p0, p1 in ((g.phi0, phi_mid), (phi_mid, g.phi1)):
        ph, w_ph = _gl(p0, p1, n_theta)
        PH, RHO = np.meshgrid(ph, rho, indexing="ij")
        WPH, WT = np.meshgrid(w_ph, w_t, indexing="ij")
        _, DRHO = np.meshgrid(ph, drho, indexing="ij")
        Rin = g.r_in(PH)
        Rout = g.r_out_near(PH)
        r = (1.0 - RHO) * Rin + RHO * Rout
        jac = r * (Rout - Rin) * DRHO
        x, y = g.to_global(r, PH)
        xs.append(np.column_stack([x.ravel(), y.ravel()]))
        ws.append((jac * WPH * WT).ravel())
    return np.vstack(xs), np.concatenate(ws)


def _rect_block(xr, yr, nx, ny):
    x, wx = _gl(xr[0], xr[1], nx)
    y, wy = _gl(yr[0], yr[1], ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    WX, WY = np.meshgrid(wx, wy, indexing="ij")
    return (np.column_stack([X.ravel(), Y.ravel()]), (WX * WY).ravel())


def domain_points(case, n_rho=48, n_theta=48, n_far=24, rho_power=2.0):
    """Composite domain rule: near block plus two rectangles."""
    g = Geometri(case)
    xs, ws = [], []
    x, w = _near_block(g, n_rho, n_theta, rho_power)
    xs.append(x)
    ws.append(w)
    for xr, yr in g.rectangles():
        x, w = _rect_block(xr, yr, n_far, n_far)
        xs.append(x)
        ws.append(w)
    return g, np.vstack(xs), np.concatenate(ws)


def boundary_points(g, n_edge=240):
    """Loaded edge, feature boundary, and the free and symmetry edges."""
    out = {}
    xt, wt = _gl(0.0, 1.0, n_edge)
    out["xy_top"] = np.column_stack([xt, np.ones_like(xt)])
    out["w_top"] = wt

    # feature boundary, with outward normal of the SOLID (pointing into the
    # removed region) and the arc-length element of the star-shaped curve
    ph, wph = _gl(g.phi0, g.phi1, n_edge)
    R = g.r_in(ph)
    dR = g.dr_in(ph)
    x, y = g.to_global(R, ph)
    # tangent (dx/dphi, dy/dphi) = (dR cos - R sin, dR sin + R cos)
    tx = dR * np.cos(ph) - R * np.sin(ph)
    ty = dR * np.sin(ph) + R * np.cos(ph)
    tn = np.hypot(tx, ty)
    # normal pointing towards the feature centre, i.e. out of the solid
    nx, ny = -np.cos(ph), -np.sin(ph)
    if g.kind == "hole":
        # exact outward normal of the ellipse, not of the radial direction
        nx = -(x / g.ah ** 2)
        ny = -(y / g.bh ** 2)
        nn = np.hypot(nx, ny)
        nx, ny = nx / nn, ny / nn
    out["xy_hole"] = np.column_stack([x, y])
    out["n_hole"] = np.column_stack([nx, ny])
    out["w_hole"] = wph * tn

    if g.kind == "hole":
        yl, wl = _gl(g.bh, 1.0, n_edge)
        xb, wb = _gl(g.ah, 1.0, n_edge)
        yr, wr = _gl(0.0, 1.0, n_edge)
        out["xy_right"] = np.column_stack([np.ones_like(yr), yr])
        out["w_right"] = wr
    else:
        yl, wl = _gl(0.0, 1.0, n_edge)
        xb, wb = _gl(0.0, 1.0 - g.rn, n_edge)
        yr, wr = _gl(g.rn if g.profil == "U" else g.rn, 1.0, n_edge)
        out["xy_right"] = np.column_stack([np.ones_like(yr), yr])
        out["w_right"] = wr
    out["xy_left"] = np.column_stack([np.zeros_like(yl), yl])
    out["w_left"] = wl
    out["xy_bot"] = np.column_stack([xb, np.zeros_like(xb)])
    out["w_bot"] = wb
    return out


def probe_points(g, n_arc=241):
    """Points at which the pointwise stress quantities are read.

    `xy_arc` samples the feature boundary, used for the peak stress of the hole
    and U-notch cases. `xy_probe` is the single ligament point at the stated
    distance from the apex, which is the primary quantity for the V-notch and is
    reported for every case so that the five are comparable.
    """
    ph = np.linspace(g.phi0, g.phi1, n_arc)
    R = g.r_in(ph)
    x, y = g.to_global(R, ph)
    d = g.case["probe_d"] / g.L
    if g.kind == "hole":
        xy_probe = np.array([[g.apex[0] + d, 0.0]])
    else:
        xy_probe = np.array([[g.apex[0] - d, 0.0]])
    return np.column_stack([x, y]), xy_probe


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------
def periksa_kuadratur(case, n_rho=48, n_theta=48, n_far=24, rho_power=2.0):
    """Composite rule against the closed-form area and first moments."""
    g, xy, w = domain_points(case, n_rho, n_theta, n_far, rho_power)
    A, Mx, My = w.sum(), (w * xy[:, 0]).sum(), (w * xy[:, 1]).sum()
    Ae, Mxe, Mye = g.moments_exact()
    return dict(n=len(w), area=A, area_exact=Ae, e_area=abs(A - Ae) / Ae,
                mx=Mx, mx_exact=Mxe, e_mx=abs(Mx - Mxe) / abs(Mxe),
                my=My, my_exact=Mye, e_my=abs(My - Mye) / abs(Mye))


def periksa_batas(case, n_edge=240):
    """Feature arc length against its closed form, where one exists."""
    g = Geometri(case)
    b = boundary_points(g, n_edge)
    Lm = b["w_hole"].sum()
    if g.kind == "hole" and abs(g.ah - g.bh) < 1e-14:
        exact = 0.5 * math.pi * g.ah
    elif g.kind == "notch" and g.profil == "U":
        exact = 0.5 * math.pi * g.rn
    elif g.kind == "notch":
        exact = math.sqrt(2.0) * g.rn
    else:
        exact = None          # ellipse perimeter has no elementary closed form
    return dict(panjang=Lm, exact=exact,
                e=None if exact is None else abs(Lm - exact) / exact,
                w_top=b["w_top"].sum())


def selftest(verbose=True):
    """Every case, coarse and fine rule. Returns True when all checks pass."""
    ok = True
    for nama, case in KASUS.items():
        for tag, (nr, nt, nf) in (("kasar", (32, 32, 16)), ("halus", (64, 64, 32))):
            d = periksa_kuadratur(case, nr, nt, nf)
            good = d["e_area"] < 1e-13 and d["e_mx"] < 1e-13 and d["e_my"] < 1e-12
            ok &= good
            if verbose:
                print(f"  {nama:10s} {tag:5s} n={d['n']:6d}  "
                      f"e_luas={d['e_area']:.2e}  e_mx={d['e_mx']:.2e}  "
                      f"e_my={d['e_my']:.2e}  {'OK' if good else 'GAGAL'}")
        b = periksa_batas(case)
        good = (b["e"] is None or b["e"] < 1e-10) and abs(b["w_top"] - 1.0) < 1e-14
        ok &= good
        if verbose:
            e = "n/a" if b["e"] is None else f"{b['e']:.2e}"
            print(f"  {nama:10s} batas  panjang_fitur={b['panjang']:.10f}  "
                  f"e={e}  int_top={b['w_top']:.15f}  {'OK' if good else 'GAGAL'}")
    if verbose:
        print("\nSELFTEST GEOMETRI:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    selftest()


# ----------------------------------------------------------------------
# Jaringan untuk geometri berskala besar
# ----------------------------------------------------------------------
# Pada pelat 180 mm dengan fitur 1 mm, ansatz baku studi ablasi gagal. Ini bukan
# dugaan: dengan u = x N_u, v = y N_v pada kasus lingkaran, pelatihan berhenti
# tepat pada medan seragam, Pi = -0.500012120 yang sama persis dengan energi
# medan uniaksial eksak, dan SCF = 1.0007. Sebabnya dapat dihitung: luas lubang
# adalah 2.42e-05 dari luas domain, sehingga lubang hanya mengubah Pi pada orde
# 1e-4 relatif. Sinyalnya jauh di atas presisi float64, jadi objektifnya tidak
# salah; yang gagal adalah representasi. Fitur selebar 1/180 domain berada di
# luar jangkauan MLP tanh yang inputnya dipetakan ke [-1, 1], yang merupakan
# bias spektral baku jaringan tersebut.
#
# Dua perubahan memperbaikinya, dan keduanya diuji terpisah pada kasus lingkaran
# dengan anggaran pendek yang sama:
#
#   baku       u = x N_u,            v = y N_v                    SCF = 1.0007
#   offset     u = x (N_u - nu),     v = y (1 + N_v)               SCF = 1.0010
#   skala      offset + input tanh(X/s1), tanh(Y/s1)               SCF = 1.06
#   log        offset + input log-radial dan sudut ganda           SCF = 3.09
#
# Tiga yang pertama gagal. Offset medan jauh saja tidak cukup, dan input tanh
# berskala blok dekat juga tidak: pada anggaran produksi penuh, 4000 + 12000,
# kasus lingkaran berhenti di Pi = -0.500012102 dengan SCF 1.0048 dan
# e_syy = 50.07 %, yaitu persis medan seragam. Menambah iterasi memperburuknya,
# bukan memperbaikinya, karena medan seragam adalah cekungan yang dalam dan
# datar pada parameterisasi itu. Jadi yang harus diubah adalah koordinatnya,
# bukan anggarannya.
#
# Peta log-radial memakai jarak dari batas fitur dalam satuan logaritmik,
#
#     xi   = log(rho / R_in(phi)) / log(1 / fitur),   rho jarak dari pusat fitur
#     sudut: cos(2 phi), sin(2 phi)
#
# dan itu sepadan dengan fisikanya: medan Kirsch adalah fungsi dari log r dan
# cos 2 theta, sehingga kedua koordinat ini membuat gangguan lubang menempati
# rentang orde satu pada input jaringan, bukan rentang 1/180. Pembagian oleh
# R_in(phi) membuat xi = 0 tepat di batas fitur untuk kelima geometri, termasuk
# kedua ellips yang jari-jarinya bergantung sudut.
#
# Pada anggaran pendek 1200 + 2000, dua seed memberi SCF 3.0864 dan 3.1210
# terhadap referensi FEM 3.0000, dengan energi 2.2e-05 dan 2.4e-05 di bawah
# medan seragam, yaitu 38 kali lebih dalam daripada peta tanh.
#
# Skala input yang lebih halus dari fitur berbahaya. Varian tiga skala
# (1, 3, 10) x fitur menghasilkan Pi = -2.61, lima kali di bawah minimum sejati,
# dengan SCF 29.5: energi diskret menjadi tidak terbatas di bawah karena basis
# berfrekuensi tinggi beraliasing terhadap aturan kuadratur tetap. Ini mode
# kegagalan yang sama dengan SIREN pada sumbu aktivasi studi ablasi. Karena itu
# celah kuadratur tetap wajib diperiksa pada setiap run.

def _torch():
    import torch
    return torch


class JaringanGeometri:
    """Pabrik jaringan; kelasnya dibuat saat dipanggil supaya torch opsional."""

    @staticmethod
    def buat(g, n_layers=5, n_neurons=64, seed=0, ansatz="skala", act="tanh"):
        torch = _torch()

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ansatz = ansatz
                self.cx, self.cy, self.s1 = g.cx, g.cy, g.s1
                n_in = {"log": 5, "skala": 4}.get(ansatz, 2)
                gen = torch.Generator().manual_seed(seed)
                dims = [n_in] + [n_neurons] * n_layers + [2]
                lins = []
                for i in range(len(dims) - 1):
                    lin = torch.nn.Linear(dims[i], dims[i + 1]).double()
                    bd = math.sqrt(6.0 / (dims[i] + dims[i + 1]))
                    with torch.no_grad():
                        lin.weight.uniform_(-bd, bd, generator=gen)
                        lin.bias.zero_()
                    lins.append(lin)
                self.lin = torch.nn.ModuleList(lins)
                self.act = act

            def _f(self, h):
                return torch.tanh(h) if self.act == "tanh" else torch.nn.functional.gelu(h)

            def _r_in(self, phi):
                """Jari-jari batas fitur pada sudut phi, dalam torch."""
                c, s = torch.cos(phi), torch.sin(phi)
                if g.kind == "hole":
                    a_, b_ = g.ah, g.bh
                    return a_ * b_ / torch.sqrt((b_ * c) ** 2 + (a_ * s) ** 2)
                if g.profil == "U":
                    return torch.full_like(phi, g.rn)
                return g.rn / (s - c)

            def forward(self, xy):
                x, y = xy[:, 0:1], xy[:, 1:2]
                feats = [2.0 * x - 1.0, 2.0 * y - 1.0]
                if self.ansatz == "skala":
                    feats += [torch.tanh((x - self.cx) / self.s1),
                              torch.tanh((y - self.cy) / self.s1)]
                elif self.ansatz == "log":
                    X, Y = x - self.cx, y - self.cy
                    rho = torch.sqrt(X * X + Y * Y).clamp_min(1e-14)
                    phi = torch.atan2(Y, X)
                    # Tidak ada clamp_min(0.0) di sini, dan itu disengaja.
                    #
                    # Versi sebelumnya menulis
                    #     xi = log(rho / R_in(phi)).clamp_min(0.0) / log(1 / a)
                    # sebagai penjaga terhadap titik di dalam fitur. Penjaga itu
                    # tidak pernah terpakai, karena tidak ada satu pun titik
                    # kuadratur yang berada di dalam fitur, tetapi ia memasang
                    # patahan tepat di rho = R_in, yaitu tepat di batas fitur.
                    # Nilai maju tidak terpengaruh, karena untuk rho >= R_in
                    # clamp adalah identitas. Yang rusak adalah turunannya, dan
                    # tegangan justru turunan. Akibatnya setiap besaran yang
                    # diukur TEPAT di batas fitur menjadi tidak sah pada ansatz
                    # log: SCF dari busur, lokasi puncaknya, dan traksi fitur.
                    #
                    # Besarnya terukur, bukan dugaan. Pada lingkaran6 seed 0,
                    # jaringan yang sama memberi SCF 4.0031 dengan puncak 63
                    # derajat dari mahkota dan traksi rms 2.715 sigma_0 ketika
                    # clamp ada, lalu SCF 3.2421 dengan puncak di mahkota dan
                    # traksi rms 1.008e-2 ketika clamp dibuang. Referensi FEM
                    # 3.2541. Medannya sendiri tidak berubah: pada r = 1.002 mm,
                    # yaitu 2 mikron dari batas, selisih kedua evaluasi sudah di
                    # bawah 0.3 MPa.
                    #
                    # Karena nilai maju tidak berubah, bobot yang sudah dilatih
                    # tetap sah. Yang perlu dilakukan pada hasil lama hanyalah
                    # mengevaluasi ulang, bukan melatih ulang.
                    xi = (torch.log(rho / self._r_in(phi))
                          / math.log(1.0 / g.feat))
                    feats += [2.0 * xi - 1.0, torch.cos(2.0 * phi),
                              torch.sin(2.0 * phi)]
                h = torch.cat(feats, 1)
                for lin in self.lin[:-1]:
                    h = self._f(lin(h))
                o = self.lin[-1](h)
                if self.ansatz == "baku":
                    return torch.cat([x * o[:, 0:1], y * o[:, 1:2]], 1)
                return torch.cat([x * (o[:, 0:1] - NU_MAT), y * (1.0 + o[:, 1:2])], 1)

        return Net()


NU_MAT = MAT["nu"]
