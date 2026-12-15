"""Biaxial 2:1 load case (fuselage pressurization) for the JoAAA revision, reviewer comment M3 / Q10.

The circular hole of the benchmark (R = 1 mm, L = 6 mm, square quarter plate) is loaded by sigma_yy = sigma_0 on
the top edge AND sigma_xx = sigma_0 / 2 on the right edge, the 2:1 hoop-to-longitudinal ratio of a pressurized
fuselage skin (hoop along y). Infinite-plate Kirsch value at the crown (R, 0): K_t = 3 - 0.5 = 2.5; at the top of
the hole (0, R) the hoop stress is 3 * 0.5 - 1 = +0.5 sigma_0.

Nothing in the existing files changes behaviour for the existing cases:
  * referensi_fem.py gets one optional right-edge traction term, used only when a case carries `sx_rasio`;
  * the energy form uses the unchanged dem_model.Objective plus the right-edge work term, added here by a
    subclass that is installed only inside this script;
  * the strong form uses the unchanged pinn_plate_hole / tune_pinn code; only the right-edge traction target of
    the boundary loss changes from (0, 0) to (sx, 0), again only inside this script.

Commands (run from the Geometri folder, environment with dolfinx for `ref`/`konvergensi`, torch for the rest):
    python biaksial.py ref biaksial180        FEM reference of a 180 mm plate, for the Kirsch check
    python biaksial.py ref biaksial6          FEM reference of the benchmark plate (writes referensi/biaksial6.npz)
    python biaksial.py konvergensi biaksial6  three mesh levels, K_t must flatten
    python biaksial.py cek                    K_t and the hoop stress at (0, R) against Kirsch; must say PASS
    python biaksial.py run biaksial6 --seeds 0 --cepat      DEM smoke test (short budget, tag _cepat)
    python biaksial.py run biaksial6 --seeds 0-4            DEM, transfer configuration, as the ellipse runs
    python biaksial.py pinn --seeds 0-4                     PINN, tuned production setting (GELU, w = 10)
    python biaksial.py ringkas                              per-seed table, also written to biaksial_ringkas.csv
Results: hasil_geometri/biaksial6/
"""
import argparse, csv, glob, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import geom_model as G  # noqa: E402

SX = 0.5  # sigma_xx / sigma_0 on the right edge
for nama, L in (("biaksial6", 6.0), ("biaksial180", 180.0)):
    G.KASUS[nama] = dict(kind="hole", a=1.0, b=1.0, L=L, probe_d=0.1, kt_analitik=3.0 - SX, sx_rasio=SX,
                         nama=f"Lubang lingkaran biaksial 2:1, pelat {L:g} mm",
                         nama_en=f"Circular hole, biaxial 2:1 tension, {L:g} mm plate")
KT_KIRSCH = 3.0 - SX
HOOP_TOP_KIRSCH = 3.0 * SX - 1.0


def _rel(a, b):
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb)


def _ref_path(nama):
    return os.path.join(HERE, "referensi", f"{nama}.npz")


def _crown_fem(ref, nama):
    """FEM sigma_yy / sigma_0 at the node nearest the crown (R, 0), and sigma_xx / sigma_0 nearest (0, R)."""
    a = G.KASUS[nama]["a"]; s0 = G.MAT["sigma0"]
    xy = ref["nodes"]
    i = int(np.argmin(np.hypot(xy[:, 0] - a, xy[:, 1])))
    j = int(np.argmin(np.hypot(xy[:, 0], xy[:, 1] - a)))
    return float(ref["syy_fem"][i] / s0), float(ref["sxx_fem"][j] / s0)


# ---------------------------------------------------------------- FEM
def cmd_ref(args):
    import referensi_fem as RF
    h = RF.selesaikan(args.kasus)
    kt, hoop = _crown_fem(h, args.kasus)
    print(f"  {args.kasus}: K_t(crown) = {kt:.4f}, hoop at (0, R) = {hoop:+.4f}  "
          f"(Kirsch, infinite plate: {KT_KIRSCH:.2f} and {HOOP_TOP_KIRSCH:+.2f})")


def cmd_konvergensi(args):
    import referensi_fem as RF
    RF.perintah_konvergensi(args.kasus)


def cmd_cek(args):
    ok = True
    for nama, tol in (("biaksial180", 0.01), ("biaksial6", None)):
        p = _ref_path(nama)
        if not os.path.exists(p):
            print(f"  {nama}: reference missing, run `python biaksial.py ref {nama}` first"); ok = False; continue
        kt, hoop = _crown_fem(np.load(p), nama)
        line = f"  {nama:12s} K_t = {kt:.4f}  hoop(0,R) = {hoop:+.4f}"
        if tol is not None:
            good = abs(kt - KT_KIRSCH) / KT_KIRSCH < tol and abs(hoop - HOOP_TOP_KIRSCH) < 0.02
            line += f"  vs Kirsch {KT_KIRSCH:.2f} / {HOOP_TOP_KIRSCH:+.2f}  {'OK' if good else 'FAIL'}"
            ok &= good
        else:
            line += "  (finite plate L/a = 6: reference for the runs, not compared with 2.5)"
        print(line)
    print("CEK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- energy form (DEM)
def _install_dem():
    import torch
    import jalankan_geometri as J
    D = J.D

    class ObjektifBiaksial(D.Objective):
        """Unchanged energy plus the work of the right-edge traction sx * u on x = 1."""
        def energy(self, net):
            Pi, U, W = super().energy(net)
            t = float(self.q.get("t_right", 0.0))
            if t and "xy_right" in self.q:
                u_r = net(self.q["xy_right"])[:, 0:1]
                W_r = t * torch.sum(u_r * self.q["w_right"])
                return Pi - W_r, U, W + W_r
            return Pi, U, W

    siapkan_asli = J.siapkan

    def siapkan(nama, quad=None):
        case, g, q = siapkan_asli(nama, quad)
        q["t_right"] = case.get("sx_rasio", 0.0)
        return case, g, q

    def celah_kuadratur(net, case, quad):
        g, xy, w = G.domain_points(case, 3 * quad["n_rho"], 3 * quad["n_theta"], 3 * quad["n_far"], quad["rho_power"])
        b = G.boundary_points(g, 3 * quad["n_edge"])
        qf = dict(xy_dom=J._t(xy, True), w_dom=J._t(w).unsqueeze(1),
                  xy_top=J._t(b["xy_top"], True), w_top=J._t(b["w_top"]).unsqueeze(1),
                  xy_right=J._t(b["xy_right"], True), w_right=J._t(b["w_right"]).unsqueeze(1),
                  t_right=case.get("sx_rasio", 0.0))
        Pi, _, _ = ObjektifBiaksial(qf).energy(net)
        return float(Pi.detach())

    D.Objective = ObjektifBiaksial
    J.siapkan = siapkan
    J.celah_kuadratur = celah_kuadratur
    return J


def cmd_run(args):
    J = _install_dem()
    model = dict(J.MODEL_CEPAT if args.cepat else J.MODEL, ansatz="log")
    model["tag"] = "_cepat" if args.cepat else ""
    for s in J._seeds(args.seeds):
        J.satu_run(args.kasus, s, J.QUAD, model, force=args.force)


# ---------------------------------------------------------------- strong form (PINN)
def cmd_pinn(args):
    import torch
    sys.path.insert(0, ROOT)
    import pinn_plate_hole as P
    import tune_pinn as T

    class LossBiaksial(P.LossFn):
        """pinn_plate_hole.LossFn with the right-edge target sigma_xx = sx instead of 0 (all else unchanged)."""
        def __call__(self, net, detail=False):
            r1, r2 = P.pde_residual(net, self.xy_i)
            l_pde = torch.mean(r1 ** 2) + torch.mean(r2 ** 2)
            total = P.W_PDE * l_pde
            parts = {"pde": float(l_pde)} if detail else {}
            uh, vh, sxx, syy, sxy = P.stresses(net, self.xy_b)
            sl = self.slices
            l_dir = torch.mean(uh[sl["left"]] ** 2) + torch.mean(vh[sl["bottom"]] ** 2)
            l_sym = torch.mean(sxy[sl["left"]] ** 2) + torch.mean(sxy[sl["bottom"]] ** 2)
            h = sl["hole"]
            nx, ny = self.nrm_h[:, 0:1], self.nrm_h[:, 1:2]
            tx = sxx[h] * nx + sxy[h] * ny
            ty = sxy[h] * nx + syy[h] * ny
            l_hole = torch.mean(tx ** 2) + torch.mean(ty ** 2)
            r = sl["right"]
            l_right = torch.mean((sxx[r] - SX) ** 2) + torch.mean(sxy[r] ** 2)
            t = sl["top"]
            l_top = torch.mean((syy[t] - 1.0) ** 2) + torch.mean(sxy[t] ** 2)
            l_neu = l_sym + l_hole + l_right + l_top
            total = total + P.W_DIR * l_dir + P.W_NEU * l_neu
            if detail:
                parts.update(dir=float(l_dir), neu=float(l_neu), hole=float(l_hole), top=float(l_top),
                             sym=float(l_sym), right=float(l_right))
            return total, parts

    nama = "biaksial6"
    ref = np.load(_ref_path(nama))
    kt_fem, _ = _crown_fem(ref, nama)
    job = json.load(open(os.path.join(ROOT, "jobs_tune_prod.json")))["t2_gelu_seed0"]
    out_dir = os.path.join(HERE, "hasil_geometri", nama); os.makedirs(out_dir, exist_ok=True)
    for s in J_seeds(args.seeds):
        out = os.path.join(out_dir, f"{nama}_pinn_gelu_seed{s}.json")
        if os.path.exists(out) and not args.force:
            print(f"[lewat] {out}"); continue
        pts = P.make_points(job["n_int"], job["n_bnd"], seed=job["pt_seed"], scheme=job["scheme"])
        P.W_PDE = 1.0; T.set_w(job["w"])
        loss_fn = LossBiaksial(pts, job["loss"])
        net = T.ActMLP(job["layers"], job["neurons"], seed=s, act=job["act"])
        t0 = time.time()
        tr = P.train(net, loss_fn, optimizer=job["optimizer"], adam_iters=job["adam_iters"],
                     lbfgs_iters=job["lbfgs_iters"], lr=job["lr"], patience=job["patience"],
                     log_every=job["log_every"], max_seconds=job["max_seconds"])
        wall = time.time() - t0
        p = P.predict(net, ref["nodes"])
        a = G.KASUS[nama]["a"]
        crown = P.predict(net, np.array([[a, 0.0]]))[0]
        arc_t = np.linspace(0, np.pi / 2, 241)
        arc = P.predict(net, np.column_stack([a * np.cos(arc_t), a * np.sin(arc_t)]))
        tx = -(arc[:, 2] * np.cos(arc_t) + arc[:, 4] * np.sin(arc_t)) / G.MAT["sigma0"]
        ty = -(arc[:, 4] * np.cos(arc_t) + arc[:, 3] * np.sin(arc_t)) / G.MAT["sigma0"]
        s0 = G.MAT["sigma0"]
        rec = dict(kasus=nama, model="pinn_gelu", seed=s, job=job, final_loss=tr["final_loss"], iters=tr["iters"],
                   loss_parts=tr["parts"], wall_time=wall,
                   scf_crown=float(crown[3] / s0), scf_busur=float(arc[:, 3].max() / s0),
                   trac_fitur_rms=float(np.sqrt(np.mean(tx ** 2 + ty ** 2))),
                   e_ux=_rel(p[:, 0], ref["ux_fem"]), e_uy=_rel(p[:, 1], ref["uy_fem"]),
                   e_sxx=_rel(p[:, 2], ref["sxx_fem"]), e_syy=_rel(p[:, 3], ref["syy_fem"]),
                   e_sxy=_rel(p[:, 4], ref["sxy_fem"]), scf_fem_crown=kt_fem)
        json.dump(rec, open(out, "w"), indent=1)
        torch.save(net.state_dict(), out.replace(".json", ".pt"))
        print(f"[selesai] PINN seed{s}  K_t={rec['scf_crown']:.4f} (FEM {kt_fem:.4f})  "
              f"e_syy={100 * rec['e_syy']:.4f}%  e_ux={100 * rec['e_ux']:.4f}%  {wall:.0f}s", flush=True)
        T.set_w(10.0); P.W_PDE = 1.0


def J_seeds(spec):
    if "-" in spec:
        a, b = spec.split("-"); return list(range(int(a), int(b) + 1))
    return [int(v) for v in spec.split(",")]


# ---------------------------------------------------------------- summary
def cmd_ringkas(args):
    nama = "biaksial6"
    ref = np.load(_ref_path(nama))
    kt_fem, _ = _crown_fem(ref, nama)
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "hasil_geometri", nama, "*.json"))):
        r = json.load(open(f))
        model = r.get("model") if isinstance(r.get("model"), str) else ("dem_cepat" if "_cepat" in f else "dem")
        kt = r.get("scf_crown", r.get("scf_busur"))
        rows.append(dict(model=model, seed=r["seed"], Kt=kt, Kt_fem=kt_fem, dK_pct=100 * abs(kt - kt_fem) / kt_fem,
                         e_syy_pct=100 * r["e_syy"], e_ux_pct=100 * r["e_ux"],
                         gap_rel=(abs(r["Pi_selisih"] / r["Pi_final"]) if "Pi_selisih" in r else ""),
                         trac_rms=r.get("trac_fitur_rms", ""), wall_s=r["wall_time"]))
    out = os.path.join(HERE, "biaksial_ringkas.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"FEM K_t(crown) = {kt_fem:.4f}   (Kirsch, infinite plate: {KT_KIRSCH:.2f})")
    for r in rows:
        print(f"  {r['model']:10s} seed{r['seed']}  K_t={r['Kt']:.4f}  dK={r['dK_pct']:.3f}%  "
              f"e_syy={r['e_syy_pct']:.3f}%  e_ux={r['e_ux_pct']:.3f}%  {r['wall_s']:.0f}s")
    print(f"written: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("ref", "konvergensi"):
        s = sub.add_parser(c); s.add_argument("kasus", choices=["biaksial6", "biaksial180"])
    sub.add_parser("cek")
    s = sub.add_parser("run"); s.add_argument("kasus", choices=["biaksial6"])
    s.add_argument("--seeds", default="0-4"); s.add_argument("--cepat", action="store_true")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("pinn"); s.add_argument("--seeds", default="0-4"); s.add_argument("--force", action="store_true")
    sub.add_parser("ringkas")
    a = ap.parse_args()
    return {"ref": cmd_ref, "konvergensi": cmd_konvergensi, "cek": cmd_cek, "run": cmd_run,
            "pinn": cmd_pinn, "ringkas": cmd_ringkas}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
