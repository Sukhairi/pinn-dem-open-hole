"""Menghitung ulang besaran turunan pada hasil yang sudah ada, tanpa melatih ulang.

Diperlukan karena perbaikan pada peta input log-radial di `geom_model.py`.
Versi sebelumnya membungkus xi dengan clamp_min(0.0), yang memasang patahan
tepat di batas fitur. Nilai maju tidak terpengaruh, jadi bobot yang tersimpan
tetap sah, tetapi turunannya rusak tepat di sana. Akibatnya besaran berikut
pada berkas json lama tidak sah untuk run ansatz log:

    scf_busur, scf_busur_x, scf_busur_y, syy_apeks, trac_fitur_rms,
    dan sumbangan node batas terhadap e_sxx, e_syy, e_sxy

Besaran yang tidak terpengaruh dan karena itu tidak disentuh: Pi_final,
Pi_halus, Pi_selisih, final_loss, iters, wall_time, n_params dan seluruh
metadata. Berkas yang lama disimpan dengan akhiran `.lama` sebelum ditimpa,
supaya angka sebelum perbaikan tetap dapat ditelusuri.

Biayanya satu forward pass per hasil. Tidak ada pelatihan.

    python evaluasi_ulang.py <kasus|kelompok>
"""

import argparse
import glob
import json
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G            # noqa: E402
import jalankan_geometri as J     # noqa: E402

BERUBAH = ("scf_busur", "scf_busur_x", "scf_busur_y", "syy_probe", "probe_x",
           "syy_apeks", "trac_fitur_rms", "e_ux", "e_uy", "e_sxx", "e_syy",
           "e_sxy", "scf_fem")


def satu(p_json):
    rec = json.load(open(p_json))
    nama = rec["kasus"]
    p_pt = p_json[:-5] + ".pt"
    if not os.path.exists(p_pt):
        print(f"  {os.path.basename(p_json)}: bobot tidak ada, dilewati")
        return False
    m = rec["model"]
    case, g, q = J.siapkan(nama, dict(rec["quad"]))
    net = G.JaringanGeometri.buat(g, m["layers"], m["neurons"],
                                  seed=rec["seed"], ansatz=m.get("ansatz", "log"),
                                  act=m["act"])
    net.load_state_dict(torch.load(p_pt, map_location="cpu"))
    net.eval()
    baru = dict(J.besaran_titik(net, g))
    baru["trac_fitur_rms"] = J.traksi_fitur(net, q)
    ref = J.muat_referensi(nama)
    if ref is not None:
        baru.update(J.error_terhadap_fem(net, ref, case))
    lama = {k: rec.get(k) for k in BERUBAH if k in rec}
    shutil.copy(p_json, p_json + ".lama")
    rec.update(baru)
    rec["dievaluasi_ulang"] = True
    json.dump(rec, open(p_json, "w"), indent=1)
    nm = os.path.basename(p_json)
    ds = ", ".join(f"{k}: {lama[k]:.4f} -> {baru[k]:.4f}"
                   for k in ("scf_busur", "trac_fitur_rms", "e_syy")
                   if k in lama and k in baru and lama[k] is not None)
    print(f"  {nm}\n      {ds}")
    return True


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kasus")
    args = ap.parse_args()
    n = 0
    for nama in G.perluas(args.kasus):
        berkas = sorted(glob.glob(os.path.join(J.OUT, nama, "*.json")))
        if not berkas:
            continue
        print(f"\n=== {nama} ===")
        for p in berkas:
            n += satu(p)
    print(f"\n{n} berkas dievaluasi ulang. Versi sebelumnya disimpan "
          f"dengan akhiran .lama")
    return 0


if __name__ == "__main__":
    sys.exit(main())
