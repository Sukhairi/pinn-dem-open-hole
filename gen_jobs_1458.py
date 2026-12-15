"""Salinan grid kapasitas Stage 1 PINN pada n_int = 1458, bukan 1500.

Ini menutup ancaman di Section 10.1: grid kapasitas strong-form memakai 1500
titik interior, sedangkan DEM dan VPINN memakai preset "matched" 1458, jadi
grid kapasitas tidak sepenuhnya sebanding titik demi titik. Berkas ini TIDAK
mengubah `gen_jobs.py` atau `jobs_stage1.json` yang sudah ada, supaya rekaman
75 run Stage 1 yang asli tetap utuh dan bisa dirujuk seperti sebelumnya.

Job id diberi akhiran `_1458` sehingga berjalan berdampingan dengan hasil lama
di `results/runs/`, tidak menimpanya.

Pemakaian:

    python gen_jobs_1458.py
    bash drive.sh jobs_stage1_1458.json 2
"""

import json

from gen_jobs import stage1

if __name__ == "__main__":
    jobs = stage1()
    jobs_1458 = {}
    for jid, job in jobs.items():
        job2 = dict(job)
        job2["n_int"] = 1458
        jobs_1458[f"{jid}_1458"] = job2
    out = "jobs_stage1_1458.json"
    json.dump(jobs_1458, open(out, "w"), indent=1)
    print(out, len(jobs_1458), "jobs")
    print(" ".join(jobs_1458.keys()))
