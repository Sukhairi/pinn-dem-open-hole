"""Reference-free acceptance checks: quadrature gap versus hole-traction rms (review comment M8/Q7).

For every run in ../review_data/gap_all_v2.csv that also stored the rms of the normalised traction
sigma_hat . n on the hole boundary (key trac_fitur_rms; the 69 transfer runs), report how both
signals separate healthy runs (e_syy < 1 %) from failures. Writes ../review_data/traction_vs_gap.json.
Run from this folder:  python traction_vs_gap.py
"""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
rows = list(csv.DictReader(open(os.path.join(HERE, "..", "review_data", "gap_all_v2.csv"))))
recs = []
for r in rows:
    d = json.load(open(os.path.join(ROOT, r["file"])))
    t = d.get("trac_fitur_rms", d.get("trac_hole_rms"))
    if t is None:
        continue
    recs.append(dict(case=r["case"], e_syy_pct=100 * float(r["e_syy"]),
                     gap_norm=abs(float(r["gap"])) / abs(float(r["Pi"])), trac_rms=float(t)))
good = [x for x in recs if x["e_syy_pct"] < 1]
fail = [x for x in recs if x["e_syy_pct"] >= 1]
large = [x for x in fail if x["case"] in ("lingkaran", "ellipsA", "ellipsB")]      # L/a = 180
missed_by_gap = [x for x in fail if x["gap_norm"] < 1e-6]
thr = max(x["trac_rms"] for x in good)
out = dict(n_runs=len(recs), n_good=len(good), n_fail=len(fail),
           trac_rms_good_max=thr,
           trac_rms_La180_min=min(x["trac_rms"] for x in large), n_La180=len(large),
           n_fail_missed_by_gap=len(missed_by_gap),
           n_missed_by_gap_flagged_by_trac=sum(x["trac_rms"] > thr for x in missed_by_gap),
           n_fail_flagged_by_either=sum((x["gap_norm"] >= 1e-6) or (x["trac_rms"] > thr) for x in fail))
json.dump(out, open(os.path.join(HERE, "..", "review_data", "traction_vs_gap.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
