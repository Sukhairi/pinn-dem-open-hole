#!/usr/bin/env bash
# Run tambahan untuk menjawab pre-review C&S (14 Nov 2026). Jalankan SATU KALI, tanpa pekerjaan berat lain.
# Semua run berurutan (tidak paralel) supaya wall time valid. Run yang hasilnya sudah ada dilewati.
# Pakai:  conda activate fenicsx-pinns ; cd <folder of this repository> ; bash run_review.sh
ROOT="$(cd "$(dirname "$0")" && pwd)"; LOG="$ROOT/logs_review"; mkdir -p "$LOG"
step() { echo; echo "=== $(date '+%F %T')  $1"; }

step "1/5 FEniCSx P2 dengan 6 thread (minor 7)"
cd "$ROOT/Geometri"
[ -f referensi/waktu_fenicsx_lingkaran6_2thread.json ] || cp referensi/waktu_fenicsx_lingkaran6.json referensi/waktu_fenicsx_lingkaran6_2thread.json
OMP_NUM_THREADS=6 python time_fenicsx.py lingkaran6 --ulang 5 > "$LOG/fenicsx_6thread.log" 2>&1 || echo "GAGAL fenicsx"
cp referensi/waktu_fenicsx_lingkaran6.json referensi/waktu_fenicsx_lingkaran6_6thread.json

step "2/5 Sapuan L/a, 5 seed, satu jadwal (short) (komentar H)"
for c in lingkaran6 lingkaran12 lingkaran24 lingkaran48; do
  python jalankan_geometri.py run $c --seeds 0-4 --adam 1200 --lbfgs 2000 --tag _pendek >> "$LOG/sweep_La.log" 2>&1 || echo "GAGAL $c"
  grep "\[selesai\]" "$LOG/sweep_La.log" | tail -5
done

step "3/5 Grid atribusi, sel weak/energy + test space 4K, seed 1-2 (komentar H, I)"
cd "$ROOT/VPINN"
python ablation_V.py run jobs_V_matched_attrib_seeds.json --threads 6 > "$LOG/attrib_V.log" 2>&1 || echo "GAGAL attrib V"

step "4/5 Grid atribusi, sel kolokasi, seed 1-2 (komentar H)"
cd "$ROOT/Atribusi"
python ablation_M.py run jobs_M_seeds.json --threads 6 > "$LOG/attrib_M.log" 2>&1 || echo "GAGAL attrib M"

step "5/5 Strong form produksi seed 3 dan 4 sendiri-sendiri (komentar C)"
cd "$ROOT"
for k in 3 4; do
  python run_one.py jobs_s3_solo.json s3_produksi_seed${k}_solo > "$LOG/s3_seed${k}_solo.log" 2>&1 || echo "GAGAL seed $k"
  grep "\[done\]" "$LOG/s3_seed${k}_solo.log"
done
step "SELESAI. Log ada di $LOG"
