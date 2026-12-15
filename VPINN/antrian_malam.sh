#!/usr/bin/env bash
# Antrian run semalam: VPINN (V5, V2, V4) lalu DEM D2.
# Jalankan dari WSL, di dalam folder VPINN, dengan conda env fenicsx-pinns aktif:
#   bash antrian_malam.sh
# Aman diulang: job yang hasilnya sudah ada dilewati. Satu antrian berurutan,
# supaya waktu per job tidak saling mengganggu (dipakai untuk tabel biaya).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"
LOG="$HERE/logs/antrian_$(date +%Y%m%d_%H%M).log"
T=6

step () {
  echo "=== $(date '+%F %T')  $*" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1
  echo "=== selesai (exit $?)  $(date '+%F %T')" | tee -a "$LOG"
}

cd "$HERE"
step python ablation_V.py check
step python ablation_V.py run jobs_V_matched_stage5.json --threads $T
step python ablation_V.py run jobs_V_matched_stage2.json --threads $T
step python ablation_V.py run jobs_V_matched_stage4.json --threads $T
step python ablation_V.py summary --quad matched

cd "$HERE/../DEM"
[ -d results_D_matched/runs ] || step unzip -n hasil_dem_D_matched.zip
step python ablation_D_activation.py run jobs_D_matched_stage2.json
step python ablation_D_activation.py summary --quad matched
step python ablation_C_points.py summary --quad matched

echo "ANTRIAN SELESAI  $(date '+%F %T')" | tee -a "$LOG"
