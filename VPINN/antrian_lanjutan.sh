#!/usr/bin/env bash
# Antrian kedua, setelah antrian_malam.sh selesai dan hasilnya sudah dicek:
# V1 (kapasitas), V3 (Dirichlet), V6 (aktivasi), V7 (seed).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"
LOG="$HERE/logs/antrian_lanjutan_$(date +%Y%m%d_%H%M).log"
T=6
cd "$HERE"
# stage5 lagi: menjalankan 3 job V-1 dengan normalisasi "area" yang ditambahkan
# 2026-09-17 malam (job V-1 "grad" yang sudah selesai otomatis dilewati)
for f in jobs_V_matched_stage5.json jobs_V_matched_stage2w.json jobs_V_matched_stage1.json jobs_V_matched_stage3.json \
         jobs_V_matched_stage6.json jobs_V_matched_stage7.json; do
  echo "=== $(date '+%F %T')  $f" | tee -a "$LOG"
  python ablation_V.py run "$f" --threads $T >> "$LOG" 2>&1
done
python ablation_V.py summary --quad matched >> "$LOG" 2>&1
echo "ANTRIAN SELESAI  $(date '+%F %T')" | tee -a "$LOG"
