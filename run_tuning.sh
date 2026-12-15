#!/usr/bin/env bash
# Tuning stage 2 untuk strong-form PINN (komentar B pre-review). Jalankan SATU KALI, tanpa pekerjaan berat lain.
# Pakai:  conda activate fenicsx-pinns ; cd <folder of this repository> ; bash run_tuning.sh
# Aman diulang: run yang hasilnya sudah ada dilewati.
cd "$(cd "$(dirname "$0")" && pwd)"; LOG=logs_tuning; mkdir -p $LOG
echo "=== $(date '+%F %T')  Tahap 1: screening 5 konfigurasi x 3 seed (sekitar 5 jam)"
python tune_pinn.py run jobs_tune_stage1.json 2>&1 | grep -v "Warning\|detach\|lv = float" | tee -a $LOG/stage1.log
echo "=== $(date '+%F %T')  Seleksi"
python tune_pinn.py select | tee $LOG/select.log
if [ -f jobs_tune_prod.json ]; then
  echo "=== $(date '+%F %T')  Tahap 2: konfigurasi terpilih pada setting produksi, 5 seed (sekitar 6 jam)"
  python tune_pinn.py run jobs_tune_prod.json 2>&1 | grep -v "Warning\|detach\|lv = float" | tee -a $LOG/prod.log
fi
python tune_pinn.py summary | tee $LOG/summary.log
echo "=== $(date '+%F %T')  SELESAI. Log di $LOG"
