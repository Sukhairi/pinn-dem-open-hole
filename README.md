# Code, run records and supplementary material for "Physics-Informed Neural Solvers for the Peak Stress at Open Holes in Plates: Relevance to Fastener Holes"

Version 1.1 (December 2026): revision 1 of the manuscript. Changes from version 1.0 are listed under "Version 1.1".

Authors: Teuku Arriessa Sukhairi (ORCID 0000-0001-5231-2856), I Made Wiragunarsa, Pramudita Satria Palar,
Ichsan Setya Putra. Institut Teknologi Bandung; Universitas Syiah Kuala.

DOI: https://doi.org/10.5281/zenodo.25048197

Companion archive of a manuscript submitted to the Journal of Aeronautics, Astronautics and Aviation. It contains
the supplementary material of the paper (`Supplementary_Material.pdf`), the solver code, the job definitions, the finite element references, the result record of every run reported in the paper
(499 run records: the 488 runs of version 1.0 and 11 biaxial runs; 217.2 h of recorded wall time), the trained network weights and nodal predictions used in the field
figures and error-norm tables, and the scripts that produce every figure and table of the paper and its
supplement. All data are synthetic benchmark fields; no operational or restricted data are used.

Corresponding author: I Made Wiragunarsa (ORCID 0000-0003-3589-6276), imadewiragunarsa@itb.ac.id

## License

Code (`*.py`, `*.sh`, `*.tex`) is released under the MIT License; data, run records, trained weights and figures
under the Creative Commons Attribution 4.0 International License (CC BY 4.0). See `LICENSE`.
Please cite the paper and this archive (`CITATION.cff`).

## Data

This repository holds the code, job definitions, run records (JSON), loss histories and derived tables. The trained
network weights (`*.pt`) and nodal predictions and finite element reference fields (`*.npz`, about 420 MB) are
archived with the complete package and the supplementary material at Zenodo: https://doi.org/10.5281/zenodo.25048197.
Unpack that archive over this repository to run the field figures and error-norm tables.

## Language note

Folder, script and some variable names are partly in Indonesian:
`Geometri` (geometry), `Atribusi` (attribution), `perbandingan` (comparison), `hasil` (results),
`referensi` (reference), `keluaran` (output), `jalankan` (run), `banding` (compare), `profil` (profile),
`peta` (map), `evaluasi_ulang` (re-evaluation), `ringkasan` (summary), `lingkaran` (circle),
`ellips` (ellipse), `pendek` (short schedule), `jadwalproduksi` (production schedule), `celah` (gap),
`halus` (fine), `selisih` (difference).

## Environment

Python 3.10+, PyTorch (CPU, float64), NumPy, SciPy, pandas, matplotlib, gmsh; FEniCSx (dolfinx) for the
finite element references. All runs used the CPU of one laptop (AMD Ryzen 5 8645HS: 6 Zen 4 cores, 12 threads,
4.3 to 5.0 GHz, 16 MB L3 cache) under Windows Subsystem for Linux 2, with 6 PyTorch threads, Python 3.11 and
PyTorch 2.11 in float64; DOLFINx 0.10 for the finite element references.
`environment.yml` lists the exact package versions; `check_setup.py` checks the installation.

## Layout

| Path | Content |
|---|---|
| `pinn_plate_hole.py`, `run_one.py`, `gen_jobs*.py`, `run_batch.py`, `drive.sh` | Strong-form PINN: model, losses, training, evaluation, job runner |
| `tune_pinn.py`, `run_tuning.sh`, `jobs_tune_*.json` | Stage-2 tuning of the strong form (boundary weight, learning-rate annealing, activation) |
| `run_review.sh`, `jobs_s3_*.json` | Added seeds and unshared timing runs |
| `jobs_stage*.json` | Job definitions of the PINN stages (one JSON entry per run) |
| `fem_reference.py`, `referensi_p2_terpadu.py`, `plate_with_hole_quad_export.py`, `gci.py` | Finite element references, mesh convergence, Richardson extrapolation and GCI |
| `verify.py`, `check_setup.py` | Verification of the implementations against closed-form fields |
| `results/runs/`, `results/runs_tune/` | Result record (JSON) of every PINN run; `*_hist.npy` loss histories |
| `results/fields/`, `results/fields_tune/` | Trained PINN weights (`*_net.pt`) and nodal predictions (`*.npz`) |
| `results/reference_plate_hole.npz`, `results/reference_plate_hole_P2.npz` | P1 and P2 FEM reference fields on the ablation mesh |
| `DEM/` | Energy form: `dem_model.py`, ablation axes A to D (`ablation_*.py`), results in `results_*_matched/` |
| `VPINN/` | Weak form: `vpinn_model.py`, `ablation_V.py`, results in `results_V_matched/` |
| `Atribusi/` | Attribution grid: `ablation_M.py`, `pinn_mixed.py` (mixed-variable PINN), results in `results_M/` |
| `perbandingan/` | Collection of all runs, scorecard, leave-one-out and selection (`seleksi_model.py`), outputs in `keluaran/` |
| `Geometri/` | Transfer study: `jalankan_geometri.py`, `geom_model.py`, FEM references (`referensi_fem.py`, `referensi/*.npz`), FEniCSx timing (`time_fenicsx.py`), results in `hasil_geometri/` |
| `Paper_Q1_Draft/figsrc/` | Figure and analysis scripts (run each from this folder) |
| `Paper_Q1_Draft/figures/` | Figure files, TikZ sources of the schematics, `figure_numbers.json` |
| `Paper_Q1_Draft/figures_submitted/` | The figure files exactly as submitted (`Fig1.pdf` to `Fig7.pdf`, `FigS1.pdf` to `FigS14.pdf`) |
| `Supplementary_Material.pdf` | Supplementary material of the paper (prefix S) |
| `Paper_Q1_Draft/review_data/` | Derived tables: quadrature gap and hole traction of every recorded run, error norms, ligament profile numbers |

Every study folder carries a byte-identical copy of the shared modules; the runners check them by sha256.

## Version 1.1

Added for revision 1 of the manuscript:

- Biaxial 2:1 load case (Section 5.5, Table 4, Table S20, Figures S17 and S18): `Geometri/biaksial.py` (case
  definition, energy-form objective with the work of the right-edge traction, strong-form loss with the right-edge
  target, summary), `Geometri/referensi_fem.py` (right-edge traction for cases with `sx_rasio`; unchanged for all
  other cases), the references `Geometri/referensi/biaksial6.npz` and `biaksial180.npz`, the run records in
  `Geometri/hasil_geometri/biaksial6/` (5 energy-form seeds, 5 strong-form seeds and one short check run) and
  `Geometri/biaksial_ringkas.csv`. The shared `dem_model.py` is unchanged, so the sha256 checks still pass.
- `Paper_Q1_Draft/figsrc/revision_analysis.py`: per-seed SCF and two one-sided tests (Tables 3 and S16), the
  threshold validation with failures labeled by the SCF deviation and held-out subsets (Table S17), the near-hole
  strain-energy share from the FEM references (Section 5.2), the per-seed domain-ratio sweep (Tables 5 and S18) and
  the biaxial summary (Tables 4 and S20). Its outputs are in `Paper_Q1_Draft/revision_data/`.
- Figure scripts `fig_acceptance_checks_rev1.py` (Figure 4), `fig_biaxial_schematic.py` (Figure S17) and
  `fig_biaxial_fields.py` (Figure S18, from `revision_data/biax_fields.npz`); the pipeline schematic
  `Paper_Q1_Draft/figures/fig_pipeline.tex` (Figure S15) was resized.
- `Supplementary_Material.pdf` is the revised supplement (Figures S15 to S18, Tables S16 to S21).

Run the biaxial study from `Geometri/`:

    python biaksial.py ref biaksial180 && python biaksial.py ref biaksial6 && python biaksial.py cek
    python biaksial.py run biaksial6 --seeds 0-4
    python biaksial.py pinn --seeds 0-4
    python biaksial.py ringkas

## Each run record

Each JSON run record holds the full configuration of the run (network, points, optimizer, budget, seed, device,
thread count), the final objective, the errors against the FEM reference, the SCF and the wall time. Energy-form
records also hold the objective on the refined rule (`Pi_halus`) and the quadrature gap (`Pi_selisih`); the
transfer runs in `Geometri/hasil_geometri/` hold the rms of the normalized hole traction (`trac_fitur_rms`).
The traction rms was not stored for the stage-2 energy-form runs in `DEM/`.

## Paper item to source

Numbering of revision 1 of the manuscript (main text) and of its supplementary material (prefix S,
`Supplementary_Material.pdf` in this archive). The figure files as submitted are in
`Paper_Q1_Draft/figures_submitted/` (`Fig1.pdf` to `Fig5.pdf`, `FigS1.pdf` to `FigS18.pdf`).
Scripts are in `Paper_Q1_Draft/figsrc/` unless a path is given.

| Paper item | Script | Data |
|---|---|---|
| Fig. 1 (benchmark geometry) | TikZ: `Paper_Q1_Draft/figures/fig_geometry.tex` | none |
| Fig. 2 (stage-1 grid: SCF deviation and training time) | `fig_ablation_scf_time.py` | `perbandingan/keluaran/tabel_capacity_3metode.csv` |
| Fig. 3 (stress along the ligament) | `fig_ligament_profile.py` | `results/fields/`, `VPINN/results_V_matched/fields/`, `DEM/results_A_matched/fields/` (`s1_L5_W64_seed1.npz`), `results/reference_plate_hole_P2.npz` |
| Fig. 4 (quadrature gap, hole traction and SCF deviation) | `fig_acceptance_checks_rev1.py` | `review_data/runs_gap_traction_dump.csv` |
| Fig. 5 (ellipse maps, DEM against FEM) | `fig_maps_split.py` | `Geometri/hasil_geometri/`, `Geometri/referensi/` |
| Table 1 (training settings) | read from the run records | `jobs_stage1.json`, `jobs_tune_prod.json`, `VPINN/results_V_matched/runs/s1_*.json`, `DEM/results_D_matched/runs/sS_tanh_*.json` |
| Table 2 (stage-1 scorecard) | `perbandingan/seleksi_model.py` | all stage-1 run records |
| Table 3 (production comparison) | `revision_analysis.py` | `results/runs/s3_produksi*.json`, `results/runs_tune/t2_gelu_*.json`, `DEM/results_D_matched/runs/sS_tanh_*.json` |
| Table 4 (biaxial load) | `revision_analysis.py`, `Geometri/biaksial.py ringkas` | `Geometri/hasil_geometri/biaksial6/` |
| Table 5 (domain-ratio sweep) | `revision_analysis.py` | `review_data/runs_gap_traction_dump.csv` |
| Section 5.2 (near-hole energy share) | `revision_analysis.py` | `Geometri/referensi/lingkaran*.npz`, `biaksial6.npz` |
| Section 5.4 (threshold validation) | `revision_analysis.py` | `review_data/runs_gap_traction_dump.csv`, `Geometri/referensi/` |
| Fig. S1 (study design) | TikZ: `Paper_Q1_Draft/figures/fig_design.tex` | none |
| Fig. S2 (gap and traction against the stress error) | `fig_traction_vs_gap.py` | `review_data/runs_gap_traction_dump.csv` |
| Fig. S3 (stress error against SCF deviation) | `fig_stage1_field_vs_peak.py` | `perbandingan/keluaran/hasil_gabungan.csv` |
| Fig. S4 (gap over all recorded runs) | `fig_gap_all.py` | `review_data/gap_all_v2.csv` |
| Fig. S5 (error against area fraction) | `make_paper_figures.py scale` | `Geometri/hasil_geometri/*/` |
| Fig. S6 (FEM against Kirsch and Inglis) | `fem_vs_analytic.py` | `Geometri/referensi/` |
| Fig. S7 (stage-1 capacity grid) | `make_paper_figures.py capacity` | `perbandingan/keluaran/tabel_capacity_3metode.csv` |
| Fig. S8 (objective by optimizer) | `fig_stage1_objective.py <csv> <out>` | `perbandingan/keluaran/hasil_gabungan.csv` |
| Fig. S9 (field comparison) | `fig_field_comparison.py` | `results/fields/`, `VPINN/results_V_matched/fields/`, `Geometri/hasil_geometri/lingkaran6/` |
| Fig. S10 (reference mesh) | `make_paper_figures.py mesh` | `Geometri/referensi/` |
| Fig. S11 (point schemes) | `fig_point_schemes.py` | generated |
| Figs. S12 and S13 (gap exploitation, seed robustness) | `make_paper_figures.py gap` | `Geometri/hasil_geometri/` |
| Fig. S14 (profiles) | `make_paper_figures.py profiles` | `Geometri/hasil_geometri/` |
| Fig. S15 (shared pipeline) | TikZ: `Paper_Q1_Draft/figures/fig_pipeline.tex` | none |
| Fig. S16 (difference from FEM, sigma_yy and u_x) | `fig_syy_comparison.py` | as Fig. 3 |
| Fig. S17 (biaxial load case) | `fig_biaxial_schematic.py` | none |
| Fig. S18 (biaxial fields) | `fig_biaxial_fields.py` | `revision_data/biax_fields.npz` (from `Geometri/hasil_geometri/biaksial6/*.pt` and `Geometri/referensi/biaksial6.npz`) |
| Tables S1 and S2 (run inventory, wall time) | counted from the JSON records | all `runs/` folders |
| Table S4 (energy-form configurations) | `DEM/ablation_D_activation.py`, `Geometri/jalankan_geometri.py` | `DEM/results_D_matched/runs/sS_tanh_seed*.json`, `Geometri/hasil_geometri/lingkaran6/` |
| Table S8 (transfer at L/a = 6) | `Geometri/banding.py`, `Geometri/evaluasi_ulang.py` | `Geometri/hasil_geometri/` |
| Table S9 (verification) | `verify.py` | generated |
| Table S11 (leave-one-out) | `perbandingan/seleksi_model.py` | all stage-1 run records |
| Tables S12 and S13 (calibration, point distribution) | `DEM/ablation_*.py` | `DEM/results_*_matched/runs/` |
| Table S14 (strong-form tuning) | `tune_pinn.py` | `results/runs_tune/t1_*.json`, baseline `Atribusi/results_M/runs/m1_strong_*` |
| Table S15 (error norms) | `review_norms.py`, `review_norms_gelu.py` | `review_data/norms*.json` |
| Tables S16 to S18, S20 (per-seed values, threshold validation) | `revision_analysis.py` | as Tables 3 to 5 |
| Table S19 (attribution grid) | `Atribusi/ablation_M.py`, `VPINN/ablation_V.py` | `Atribusi/results_M/runs/m1_*`, `VPINN/results_V_matched/runs/s5_*`, `s4_h18*` |
| Table S21 (run ledger) | counted from the JSON records | all `runs/` folders, `Geometri/hasil_geometri/` |
| FEM timing (Section 5.6) | `Geometri/time_fenicsx.py` | `Geometri/referensi/waktu_fenicsx_lingkaran6_*thread.json` |
| Richardson extrapolation and GCI | `gci.py` | P1/P2 references |

`review_data/runs_gap_traction_dump.csv` lists, for the 149 runs that recorded the quadrature gap, the final
objective, the gap, the stress error, the hole-traction rms (transfer runs only), the SCF and the wall time,
read from the run records listed in `review_data/gap_all_v2.csv`.

## Reproducing a run

    python run_one.py jobs_stage1.json <job_id>                 # one strong-form run
    python VPINN/ablation_V.py run VPINN/jobs_V_matched_stage1.json --threads 6
    python Geometri/jalankan_geometri.py run lingkaran6 --seeds 0-4
    python tune_pinn.py run jobs_tune_stage1.json

Figures are regenerated by running the scripts of `Paper_Q1_Draft/figsrc/` from that folder; they write to
`Paper_Q1_Draft/figures/`. The TikZ schematics compile with `pdflatex` (standalone class).
