# Resting-state EEG feature extraction, temporal cohort auditing, and classification benchmarks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Primary Dataset: OSF](https://img.shields.io/badge/BRMH_Data-OSF_8bsvr-brightgreen.svg)](https://osf.io/8bsvr/)

Research codebase for constructing a compact, biophysically motivated representation from resting-state quantitative EEG and auditing representation stability, archival temporal cohort heterogeneity, global spectral scaling, and reference-montage sensitivity against high-dimensional baselines.

The pipeline ingests de-identified multi-diagnosis clinical EEG tables alongside public raw-waveform EDF files, extracts an 8-dimensional (8-D) non-frontopolar power/asymmetry and frontotemporal-seeded slow coherence space alongside a strictly frontopolar-free 140-edge sensitivity variant and 1,140-D baselines, and executes fixed, nested, matched, pair-grouped, education/IQ-adjusted, and out-of-time cross-validation with participant-clustered bootstrap, Nadeau–Bengio fold correction, decision-curve analysis, leave-target-out global-power ANCOVA, and re-referencing audits.

**Author**: Chushu Tan (China University of Political Science and Law; University at Buffalo, The State University of New York)

---

## Data sources

| Archive | Content | Access |
| :--- | :--- | :--- |
| SMG-SNU Boramae Medical Center (BRMH) | 945 outpatients and healthy controls across 6 diagnostic families (11 disorder subgroups plus healthy controls); IRB No. 20-2019-16 | Open, [osf.io/8bsvr](https://osf.io/8bsvr/) (Park et al., *Frontiers in Psychiatry*, 2021) |
| Mumtaz et al. (2017) | 56 deduplicated participants (29 MDD, 27 HC) from 58 nominal raw eyes-closed EDF files (excluding 2 exact SHA-256 duplicates: `H_S30_EC.edf == H_S27_EC.edf` and `MDD_S34_EC.edf == MDD_S33_EC.edf`; nominal `N = 58` retained as sensitivity) | Open, [doi:10.6084/m9.figshare.4244171](https://doi.org/10.6084/m9.figshare.4244171) |

Raw binary EEG recordings and row-level participant tables remain with their original institutional repositories and are excluded from version control.

---

## Feature representations

- **8-D Non-Frontopolar Power/Asymmetry & Seeded Coherence**: Seven non-frontopolar spectral-tilt, regional band-power, and frontal alpha asymmetry indices strictly restricted to the 17-channel non-frontopolar array (`C_17 = C_19 \ {Fp1, Fp2}`), combined with **Frontotemporal-seeded slow coherence** (delta/theta magnitude-squared coherence averaged across the 160 edges incident on `F7, F3, F8, T3, T5`).
- **Strict 140-Edge Frontopolar-Free Sensitivity (`FT_Strict140`)**: Excludes all 20 coherence edges involving `Fp1` or `Fp2` from the 160-edge frontotemporal-seeded composite to isolate sensitivity to residual frontopolar connections.
- **9-D Full-Array**: Restores `Fp1` and `Fp2` to frontal theta and spectral tilt and adds a frontopolar–midline slow coherence feature (`Fp1–Fz`, `Fp2–Fz`, `Fp1–F4`).
- **1,140-D Full Space**: Deterministic column ordering across all 114 absolute band-power and 1,026 pairwise coherence NeuroGuide variables.

---

## Methodological & audit modules

1. **Archive structure & covariate missingness auditing**: Extracts cohort demographics, acquisition timestamp waves (`eeg.date`), and exact covariate missingness breakdowns across all 12 diagnostic groups.
2. **Cross-validation, matching & temporal generalization**: Executes 5-repeat × 5-fold fixed and 5×5×3 nested cross-validation, 1,000-draw label permutations, 2,000-draw participant-clustered bootstraps, Nadeau–Bengio (`df = 24`) 25-fold variance tests (`±0.05` TOST & `+0.02` non-superiority), 1:1 caliper-free Hungarian matching (`N = 134`) with pair-grouped 5-fold CV, fold-nested Education & WAIS IQ incremental pipelines (`scripts/23_brain_topography_reanalyses.py`), and Leave-One-Year-Out (LOYO) plus rolling forward-chaining temporal validation.
3. **Clinical calibration & Decision Curve Analysis**: Exports PR-AUC, Brier scores, logistic recalibration slope, 5-bin Expected Calibration Error (ECE), fixed-specificity sensitivities, and internal threshold net-benefit curves (`p_t = 0.10–0.50`) with paired bootstrap confidence intervals.
4. **Leave-Target-Out (LTO) global-power & common-window ANCOVA**: Evaluates 11-disorder OLS ANCOVA comparing demographic covariates against both full-array 114-column global broadband power and target-excluded `B_LTO` covariates across `N = 945`, complete-case `N = 919`, `+Year` adjustment, and the `2013–2018` common healthy-control acquisition window (`scripts/23_brain_topography_reanalyses.py`).
5. **Reference-montage & topography checks**: Re-references identical SHA-256 deduplicated raw Mumtaz epochs between native Linked Earlobes (LE) and Common Average Reference (CAR), paired with discovery-first 50/50 split-half edge consistency and broadband 1–40 Hz attenuation profiling.

---

## Repository layout

```text
scripts/
├── 01_download_and_ingest_data.py                # Fetch and stage the public archives
├── 02_extract_biophysical_statespace.py          # 8-D and 9-D feature construction
├── 02a_rigorous_confound_and_edge_audit.py       # Edge screening, split-half, leave-one-out ANCOVA
├── 02b_paired_bootstrap_and_permutation_audit.py
├── 02c_comprehensive_audit_and_benchmarking.py   # Core feature extractor & baseline suite
├── 02d_consistent_benchmark_rerun.py             # Consistent benchmark rerun
├── 02e_mumtaz_portability_audit.py               # EDF deduplication & LE vs. CAR re-referencing
├── 03_unipolar_vs_bipolar_decoding.py
├── 04_anxiety_hyperarousal_gradient.py
├── 05_generate_publication_figures.py
├── 05b_generate_expanded_publication_figures.py
├── 12_export_operating_metrics.py                # Calibration, PR-AUC, & DCA exports
├── 16_nested_cv_and_sensitivity.py               # Exploratory nested-CV sensitivity checks
├── 17_jad_v9_finalize_metrics.py                 # Canonical fixed/nested 31-row benchmark matrix
├── 18_generate_figures.py                        # Publication Figures 1–4 & S1–S2
├── 21_pair_grouped_matched_cv_audit.py           # Pair-grouped CV, strict 140-edge, & NB/DCA CIs
└── 23_brain_topography_reanalyses.py             # LTO global power, 2013–2018/yr, Edu/IQ, LOYO/forward CV, dwPLI/|ImCoh|, 8-D perm, SVM margin, & BD–MDD univariate audits

reports/
├── figures/                                      # Multi-panel PNG and PDF figures
└── frozen_benchmark_results/                     # Deterministic benchmark and audit CSV tables
```

> Note: Local manuscript compilation utilities (`06_*`–`15_*`, `19_*`, `20_*`, `22_*`, `24_*`) and compiled `manuscript/` outputs are excluded from git tracking via `.gitignore`.

---

## Reproduction

```bash
git clone https://github.com/chushuta-cmyk/affective-eeg-statespace.git
cd affective-eeg-statespace
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python3 scripts/01_download_and_ingest_data.py
python3 scripts/02_extract_biophysical_statespace.py
python3 scripts/17_jad_v9_finalize_metrics.py
python3 scripts/02e_mumtaz_portability_audit.py
python3 scripts/12_export_operating_metrics.py
python3 scripts/21_pair_grouped_matched_cv_audit.py
python3 scripts/23_brain_topography_reanalyses.py
python3 scripts/18_generate_figures.py
```

---

## License

Original Python source code in `scripts/` is released under the MIT License (`LICENSE`). Underlying clinical datasets remain subject to the terms set by their original OSF and Figshare providers.
