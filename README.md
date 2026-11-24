# Resting-state EEG feature extraction and cross-validated classification benchmarks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Primary Dataset: OSF](https://img.shields.io/badge/BRMH_Data-OSF_8bsvr-brightgreen.svg)](https://osf.io/8bsvr/)

Research code for building a compact, biophysically motivated feature set from
resting-state quantitative EEG, and for testing whether that compactness buys
reproducible discrimination under strict confounding control.

The pipeline ingests a public multi-diagnosis clinical EEG archive, extracts an
8-dimensional non-frontopolar representation alongside 1,140-dimensional
baselines, and runs fixed, nested, matched, and pair-grouped cross-validation
with participant-clustered bootstrap inference. Companion audit scripts test
recording-year confounding, probability calibration, decision-curve net benefit,
global-power adjustment, and sensitivity to reference montage.

**Author**: Chushu Tan (China University of Political Science and Law; University at Buffalo, SUNY)

---

## Data sources

| Archive | Content | Access |
| :--- | :--- | :--- |
| SMG-SNU Boramae Medical Center (BRMH) | 945 outpatients and controls across 6 diagnostic families (11 disorder subgroups plus healthy controls); IRB No. 20-2019-16 | Open, [osf.io/8bsvr](https://osf.io/8bsvr/) (Park et al., *Frontiers in Psychiatry*, 2021) |
| Mumtaz et al. (2017) | 56 deduplicated participants (29 MDD, 27 HC) from 58 nominal raw EDF files (excluding 2 exact SHA-256 duplicates: `H_S30_EC.edf == H_S27_EC.edf` and `MDD_S34_EC.edf == MDD_S33_EC.edf`; nominal `N = 58` retained as sensitivity) | Open, [doi:10.6084/m9.figshare.4244171](https://doi.org/10.6084/m9.figshare.4244171) |

Raw and row-level processed files are excluded from version control; only the
ingestion and feature-extraction scripts are distributed.

## Feature representations

- **8-D Non-Frontopolar** — spectral tilt plus six regional power and
  asymmetry indices restricted to the 17-channel set, with fronto-temporal slow
  coherence added. Frontopolar leads are excluded to limit ocular and frontalis
  electromyographic leakage. A strict 140-edge non-frontopolar coherence
  sensitivity variant (`FT_Strict140`, excluding all 20 `Fp1`/`Fp2` edges from the
  160-edge composite; `r = 0.9974` across `N = 945`) reproduces identical
  8-D classification (`|ΔOOF AUC| <= 0.0050`, `p_TOST <= 0.0039`).
- **9-D Full-Array** — restores Fp1/Fp2 and adds a frontopolar–midline
  coherence term; used as an internal sensitivity benchmark.
- **1,140-D** — the unconstrained NeuroGuide feature space, used as the
  high-dimensional comparison arm.

## Audit modules

1. **Recording-era confounding** — calendar-year effects on diagnostic
   composition, matched 1:1 subsampling on age, sex, and year, and
   linear-versus-tree sensitivity to step-shaped intake waves.
2. **Cross-validation discipline** — fixed 5-repeat 5-fold folds, nested tuning
   with 3-fold inner loops, paired-bootstrap within-estimator contrasts with
   Benjamini–Hochberg and Holm adjustment, Nadeau & Bengio (2003) 25-fold
   corrected variance tests (`SE_NB`, two-sided `p_NB`, `±0.05` AUC TOST
   equivalence, `+0.02` non-superiority bounds), label-permutation null bounds,
   and pair-grouped folds to test whether unpaired splits leak matched pairs.
3. **Clinical operating metrics** — PR-AUC, fixed-specificity sensitivity,
   calibration slope and expected calibration error, and decision-curve net
   benefit against metadata-only baselines with paired 2,000-draw
   participant-bootstrap 95% confidence intervals (`Delta_NB_CI95_Low/High`).
4. **Global-power adjustment** — ANCOVA controlling modality-matched broadband
   power, reported alongside the marginal contrasts.
5. **Reference-montage sensitivity** — re-referencing identical epochs from
   linked earlobes to common average reference, and frequency-resolved
   attenuation across adjacent forehead electrode pairs.

Point estimates for the primary binary task range from 0.455 to 0.617 ROC-AUC
across representations and estimator families, with 95% confidence intervals
and paired contrasts reported in the frozen result tables rather than here.

## Repository layout

```
scripts/
├── 01_download_and_ingest_data.py            # Fetch and stage the public archive
├── 02_extract_biophysical_statespace.py      # 8-D and 9-D feature construction
├── 02a_rigorous_confound_and_edge_audit.py   # Edge screening, split-half, leave-one-out ANCOVA
├── 02b_paired_bootstrap_and_permutation_audit.py
├── 02c_comprehensive_audit_and_benchmarking.py   # Full benchmark matrix
├── 02d_consistent_benchmark_rerun.py         # Frozen benchmark rerun
├── 02e_mumtaz_portability_audit.py           # EDF re-referencing and montage audit
├── 03_unipolar_vs_bipolar_decoding.py
├── 04_anxiety_hyperarousal_gradient.py
├── 05_generate_publication_figures.py
├── 05b_generate_expanded_publication_figures.py
├── 12_export_operating_metrics.py          # Operating-point metrics and pooled-SD exports
├── 16_nested_cv_and_sensitivity.py           # Nested tuning, permutations, matched-CV audit
├── 18_generate_figures.py                    # Multi-panel figure regeneration (4 main + 2 supp)
└── 21_pair_grouped_matched_cv_audit.py       # Pair-grouped matched CV, FT_Strict140, NB & DCA CI audit

reports/
├── figures/                                  # 300 DPI multi-panel figures (PNG and PDF)
└── frozen_benchmark_results/                 # Aggregate benchmark tables, Mumtaz N=56 & NB audits
```

> Note: Local manuscript compilation utilities (e.g., `scripts/06_*`, `scripts/22_*`) and `manuscript/` build outputs are excluded from git tracking via `.gitignore`.

## Reproduction

```bash
git clone <this-repository>
cd affective-eeg-statespace
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

```bash
python3 scripts/01_download_and_ingest_data.py
python3 scripts/02_extract_biophysical_statespace.py
python3 scripts/02d_consistent_benchmark_rerun.py
python3 scripts/02e_mumtaz_portability_audit.py
python3 scripts/12_export_operating_metrics.py
python3 scripts/21_pair_grouped_matched_cv_audit.py
python3 scripts/18_generate_figures.py
```

Figure regeneration runs `18_generate_figures.py`; the frozen tables under
`reports/frozen_benchmark_results/` reproduce every number quoted in the figures
and manuscript (`v1.0.0` archival release) without re-training.

## License

Analysis code is released under the MIT License. The clinical archives remain
under the terms set by their original providers.
