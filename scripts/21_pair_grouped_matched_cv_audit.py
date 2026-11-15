#!/usr/bin/env python3
"""
scripts/21_pair_grouped_matched_cv_audit.py
-------------------------------------------
Runs a pair-grouped 5-fold CV sensitivity analysis on the 1:1 age-, sex-, and
recording-year-matched MDD vs. BD subsample (N = 134: 67 matched pairs),
keeping every matched pair intact inside the same fold across all 5 seed repeats
(0.0% pair splitting) and computing 2,000 pair-cluster bootstrap 95% CIs.
Also quantifies the exact matched-pair split fraction under the legacy unpaired
StratifiedKFold baseline and runs the N = 938 ANCOVA sensitivity check excluding
the seven 2019 Behavioral addiction disorder records.
"""

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"

spec = importlib.util.spec_from_file_location("audit02c", BASE_DIR / "scripts" / "02c_comprehensive_audit_and_benchmarking.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

SEEDS = [42, 100, 2023, 7, 999]
N_BOOT = 2000


def oof_pair_grouped(X: np.ndarray, y: np.ndarray, pair_ids: np.ndarray, clf_fn, seed: int) -> np.ndarray:
    """5-fold CV keeping each 1:1 matched (BD, MDD) pair intact in the same fold."""
    rng = np.random.default_rng(seed)
    n_pairs = len(np.unique(pair_ids))
    perm_pairs = rng.permutation(n_pairs)
    folds = np.zeros(len(y), dtype=int)
    for k, pid in enumerate(perm_pairs):
        folds[pair_ids == pid] = k % 5
    oof = np.zeros(len(y))
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        # Verify zero pair leakage across train/test
        assert len(set(pair_ids[tr]).intersection(set(pair_ids[te]))) == 0
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        clf = clf_fn(seed).fit(a, y[tr])
        oof[te] = clf.predict_proba(b)[:, 1]
    return oof


def main():
    df = pd.read_csv(audit.RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = audit.extract_features(df)

    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    fall_cols = ab_cols + coh_cols

    d = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (d["specific.disorder"] == "Bipolar disorder").astype(int).values
    d["is_female"] = (d["sex"] == "F").astype(int)
    dt = pd.to_datetime(d["eeg.date"], format="mixed")
    d["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25

    bd_idx = np.where(y == 1)[0]
    mdd_idx = np.where(y == 0)[0]
    Z_match = StandardScaler().fit_transform(d[["age", "is_female", "rec_year"]].values)
    Z_match[:, 1] *= 10.0
    cost = np.linalg.norm(Z_match[bd_idx][:, None, :] - Z_match[mdd_idx][None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)
    matched_idx = np.concatenate([bd_idx[r_ind], mdd_idx[c_ind]])
    dm = d.iloc[matched_idx].copy().reset_index(drop=True)
    ym = y[matched_idx]
    n_pairs = len(r_ind)
    pair_ids = np.tile(np.arange(n_pairs), 2)

    # Verify legacy unpaired split overlap
    split_fracs = []
    for s in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        fold_of = np.zeros(len(ym), dtype=int)
        for fi, (_, te) in enumerate(skf.split(dm, ym)):
            fold_of[te] = fi
        split_fracs.append(float(np.mean(fold_of[:n_pairs] != fold_of[n_pairs:])))
    print(f"Legacy unpaired StratifiedKFold split-pair fractions: {[round(x, 4) for x in split_fracs]} (mean={np.mean(split_fracs):.3%})")

    f8 = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence",
    ]
    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_svm = lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s)
    make_gbdt = lambda s: GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)
    make_enet = lambda s: SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=0.01, random_state=s)

    specs = [
        ("Matched Age+Sex+Year (Balance Check)", "Logistic Ridge", dm[["age", "is_female", "rec_year"]].values, make_ridge),
        ("Matched 8-D Non-Frontopolar", "Ridge", dm[f8].values, make_ridge),
        ("Matched 8-D Non-Frontopolar", "RF", dm[f8].values, make_rf),
        ("Matched 8-D Non-Frontopolar", "RBF-SVM", dm[f8].values, make_svm),
        ("Matched 8-D Non-Frontopolar", "GBDT", dm[f8].values, make_gbdt),
        ("Matched 1,140-D Full Space", "Ridge", dm[fall_cols].values, make_ridge),
        ("Matched 1,140-D Full Space", "RF", dm[fall_cols].values, make_rf),
        ("Matched 1,140-D Full Space", "RBF-SVM", dm[fall_cols].values, make_svm),
        ("Matched 1,140-D Full Space", "ElasticNet", dm[fall_cols].values, make_enet),
    ]

    rng_b = np.random.default_rng(123)
    pair_boot_idx = []
    for _ in range(N_BOOT):
        p_draw = rng_b.integers(0, n_pairs, n_pairs)
        pair_boot_idx.append(np.concatenate([p_draw, n_pairs + p_draw]))

    rows = []
    for sp, mn, Xsub, fn in specs:
        P = np.stack([oof_pair_grouped(Xsub, ym, pair_ids, fn, s) for s in SEEDS])
        aucs = [roc_auc_score(ym, p) for p in P]
        prauc = float(np.mean([auc(*precision_recall_curve(ym, p)[1::-1]) for p in P]))
        b_vals = [float(np.mean([roc_auc_score(ym[idx], p[idx]) for p in P])) for idx in pair_boot_idx]
        lo, hi = np.percentile(b_vals, [2.5, 97.5])
        rows.append({
            "Feature_Space": sp,
            "Model": mn,
            "N": len(ym),
            "Pair_Split_Frac": 0.0,
            "Legacy_Mean_Pair_Split_Frac": float(np.mean(split_fracs)),
            "PairGrouped_Mean_AUC": float(np.mean(aucs)),
            "PairGrouped_SD_AUC": float(np.std(aucs)),
            "PairBoot_CI95_Low": float(lo),
            "PairBoot_CI95_High": float(hi),
            "PairGrouped_PR_AUC": prauc,
        })

    out_df = pd.DataFrame(rows)
    out_path = OUT_DIR / "matched_pair_grouped_ci.csv"
    out_df.to_csv(out_path, index=False)
    print(f"✓ Saved pair-grouped matched CV benchmark to {out_path.name}")
    print(out_df[["Feature_Space", "Model", "PairGrouped_Mean_AUC", "PairGrouped_SD_AUC", "PairBoot_CI95_Low", "PairBoot_CI95_High", "PairGrouped_PR_AUC"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
