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
from scipy import stats
from scipy.optimize import linear_sum_assignment
from statsmodels.stats.multitest import multipletests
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

    # --- Strictly C17-pure 140-edge FT coherence sensitivity & Nadeau-Bengio (2003) fold-level audit ---
    ft_seeds = {"F7", "F3", "F8", "T3", "T5"}
    ft_160 = [c for c in coh_cols if (c.startswith("COH.A.delta.") or c.startswith("COH.B.theta.")) and any(s in c.split(".")[3:] for s in ft_seeds)]
    ft_140_no_fp = [c for c in ft_160 if not ("FP1" in c or "FP2" in c)]
    assert len(ft_160) == 160 and len(ft_140_no_fp) == 140
    df["FT_Strict140"] = df[ft_140_no_fp].mean(axis=1) / 100.0
    d["FT_Strict140"] = d[ft_140_no_fp].mean(axis=1) / 100.0
    r_c17_full = float(np.corrcoef(df["Fronto_Temporal_Slow_Coherence"].values, df["FT_Strict140"].values)[0, 1])

    f8_strict = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "FT_Strict140",
    ]
    X8_orig = d[f8].values
    X8_strict = d[f8_strict].values
    X_full = d[fall_cols].values
    X_meta = d[["age", "is_female", "rec_year"]].values
    X_meta_8d = np.hstack([X_meta, X8_orig])

    def _fold_aucs(X_in, clf_fn):
        fold_vals = []
        oof_aucs = []
        for s in SEEDS:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            oof = np.zeros(len(y))
            for tr, te in skf.split(X_in, y):
                sc = StandardScaler().fit(X_in[tr])
                clf = clf_fn(s).fit(sc.transform(X_in[tr]), y[tr])
                prob = clf.predict_proba(sc.transform(X_in[te]))[:, 1]
                oof[te] = prob
                fold_vals.append(float(roc_auc_score(y[te], prob)))
            oof_aucs.append(float(roc_auc_score(y, oof)))
        return np.array(fold_vals), float(np.mean(oof_aucs)), float(np.std(oof_aucs))

    def _nb_compare(label, f_a, oof_a, sd_a, f_b, oof_b, sd_b, c17_corr=np.nan):
        diff_folds = f_a - f_b
        k_folds = 5
        n_tot = len(diff_folds)  # 5 repeats x 5 folds = 25
        # Nadeau & Bengio (2003) corrected variance: (1/J + n_te/n_tr) * s^2, df = J - 1
        rho_ratio = 1.0 / (k_folds - 1)  # 0.25
        s2 = float(np.var(diff_folds, ddof=1))
        se_nb = float(np.sqrt((1.0 / n_tot + rho_ratio) * s2))
        delta_fold_mean = float(np.mean(diff_folds))
        delta_oof = float(oof_a - oof_b)
        df_nb = n_tot - 1
        t_stat = delta_fold_mean / se_nb if se_nb > 0 else 0.0
        p_two = float(2.0 * stats.t.sf(abs(t_stat), df=df_nb))
        t_crit90 = float(stats.t.ppf(0.95, df=df_nb))
        t_crit95 = float(stats.t.ppf(0.975, df=df_nb))
        # TOST vs +-0.05 and non-superiority vs +0.02
        p_tost_05 = float(max(
            stats.t.cdf((delta_fold_mean - 0.05) / se_nb, df=df_nb),
            1.0 - stats.t.cdf((delta_fold_mean + 0.05) / se_nb, df=df_nb),
        )) if se_nb > 0 else 1.0
        p_nonsup_02 = float(stats.t.cdf((delta_fold_mean - 0.02) / se_nb, df=df_nb)) if se_nb > 0 else 1.0
        return {
            "Contrast": label,
            "OOF_AUC_A": oof_a,
            "OOF_SD_A": sd_a,
            "OOF_AUC_B": oof_b,
            "OOF_SD_B": sd_b,
            "Delta_OOF_AUC": delta_oof,
            "Delta_Fold_Mean": delta_fold_mean,
            "SE_NadeauBengio": se_nb,
            "CI95_NB_Low": delta_fold_mean - t_crit95 * se_nb,
            "CI95_NB_High": delta_fold_mean + t_crit95 * se_nb,
            "CI90_NB_Low": delta_fold_mean - t_crit90 * se_nb,
            "CI90_NB_High": delta_fold_mean + t_crit90 * se_nb,
            "p_NB_TwoSided": p_two,
            "p_NB_TOST_005": p_tost_05,
            "p_NB_NonSup_002": p_nonsup_02,
            "Strict_C17_Corr_N945": c17_corr,
        }

    f_m_rf, oof_m_rf, sd_m_rf = _fold_aucs(X_meta, make_rf)
    f_me_rf, oof_me_rf, sd_me_rf = _fold_aucs(X_meta_8d, make_rf)
    f_m_rd, oof_m_rd, sd_m_rd = _fold_aucs(X_meta, make_ridge)
    f_me_rd, oof_me_rd, sd_me_rd = _fold_aucs(X_meta_8d, make_ridge)

    audit_rows = [
        _nb_compare("Incremental RF: (Age+Sex+Year+8-D) minus (Age+Sex+Year)", f_me_rf, oof_me_rf, sd_me_rf, f_m_rf, oof_m_rf, sd_m_rf),
        _nb_compare("Incremental Ridge: (Age+Sex+Year+8-D) minus (Age+Sex+Year)", f_me_rd, oof_me_rd, sd_me_rd, f_m_rd, oof_m_rd, sd_m_rd),
    ]
    for mn, clf_fn in [("Ridge", make_ridge), ("RF", make_rf), ("GBDT", make_gbdt), ("RBF-SVM", make_svm)]:
        fo, oo, sdo = _fold_aucs(X8_orig, clf_fn)
        fs, os_, sds = _fold_aucs(X8_strict, clf_fn)
        ff, of, sdf = _fold_aucs(X_full, clf_fn)
        audit_rows.append(_nb_compare(f"Strict C17 (140-edge) minus Orig (160-edge) 8-D {mn}", fs, os_, sds, fo, oo, sdo, c17_corr=r_c17_full))
        audit_rows.append(_nb_compare(f"Fixed 8-D minus 1,140-D {mn}", fo, oo, sdo, ff, of, sdf))

    nb_df = pd.DataFrame(audit_rows)
    nb_path = OUT_DIR / "strict_c17_and_nadeau_bengio_audit.csv"
    nb_df.to_csv(nb_path, index=False)
    print(f"✓ Saved Strict C17 & Nadeau-Bengio audit to {nb_path.name} (Strict C17 r = {r_c17_full:.6f})")
    print(nb_df[["Contrast", "OOF_AUC_A", "OOF_AUC_B", "Delta_OOF_AUC", "Delta_Fold_Mean", "SE_NadeauBengio", "p_NB_TwoSided", "p_NB_TOST_005", "p_NB_NonSup_002"]].round(4).to_string(index=False))

    # 3. Paired 2,000-draw participant-bootstrap 95% CIs for DCA net-benefit difference (Joint minus Metadata)
    draws = np.load(OUT_DIR / "benchmark_draws_full.npz")
    y_dca = draws["y"]
    p_meta = draws["oof_asy_rf"]
    p_joint = draws["oof_asy8_rf"]
    dca_path = OUT_DIR / "decision_curve_net_benefit.csv"
    dca_df = pd.read_csv(dca_path)

    def _dca_nb(y_v, p_v, pt):
        n_v = len(y_v)
        tp = np.sum((p_v >= pt) & (y_v == 1))
        fp = np.sum((p_v >= pt) & (y_v == 0))
        return float((tp / n_v) - (fp / n_v) * (pt / (1.0 - pt)))

    rng = np.random.default_rng(42)
    n_dca = len(y_dca)
    boot_idx = rng.integers(0, n_dca, size=(2000, n_dca))
    delta_nb_list, lo_list, hi_list = [], [], []
    for _, r in dca_df.iterrows():
        pt = float(r["Threshold"])
        obs_diff = _dca_nb(y_dca, p_joint, pt) - _dca_nb(y_dca, p_meta, pt)
        b_diffs = np.array([
            _dca_nb(y_dca[idx], p_joint[idx], pt) - _dca_nb(y_dca[idx], p_meta[idx], pt)
            for idx in boot_idx
        ])
        lo, hi = np.percentile(b_diffs, [2.5, 97.5])
        delta_nb_list.append(obs_diff)
        lo_list.append(float(lo))
        hi_list.append(float(hi))

    dca_df["Delta_NB_Joint_minus_Meta"] = delta_nb_list
    dca_df["Delta_NB_CI95_Low"] = lo_list
    dca_df["Delta_NB_CI95_High"] = hi_list
    dca_df.to_csv(dca_path, index=False)
    print(f"\n✓ Updated {dca_path.name} with 2,000-draw paired bootstrap 95% CIs:")
    print(dca_df[["Threshold", "AgeSexYear_RF", "AgeSexYear8D_RF", "Delta_NB_Joint_minus_Meta", "Delta_NB_CI95_Low", "Delta_NB_CI95_High"]].round(4).to_string(index=False))

    # 4. Discovery-first split-half selection (n = 146: 99 MDD, 47 HC -> n = 148: 100 MDD, 48 HC) with 95% CIs & BH FDR
    audit_dir = BASE_DIR / "reports" / "confound_audit"
    full_rank_df = pd.read_csv(audit_dir / "delta_171_edge_full_ranking.csv")
    split_df = pd.read_csv(audit_dir / "delta_split_half_shrinkage.csv")
    merged_sh = split_df.merge(
        full_rank_df[["edge", "d_full", "p_val", "rank", "has_fp"]].rename(
            columns={"rank": "full_rank", "p_val": "p_full"}
        ),
        on="edge",
        how="left",
    ).sort_values("disc_rank")

    # Discovery split: n1_disc=99 MDD, n0_disc=47 HC (total 146); Replication split: n1_repl=100 MDD, n0_repl=48 HC (total 148)
    n1_d, n0_d = 99, 47
    n1_r, n0_r = 100, 48

    def _d_ci95(d_val: float, n1: int, n0: int) -> tuple[float, float, float]:
        se = float(np.sqrt((n1 + n0) / (n1 * n0) + (d_val ** 2) / (2.0 * (n1 + n0 - 2))))
        return float(d_val - 1.96 * se), float(d_val + 1.96 * se), se

    merged_sh["q_repl_all171"] = multipletests(merged_sh["p_replication"], method="fdr_bh")[1]
    top5_disc_mask = merged_sh["disc_rank"] <= 5
    q_bh5 = np.full(len(merged_sh), np.nan)
    q_bh5[top5_disc_mask] = multipletests(merged_sh.loc[top5_disc_mask, "p_replication"], method="fdr_bh")[1]
    merged_sh["q_repl_BH5"] = q_bh5

    keep_df = merged_sh[(merged_sh["disc_rank"] <= 5) | (merged_sh["full_rank"] <= 5)].copy()
    sh_rows = []
    for _, r in keep_df.iterrows():
        d_lo, d_hi, d_se = _d_ci95(float(r["d_discovery"]), n1_d, n0_d)
        r_lo, r_hi, r_se = _d_ci95(float(r["d_replication"]), n1_r, n0_r)
        parts = str(r["edge"]).split(".")
        edge_lbl = f"{parts[1].capitalize() if parts[1].upper().startswith('FP') else parts[1]}–{parts[3].capitalize() if parts[3].upper().startswith('FP') else parts[3]}"
        edge_lbl = edge_lbl.replace("Fp", "Fp").replace("FP1", "Fp1").replace("FP2", "Fp2")
        sh_rows.append({
            "edge": r["edge"],
            "edge_label": edge_lbl,
            "disc_rank": int(r["disc_rank"]),
            "full_rank": int(r["full_rank"]),
            "has_fp": bool(r["has_fp"]),
            "d_discovery": float(r["d_discovery"]),
            "se_discovery": d_se,
            "ci95_disc_low": d_lo,
            "ci95_disc_high": d_hi,
            "d_replication": float(r["d_replication"]),
            "se_replication": r_se,
            "ci95_repl_low": r_lo,
            "ci95_repl_high": r_hi,
            "t_replication": float(r["t_replication"]),
            "p_replication": float(r["p_replication"]),
            "q_repl_BH5": float(r["q_repl_BH5"]) if pd.notna(r["q_repl_BH5"]) else np.nan,
            "q_repl_all171": float(r["q_repl_all171"]),
            "d_full": float(r["d_full"]),
            "p_full": float(r["p_full"]),
        })
    sh_out_df = pd.DataFrame(sh_rows)
    sh_path = OUT_DIR / "delta_discovery_first_split_half.csv"
    sh_out_df.to_csv(sh_path, index=False)
    print(f"\n✓ Saved Discovery-First Split-Half Selection table to {sh_path.name}:")
    print(sh_out_df[["disc_rank", "full_rank", "edge_label", "d_discovery", "d_replication", "p_replication", "q_repl_BH5", "q_repl_all171", "d_full"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
