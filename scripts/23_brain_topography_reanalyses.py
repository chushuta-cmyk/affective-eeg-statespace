#!/usr/bin/env python3
"""
scripts/23_brain_topography_reanalyses.py
-----------------------------------------
Phase 1 targeted re-analyses for Brain Topography submission:
1. Part-whole-free Leave-Target-Out (LTO) global broadband power ANCOVA
   across all 11 clinical disorders vs. Healthy Controls (N = 945 imputed,
   N = 919 complete-case, and N_2013_2018 common acquisition window where HC exist)
   plus +Year adjustment, across Central Beta, Frontocentral High Beta,
   Posterior Alpha, Frontal Midline Theta (5-lead), and 17-ch Spectral Tilt.
2. Education + IQ incremental classification sensitivity (N = 266 MDD vs. BD,
   with IterativeImputer + StandardScaler strictly inside every CV training fold;
   plus N = 262 complete-case sensitivity), reporting 5x5 CV ROC-AUC, PR-AUC,
   Brier, DCA NB @ pt = 0.25, 2,000-draw participant bootstrap contrasts, and
   25-fold Nadeau-Bengio tests.
3. Explicit Temporal Validation sensitivity: Leave-One-Year-Out (LOYO) CV and
   Rolling Forward-Chaining chronological splits (<=2014 -> >=2015, <=2015 -> >=2016,
   <=2016 -> >=2017) comparing Recording Year metadata, 8-D EEG, 1,140-D Full Space,
   and joint Metadata + EEG models.
4. Exact covariate missingness audit across all 12 diagnostic categories.
"""

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import glob
import hashlib
import importlib.util
import itertools
import sys
import warnings
from pathlib import Path
from joblib import Parallel, delayed
import mne
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "audit02c", BASE_DIR / "scripts" / "02c_comprehensive_audit_and_benchmarking.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

SEEDS = [42, 100, 2023, 7, 999]
N_BOOT = 2000


def _dca_nb(y_true: np.ndarray, p_pred: np.ndarray, pt: float = 0.25) -> float:
    n = len(y_true)
    tp = np.sum((p_pred >= pt) & (y_true == 1))
    fp = np.sum((p_pred >= pt) & (y_true == 0))
    return float((tp / n) - (fp / n) * (pt / (1.0 - pt)))


def _oof_5x5_with_fold_impute(
    df_sub: pd.DataFrame,
    feat_cols: list[str],
    y: np.ndarray,
    clf_fn,
    impute_cols: list[str] | None = None,
):
    """Run 5 repeats x 5-fold stratified CV fitting imputer & scaler strictly inside training folds."""
    fold_aucs = []
    oof_repeats = []
    X_raw_df = df_sub[feat_cols].copy()
    imp_idx = [feat_cols.index(c) for c in (impute_cols or []) if c in feat_cols]

    for s in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X_raw_df, y):
            X_tr = X_raw_df.iloc[tr].to_numpy(dtype=float).copy()
            X_te = X_raw_df.iloc[te].to_numpy(dtype=float).copy()
            if imp_idx:
                imp = IterativeImputer(random_state=42, max_iter=20)
                X_tr[:, imp_idx] = imp.fit_transform(X_tr[:, imp_idx])
                X_te[:, imp_idx] = imp.transform(X_te[:, imp_idx])
            sc = StandardScaler().fit(X_tr)
            clf = clf_fn(s).fit(sc.transform(X_tr), y[tr])
            prob = clf.predict_proba(sc.transform(X_te))[:, 1]
            oof[te] = prob
            fold_aucs.append(float(roc_auc_score(y[te], prob)))
        oof_repeats.append(oof)
    P = np.stack(oof_repeats)
    return P, np.array(fold_aucs)


def _paired_boot_and_nb(P_a: np.ndarray, f_a: np.ndarray, P_b: np.ndarray, f_b: np.ndarray, y: np.ndarray):
    oof_a = float(np.mean([roc_auc_score(y, p) for p in P_a]))
    oof_b = float(np.mean([roc_auc_score(y, p) for p in P_b]))
    delta_oof = oof_a - oof_b

    rng = np.random.default_rng(123)
    b_diffs = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y):
                break
        auc_a_b = np.mean([roc_auc_score(y[idx], p[idx]) for p in P_a])
        auc_b_b = np.mean([roc_auc_score(y[idx], p[idx]) for p in P_b])
        b_diffs[b] = auc_a_b - auc_b_b
    boot_lo, boot_hi = np.percentile(b_diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value relative to zero
    p_boot = float(2.0 * min(np.mean(b_diffs <= 0.0), np.mean(b_diffs >= 0.0)))
    p_boot = min(max(p_boot, 1.0 / (N_BOOT + 1)), 1.0)

    # Nadeau & Bengio (2003) 25-fold variance correction (J = 25, df = 24, n_te/n_tr = 0.25)
    diff_f = f_a - f_b
    n_tot = len(diff_f)
    s2 = float(np.var(diff_f, ddof=1))
    se_nb = float(np.sqrt((1.0 / n_tot + 0.25) * s2))
    delta_fold = float(np.mean(diff_f))
    df_nb = n_tot - 1
    t_stat = delta_fold / se_nb if se_nb > 0 else 0.0
    p_nb = float(2.0 * stats.t.sf(abs(t_stat), df=df_nb))
    t_crit95 = float(stats.t.ppf(0.975, df=df_nb))
    p_tost_05 = float(max(
        stats.t.cdf((delta_fold - 0.05) / se_nb, df=df_nb),
        1.0 - stats.t.cdf((delta_fold + 0.05) / se_nb, df=df_nb),
    )) if se_nb > 0 else 1.0
    p_nonsup_02 = float(stats.t.cdf((delta_fold - 0.02) / se_nb, df=df_nb)) if se_nb > 0 else 1.0

    return {
        "Delta_OOF_AUC": delta_oof,
        "Boot_CI95_Low": float(boot_lo),
        "Boot_CI95_High": float(boot_hi),
        "p_boot": p_boot,
        "Delta_Fold_Mean": delta_fold,
        "SE_NB": se_nb,
        "NB_CI95_Low": delta_fold - t_crit95 * se_nb,
        "NB_CI95_High": delta_fold + t_crit95 * se_nb,
        "p_NB": p_nb,
        "p_NB_TOST_005": p_tost_05,
        "p_NB_NonSup_002": p_nonsup_02,
    }


def _single_model_boot_metrics(P: np.ndarray, y: np.ndarray):
    aucs = [roc_auc_score(y, p) for p in P]
    praucs = [auc(*precision_recall_curve(y, p)[1::-1]) for p in P]
    briers = [brier_score_loss(y, p) for p in P]
    p_mean = P.mean(axis=0)
    nb_25 = _dca_nb(y, p_mean, 0.25)

    rng = np.random.default_rng(123)
    b_aucs = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y):
                break
        b_aucs[b] = np.mean([roc_auc_score(y[idx], p[idx]) for p in P])
    lo, hi = np.percentile(b_aucs, [2.5, 97.5])
    return {
        "Mean_AUC": float(np.mean(aucs)),
        "SD_AUC": float(np.std(aucs)),
        "CI95_Low": float(lo),
        "CI95_High": float(hi),
        "PR_AUC": float(np.mean(praucs)),
        "Brier": float(np.mean(briers)),
        "DCA_NB_025": nb_25,
    }


def run_missingness_audit(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("1. EXACT COVARIATE & EEG MISSINGNESS AUDIT (N = 945)")
    print("=" * 72)
    rows = []
    for dis, sub in df_raw.groupby("specific.disorder", sort=False):
        n_edu = int(sub["education"].isna().sum())
        n_iq = int(sub["IQ"].isna().sum())
        n_both = int((sub["education"].isna() & sub["IQ"].isna()).sum())
        n_any = int((sub["education"].isna() | sub["IQ"].isna()).sum())
        rows.append({
            "Disorder": dis,
            "N": len(sub),
            "Missing_Edu": n_edu,
            "Missing_IQ": n_iq,
            "Missing_Both": n_both,
            "Missing_Any": n_any,
        })
    miss_df = pd.DataFrame(rows)
    print(miss_df.to_string(index=False))
    tot_any = int(miss_df["Missing_Any"].sum())
    mood_any = int(miss_df[miss_df["Disorder"].isin(["Depressive disorder", "Bipolar disorder"])]["Missing_Any"].sum())
    hc_any = int(miss_df[miss_df["Disorder"] == "Healthy control"]["Missing_Any"].sum())
    print(f"Total missing Edu/IQ rows: {tot_any} (Mood MDD/BD: {mood_any}; HC: {hc_any}; Other disorders: {tot_any - mood_any - hc_any})")


def run_ancova_lto_and_year_sensitivity(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("2. LTO GLOBAL POWER & YEAR / 2013-2018 COMMON-WINDOW ANCOVA SENSITIVITY")
    print("=" * 72)
    # Use identical extract_features (which runs IterativeImputer for ANCOVA), keeping complete-case mask separately
    cc_mask = df_raw["education"].notna() & df_raw["IQ"].notna()
    df = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df = audit.extract_features(df)
    dt = pd.to_datetime(df["eeg.date"], format="mixed")
    df["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    df["year_int"] = dt.dt.year
    df["complete_case"] = cc_mask.values

    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    assert len(ab_cols) == 114
    log_ab = np.log10(df[ab_cols].clip(lower=1e-6))
    df["Global_All114"] = log_ab.mean(axis=1)

    target_cols_map = {
        "Central_Beta": [c for c in ab_cols if ("beta" in c and "highbeta" not in c) and any(ch in c for ch in ["C3", "Cz", "C4"])],
        "High_Beta": [c for c in ab_cols if "highbeta" in c and any(ch in c for ch in ["F3", "Fz", "F4", "C3", "Cz", "C4"])],
        "Posterior_Alpha": [c for c in ab_cols if "alpha" in c and any(ch in c for ch in ["P3", "Pz", "P4", "O1", "O2"])],
        "Frontal_Theta_NoFp": [c for c in ab_cols if "theta" in c and any(ch in c for ch in ["F7", "F3", "Fz", "F4", "F8"])],
        "Spectral_Tilt_17ch": [],  # Spans all 17 non-polar channels across 5 bands; uses Global_All114
    }
    assert len(target_cols_map["Central_Beta"]) == 3
    assert len(target_cols_map["High_Beta"]) == 6
    assert len(target_cols_map["Posterior_Alpha"]) == 5
    assert len(target_cols_map["Frontal_Theta_NoFp"]) == 5

    lto_corrs = {}
    for mk, excl in target_cols_map.items():
        if excl:
            rem = [c for c in ab_cols if c not in excl]
            df[f"Global_LTO_{mk}"] = log_ab[rem].mean(axis=1)
            lto_corrs[mk] = float(df["Global_All114"].corr(df[f"Global_LTO_{mk}"]))
        else:
            df[f"Global_LTO_{mk}"] = df["Global_All114"]
            lto_corrs[mk] = 1.0
    print("Correlation r(Global_All114, Global_LTO):", {k: round(v, 6) for k, v in lto_corrs.items()})

    dis_list = [g for g in df["specific.disorder"].unique() if g != "Healthy control"]
    windows = [
        ("All_945", df),
        ("Window_2013_2018", df[(df["year_int"] >= 2013) & (df["year_int"] <= 2018)].copy()),
        ("CompleteCase_919", df[df["complete_case"]].copy()),
    ]

    all_rows = []
    for win_name, d_win in windows:
        for mk in target_cols_map:
            lto_col = f"Global_LTO_{mk}"
            sub_rows = []
            for g in dis_list:
                sub = d_win[d_win["specific.disorder"].isin([g, "Healthy control"])].copy()
                sub["tgt"] = (sub["specific.disorder"] == g).astype(int)
                n_case = int((sub["tgt"] == 1).sum())
                n_ctrl = int((sub["tgt"] == 0).sum())

                m1 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
                m2_all = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + Global_All114", data=sub).fit()
                m2_lto = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {lto_col}", data=sub).fit()
                m1_yr = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + rec_year", data=sub).fit()
                m2_lto_yr = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {lto_col} + rec_year", data=sub).fit()

                def _stat(mod):
                    d_v = float(2.0 * mod.tvalues["tgt"] / np.sqrt(mod.df_resid))
                    p_v = float(mod.pvalues["tgt"])
                    return d_v, p_v

                d_m1, p_m1 = _stat(m1)
                d_all, p_all = _stat(m2_all)
                d_lto, p_lto = _stat(m2_lto)
                d_m1y, p_m1y = _stat(m1_yr)
                d_ltoy, p_ltoy = _stat(m2_lto_yr)
                sub_rows.append({
                    "Window": win_name,
                    "Disorder": "Obsessive-Compulsive Disorder" if "compulsitve" in g else g,
                    "Reference": "Healthy control",
                    "Marker": mk,
                    "N_Case": n_case,
                    "N_Ref": n_ctrl,
                    "r_GlobalAll_vs_LTO": lto_corrs[mk],
                    "d_M1_Demog": d_m1, "p_M1_Demog": p_m1,
                    "d_M2_All114": d_all, "p_M2_All114": p_all,
                    "d_M2_LTO": d_lto, "p_M2_LTO": p_lto,
                    "d_M1_PlusYear": d_m1y, "p_M1_PlusYear": p_m1y,
                    "d_M2_LTO_PlusYear": d_ltoy, "p_M2_LTO_PlusYear": p_ltoy,
                })
            # Compute 11-disorder BH FDR q11 within each Window x Marker
            tmp_df = pd.DataFrame(sub_rows)
            for pcol, qcol in [
                ("p_M1_Demog", "q11_M1_Demog"),
                ("p_M2_All114", "q11_M2_All114"),
                ("p_M2_LTO", "q11_M2_LTO"),
                ("p_M1_PlusYear", "q11_M1_PlusYear"),
                ("p_M2_LTO_PlusYear", "q11_M2_LTO_PlusYear"),
            ]:
                tmp_df[qcol] = multipletests(tmp_df[pcol], method="fdr_bh")[1]
            all_rows.append(tmp_df)

    # Also compute direct BD vs MDD (N = 266) contrast on key markers across All_945 & CompleteCase
    for win_name, d_win in [("MDD_vs_BD_266", df), ("MDD_vs_BD_CC262", df[df["complete_case"]].copy())]:
        sub = d_win[d_win["specific.disorder"].isin(["Bipolar disorder", "Depressive disorder"])].copy()
        sub["tgt"] = (sub["specific.disorder"] == "Bipolar disorder").astype(int)
        for mk in ["Central_Beta", "Spectral_Tilt_17ch", "High_Beta", "Posterior_Alpha"]:
            lto_col = f"Global_LTO_{mk}"
            m1 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
            m2_all = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + Global_All114", data=sub).fit()
            m2_lto = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {lto_col}", data=sub).fit()
            m1_yr = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + rec_year", data=sub).fit()
            m2_lto_yr = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {lto_col} + rec_year", data=sub).fit()
            all_rows.append(pd.DataFrame([{
                "Window": win_name,
                "Disorder": "Bipolar disorder",
                "Reference": "Depressive disorder",
                "Marker": mk,
                "N_Case": int((sub["tgt"] == 1).sum()),
                "N_Ref": int((sub["tgt"] == 0).sum()),
                "r_GlobalAll_vs_LTO": lto_corrs[mk],
                "d_M1_Demog": float(2.0 * m1.tvalues["tgt"] / np.sqrt(m1.df_resid)), "p_M1_Demog": float(m1.pvalues["tgt"]),
                "d_M2_All114": float(2.0 * m2_all.tvalues["tgt"] / np.sqrt(m2_all.df_resid)), "p_M2_All114": float(m2_all.pvalues["tgt"]),
                "d_M2_LTO": float(2.0 * m2_lto.tvalues["tgt"] / np.sqrt(m2_lto.df_resid)), "p_M2_LTO": float(m2_lto.pvalues["tgt"]),
                "d_M1_PlusYear": float(2.0 * m1_yr.tvalues["tgt"] / np.sqrt(m1_yr.df_resid)), "p_M1_PlusYear": float(m1_yr.pvalues["tgt"]),
                "d_M2_LTO_PlusYear": float(2.0 * m2_lto_yr.tvalues["tgt"] / np.sqrt(m2_lto_yr.df_resid)), "p_M2_LTO_PlusYear": float(m2_lto_yr.pvalues["tgt"]),
                "q11_M1_Demog": np.nan, "q11_M2_All114": np.nan, "q11_M2_LTO": np.nan,
                "q11_M1_PlusYear": np.nan, "q11_M2_LTO_PlusYear": np.nan,
            }]))

    res_df = pd.concat(all_rows, ignore_index=True)
    out_p = OUT_DIR / "ancova_lto_and_year_sensitivity.csv"
    res_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(res_df)} rows)")
    cb_view = res_df[(res_df["Marker"] == "Central_Beta") & (res_df["Window"].isin(["All_945", "Window_2013_2018"])) & (res_df["Disorder"].isin(["Bipolar disorder", "Depressive disorder", "Schizophrenia", "Posttraumatic stress disorder", "Alcohol use disorder"]))]
    print("\n--- Central Beta Summary (All_945 vs. Window_2013_2018) ---")
    print(cb_view[["Window", "Disorder", "d_M1_Demog", "q11_M1_Demog", "d_M2_All114", "q11_M2_All114", "d_M2_LTO", "q11_M2_LTO", "d_M2_LTO_PlusYear", "q11_M2_LTO_PlusYear"]].round(4).to_string(index=False))


def run_education_iq_incremental_audit(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("3. EDUCATION + IQ FOLD-NESTED INCREMENTAL CLASSIFICATION AUDIT (N = 266)")
    print("=" * 72)
    # Keep raw un-imputed education & IQ for strictly fold-nested CV imputation!
    raw_edu = df_raw["education"].copy()
    raw_iq = df_raw["IQ"].copy()
    raw_age = df_raw["age"].copy()

    df_feat = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df_feat = audit.extract_features(df_feat)
    df_feat["education_raw"] = raw_edu.values
    df_feat["IQ_raw"] = raw_iq.values
    df_feat["age_raw"] = raw_age.values
    df_feat["is_female"] = (df_feat["sex"] == "F").astype(float)
    dt = pd.to_datetime(df_feat["eeg.date"], format="mixed")
    df_feat["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25

    mood = df_feat[df_feat["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (mood["specific.disorder"] == "Bipolar disorder").astype(int).values

    # Exact raw SMDs between BD and MDD on Education and IQ
    for lbl, col in [("Education", "education_raw"), ("WAIS_IQ", "IQ_raw")]:
        v_bd = mood.loc[y == 1, col].dropna()
        v_mdd = mood.loc[y == 0, col].dropna()
        sp = np.sqrt(((len(v_bd) - 1) * v_bd.var(ddof=1) + (len(v_mdd) - 1) * v_mdd.var(ddof=1)) / (len(v_bd) + len(v_mdd) - 2))
        smd = float((v_bd.mean() - v_mdd.mean()) / sp)
        p_t = float(stats.ttest_ind(v_bd, v_mdd, equal_var=False).pvalue)
        print(f"Mood covariate balance {lbl}: BD={v_bd.mean():.2f}±{v_bd.std(ddof=1):.2f} (n={len(v_bd)}) vs MDD={v_mdd.mean():.2f}±{v_mdd.std(ddof=1):.2f} (n={len(v_mdd)}) -> SMD={smd:+.3f}, p={p_t:.4f}")

    f8 = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence",
    ]
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)

    specs = [
        ("Age+Sex+Year", ["age_raw", "is_female", "rec_year"], None),
        ("Age+Sex+Year+Edu", ["age_raw", "is_female", "rec_year", "education_raw"], None),
        ("Age+Sex+Year+Edu+8-D", ["age_raw", "is_female", "rec_year", "education_raw"] + f8, "Age+Sex+Year+Edu"),
        ("Age+Sex+Year+Edu+IQ", ["age_raw", "is_female", "rec_year", "education_raw", "IQ_raw"], None),
        ("Age+Sex+Year+Edu+IQ+8-D", ["age_raw", "is_female", "rec_year", "education_raw", "IQ_raw"] + f8, "Age+Sex+Year+Edu+IQ"),
    ]

    rows = []
    # Run N = 266 fold-nested imputation AND N = 262 complete-case check
    mood_cc = mood[mood["education_raw"].notna() & mood["IQ_raw"].notna()].copy().reset_index(drop=True)
    y_cc = (mood_cc["specific.disorder"] == "Bipolar disorder").astype(int).values

    for cohort_lbl, df_use, y_use in [("Full_N266_FoldImputed", mood, y), ("CompleteCase_N262", mood_cc, y_cc)]:
        for mod_lbl, clf_fn in [("RF", make_rf), ("Ridge", make_ridge)]:
            cache = {}
            for sp_lbl, cols, ref_lbl in specs:
                P, folds = _oof_5x5_with_fold_impute(
                    df_use, cols, y_use, clf_fn, impute_cols=["age_raw", "education_raw", "IQ_raw"]
                )
                cache[sp_lbl] = (P, folds)
                sm = _single_model_boot_metrics(P, y_use)
                if ref_lbl is not None:
                    P_ref, f_ref = cache[ref_lbl]
                    cmp = _paired_boot_and_nb(P, folds, P_ref, f_ref, y_use)
                    # Paired DCA NB diff at pt = 0.25
                    p_joint_m, p_ref_m = P.mean(axis=0), P_ref.mean(axis=0)
                    obs_dnb = _dca_nb(y_use, p_joint_m, 0.25) - _dca_nb(y_use, p_ref_m, 0.25)
                    rng_nb = np.random.default_rng(42)
                    idx_nb = rng_nb.integers(0, len(y_use), size=(N_BOOT, len(y_use)))
                    b_dnb = np.array([
                        _dca_nb(y_use[ii], p_joint_m[ii], 0.25) - _dca_nb(y_use[ii], p_ref_m[ii], 0.25)
                        for ii in idx_nb
                    ])
                    dnb_lo, dnb_hi = np.percentile(b_dnb, [2.5, 97.5])
                else:
                    cmp = {k: np.nan for k in ["Delta_OOF_AUC", "Boot_CI95_Low", "Boot_CI95_High", "p_boot", "Delta_Fold_Mean", "SE_NB", "NB_CI95_Low", "NB_CI95_High", "p_NB", "p_NB_TOST_005", "p_NB_NonSup_002"]}
                    obs_dnb, dnb_lo, dnb_hi = np.nan, np.nan, np.nan

                rows.append({
                    "Cohort_Regime": cohort_lbl,
                    "N": len(y_use),
                    "Feature_Set": sp_lbl,
                    "Model": mod_lbl,
                    "Reference_Comparator": ref_lbl or "",
                    **sm,
                    **cmp,
                    "Delta_NB_025": obs_dnb,
                    "Delta_NB_025_CI95_Low": float(dnb_lo) if np.isfinite(dnb_lo) else np.nan,
                    "Delta_NB_025_CI95_High": float(dnb_hi) if np.isfinite(dnb_hi) else np.nan,
                })

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "education_iq_incremental_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(out_df)} rows)")
    print(out_df[out_df["Cohort_Regime"] == "Full_N266_FoldImputed"][["Feature_Set", "Model", "Mean_AUC", "SD_AUC", "CI95_Low", "CI95_High", "DCA_NB_025", "Delta_OOF_AUC", "p_boot", "p_NB"]].round(4).to_string(index=False))


def run_temporal_validation_sensitivity(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("4. TEMPORAL VALIDATION SENSITIVITY (LOYO & ROLLING FORWARD-CHAINING)")
    print("=" * 72)
    df_feat = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df_feat = audit.extract_features(df_feat)
    df_feat["is_female"] = (df_feat["sex"] == "F").astype(float)
    dt = pd.to_datetime(df_feat["eeg.date"], format="mixed")
    df_feat["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    df_feat["year_int"] = dt.dt.year

    mood = df_feat[df_feat["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (mood["specific.disorder"] == "Bipolar disorder").astype(int).values
    yrs = mood["year_int"].values

    ab_cols = [c for c in mood.columns if c.startswith("AB.")]
    coh_cols = [c for c in mood.columns if c.startswith("COH.")]
    fall_cols = ab_cols + coh_cols
    f8 = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence",
    ]

    make_rf = lambda: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    make_ridge = lambda: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=42)

    feature_sets = [
        ("Recording Year", ["rec_year"]),
        ("Age+Sex+Year", ["age", "is_female", "rec_year"]),
        ("8-D EEG", f8),
        ("Age+Sex+Year+8-D", ["age", "is_female", "rec_year"] + f8),
        ("1,140-D Full Space", fall_cols),
    ]

    def _boot_ci_single(y_t, p_t):
        rng = np.random.default_rng(123)
        vals = []
        for _ in range(N_BOOT):
            while True:
                ii = rng.integers(0, len(y_t), len(y_t))
                if 0 < y_t[ii].sum() < len(y_t):
                    break
            vals.append(roc_auc_score(y_t[ii], p_t[ii]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    rows = []
    # A. Leave-One-Year-Out (LOYO): pooled OOF across all 266 cases + per-year mean for years with >= 4 BD cases
    for mod_lbl, clf_factory in [("RF", make_rf), ("Ridge", make_ridge)]:
        for fs_lbl, cols in feature_sets:
            X = mood[cols].to_numpy(dtype=float)
            oof = np.zeros(len(y))
            per_yr_aucs = []
            for yr in sorted(np.unique(yrs)):
                tr, te = yrs != yr, yrs == yr
                sc = StandardScaler().fit(X[tr])
                clf = clf_factory().fit(sc.transform(X[tr]), y[tr])
                prob = clf.predict_proba(sc.transform(X[te]))[:, 1]
                oof[te] = prob
                if y[te].sum() >= 4 and (len(y[te]) - y[te].sum()) >= 4:
                    per_yr_aucs.append(float(roc_auc_score(y[te], prob)))
            auc_pool = float(roc_auc_score(y, oof))
            lo, hi = _boot_ci_single(y, oof)
            rows.append({
                "Scheme": "LOYO_Pooled_OOF",
                "Feature_Set": fs_lbl,
                "Model": mod_lbl,
                "Train_Window": "7 of 8 years",
                "Test_Window": "Held-out year (2011-2018)",
                "N_Train": int(len(y)),
                "N_Test": int(len(y)),
                "BD_Test": int(y.sum()),
                "ROC_AUC": auc_pool,
                "CI95_Low": lo,
                "CI95_High": hi,
                "Macro_PerYear_AUC_Ge4BD": float(np.mean(per_yr_aucs)),
            })

            # B. Rolling Forward-Chaining chronological splits
            for cut_yr, tr_lbl, te_lbl in [
                (2014, "2011-2014", "2015-2018"),
                (2015, "2011-2015", "2016-2018"),
                (2016, "2011-2016", "2017-2018"),
            ]:
                tr, te = yrs <= cut_yr, yrs > cut_yr
                sc = StandardScaler().fit(X[tr])
                clf = clf_factory().fit(sc.transform(X[tr]), y[tr])
                prob = clf.predict_proba(sc.transform(X[te]))[:, 1]
                auc_fwd = float(roc_auc_score(y[te], prob))
                lo_f, hi_f = _boot_ci_single(y[te], prob)
                rows.append({
                    "Scheme": f"Forward_{te_lbl}",
                    "Feature_Set": fs_lbl,
                    "Model": mod_lbl,
                    "Train_Window": tr_lbl,
                    "Test_Window": te_lbl,
                    "N_Train": int(tr.sum()),
                    "N_Test": int(te.sum()),
                    "BD_Test": int(y[te].sum()),
                    "ROC_AUC": auc_fwd,
                    "CI95_Low": lo_f,
                    "CI95_High": hi_f,
                    "Macro_PerYear_AUC_Ge4BD": np.nan,
                })

    tv_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "temporal_validation_sensitivity.csv"
    tv_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(tv_df)} rows)")
    print(tv_df[tv_df["Model"] == "RF"][["Scheme", "Feature_Set", "N_Test", "BD_Test", "ROC_AUC", "CI95_Low", "CI95_High", "Macro_PerYear_AUC_Ge4BD"]].round(4).to_string(index=False))


def _pr_auc_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, prob)
    return float(auc(rec, prec))


def _oof_5x5_pr(X: np.ndarray, y: np.ndarray, clf_fn):
    oof_repeats = []
    fold_prs = []
    for s in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = clf_fn(s).fit(sc.transform(X[tr]), y[tr])
            prob = clf.predict_proba(sc.transform(X[te]))[:, 1]
            oof[te] = prob
            fold_prs.append(_pr_auc_score(y[te], prob))
        oof_repeats.append(oof)
    return np.stack(oof_repeats), np.array(fold_prs, dtype=float)


def _paired_pr_contrast(P_a: np.ndarray, f_a: np.ndarray, P_b: np.ndarray, f_b: np.ndarray, y: np.ndarray):
    pr_a = float(np.mean([_pr_auc_score(y, p) for p in P_a]))
    pr_b = float(np.mean([_pr_auc_score(y, p) for p in P_b]))
    delta_pr = pr_a - pr_b

    rng = np.random.default_rng(123)
    b_diffs = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y):
                break
        pa_b = np.mean([_pr_auc_score(y[idx], p[idx]) for p in P_a])
        pb_b = np.mean([_pr_auc_score(y[idx], p[idx]) for p in P_b])
        b_diffs[b] = pa_b - pb_b
    boot_lo, boot_hi = np.percentile(b_diffs, [2.5, 97.5])
    p_boot = float(2.0 * min(np.mean(b_diffs <= 0.0), np.mean(b_diffs >= 0.0)))
    p_boot = min(max(p_boot, 1.0 / (N_BOOT + 1)), 1.0)

    diff_f = f_a - f_b
    n_tot = len(diff_f)
    s2 = float(np.var(diff_f, ddof=1))
    se_nb = float(np.sqrt((1.0 / n_tot + 0.25) * s2))
    delta_fold = float(np.mean(diff_f))
    df_nb = n_tot - 1
    t_stat = delta_fold / se_nb if se_nb > 0 else 0.0
    p_nb = float(2.0 * stats.t.sf(abs(t_stat), df=df_nb))
    t_crit95 = float(stats.t.ppf(0.975, df=df_nb))

    return {
        "PR_AUC_A": pr_a,
        "PR_AUC_B": pr_b,
        "Delta_PR_AUC": delta_pr,
        "Boot_CI95_Low": float(boot_lo),
        "Boot_CI95_High": float(boot_hi),
        "p_boot": p_boot,
        "Delta_Fold_PR": delta_fold,
        "SE_NB": se_nb,
        "CI95_NB_Low": delta_fold - t_crit95 * se_nb,
        "CI95_NB_High": delta_fold + t_crit95 * se_nb,
        "p_NB": p_nb,
        "PR_AUC_RepeatMean_A": _pr_auc_score(y, P_a.mean(axis=0)),
        "PR_AUC_RepeatMean_B": _pr_auc_score(y, P_b.mean(axis=0)),
    }


def run_pr_auc_paired_contrast_audit(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("5. PAIRED PR-AUC BOOTSTRAP & NADEAU-BENGIO CONTRAST AUDIT (N = 266)")
    print("=" * 72)
    df_feat = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df_feat = audit.extract_features(df_feat)
    ab_cols = [c for c in df_feat.columns if c.startswith("AB.")]
    coh_cols = [c for c in df_feat.columns if c.startswith("COH.")]
    fall_cols = ab_cols + coh_cols

    mood = df_feat[df_feat["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (mood["specific.disorder"] == "Bipolar disorder").astype(int).values
    mood["is_female"] = (mood["sex"] == "F").astype(int)
    dt = pd.to_datetime(mood["eeg.date"], format="mixed")
    mood["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25

    f8 = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence",
    ]
    X8, XA = mood[f8].values, mood[fall_cols].values
    XDY = mood[["age", "is_female", "rec_year"]].values
    XDYE = np.hstack([XDY, X8])

    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_svm = lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s)

    models = {}
    for label, Xm, clf_fn in [
        ("Age+Sex+Year RF", XDY, make_rf),
        ("Age+Sex+Year+8-D RF", XDYE, make_rf),
        ("Age+Sex+Year Ridge", XDY, make_ridge),
        ("Age+Sex+Year+8-D Ridge", XDYE, make_ridge),
        ("8-D RBF-SVM", X8, make_svm),
        ("1,140-D RBF-SVM", XA, make_svm),
        ("8-D RF", X8, make_rf),
        ("1,140-D RF", XA, make_rf),
        ("8-D Ridge", X8, make_ridge),
        ("1,140-D Ridge", XA, make_ridge),
    ]:
        models[label] = _oof_5x5_pr(Xm, y, clf_fn)

    contrasts = [
        ("IncrementalMetadata", "Age+Sex+Year+8-D RF vs. Age+Sex+Year RF", "Age+Sex+Year+8-D RF", "Age+Sex+Year RF"),
        ("IncrementalMetadata", "Age+Sex+Year+8-D Ridge vs. Age+Sex+Year Ridge", "Age+Sex+Year+8-D Ridge", "Age+Sex+Year Ridge"),
        ("WithinEstimator", "8-D RBF-SVM vs. 1,140-D RBF-SVM", "8-D RBF-SVM", "1,140-D RBF-SVM"),
        ("WithinEstimator", "8-D RF vs. 1,140-D RF", "8-D RF", "1,140-D RF"),
        ("WithinEstimator", "8-D Ridge vs. 1,140-D Ridge", "8-D Ridge", "1,140-D Ridge"),
    ]
    rows = []
    for fam, cname, ka, kb in contrasts:
        P_a, f_a = models[ka]
        P_b, f_b = models[kb]
        res = _paired_pr_contrast(P_a, f_a, P_b, f_b, y)
        res.update({"Family": fam, "Contrast": cname, "Model_A": ka, "Model_B": kb})
        rows.append(res)

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "pr_auc_paired_contrast_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(out_df)} rows)")
    print(out_df[["Contrast", "PR_AUC_A", "PR_AUC_B", "Delta_PR_AUC", "Boot_CI95_Low", "Boot_CI95_High", "p_boot", "p_NB"]].round(4).to_string(index=False))


def run_mumtaz_reference_interaction_audit():
    print("\n" + "=" * 72)
    print("6. MUMTAZ REFERENCE x DIAGNOSIS INTERACTION AUDIT (Fp1-Fz)")
    print("=" * 72)
    df = pd.read_csv(OUT_DIR / "mumtaz_edge_coherence_long.csv")
    df_fp = df[df["edge"] == "Fp1-Fz"].copy()

    def _cohen_d(a: np.ndarray, h: np.ndarray) -> float:
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(h) - 1) * h.var(ddof=1)) / (len(a) + len(h) - 2))
        return float((a.mean() - h.mean()) / sp)

    rows = []
    for regime_lbl, sub in [("Dedup_N56", df_fp[~df_fp["is_duplicate_sha256"]].copy()), ("Nominal_N58", df_fp.copy())]:
        piv = sub.pivot(index=["file", "group", "band"], columns="ref", values="coh").reset_index()
        piv["diff_CAR_minus_LE"] = piv["CAR"] - piv["LE"]
        for band in ["delta", "theta", "alpha", "beta", "gamma"]:
            b_df = piv[piv["band"] == band].copy()
            mdd = b_df[b_df["group"] == "MDD"]
            hc = b_df[b_df["group"] == "HC"]
            le_m, le_h = mdd["LE"].to_numpy(), hc["LE"].to_numpy()
            car_m, car_h = mdd["CAR"].to_numpy(), hc["CAR"].to_numpy()
            diff_m, diff_h = mdd["diff_CAR_minus_LE"].to_numpy(), hc["diff_CAR_minus_LE"].to_numpy()

            d_le = _cohen_d(le_m, le_h)
            _, p_le = stats.ttest_ind(le_m, le_h, equal_var=False)
            d_car = _cohen_d(car_m, car_h)
            _, p_car = stats.ttest_ind(car_m, car_h, equal_var=False)
            delta_d = d_car - d_le

            rng = np.random.default_rng(42)
            boot_dd = np.empty(N_BOOT, dtype=float)
            nm, nh = len(mdd), len(hc)
            for b in range(N_BOOT):
                im = rng.integers(0, nm, nm)
                ih = rng.integers(0, nh, nh)
                boot_dd[b] = _cohen_d(car_m[im], car_h[ih]) - _cohen_d(le_m[im], le_h[ih])
            ci_lo, ci_hi = np.percentile(boot_dd, [2.5, 97.5])
            p_boot_dd = float(2.0 * min(np.mean(boot_dd <= 0.0), np.mean(boot_dd >= 0.0)))
            p_boot_dd = min(max(p_boot_dd, 1.0 / (N_BOOT + 1)), 1.0)

            res_int = stats.ttest_ind(diff_m, diff_h, equal_var=False)
            t_int, p_int, df_int = float(res_int.statistic), float(res_int.pvalue), float(res_int.df)
            d_int = _cohen_d(diff_m, diff_h)
            rows.append({
                "Regime": regime_lbl,
                "Band": band,
                "Edge": "Fp1-Fz",
                "N_MDD": int(nm),
                "N_HC": int(nh),
                "d_LE": d_le,
                "p_LE": float(p_le),
                "d_CAR": d_car,
                "p_CAR": float(p_car),
                "Delta_d_CAR_minus_LE": delta_d,
                "Delta_d_BootCI95_Low": float(ci_lo),
                "Delta_d_BootCI95_High": float(ci_hi),
                "p_boot_Delta_d": p_boot_dd,
                "RefxDiag_d": d_int,
                "RefxDiag_Welch_t": t_int,
                "RefxDiag_Welch_df": df_int,
                "RefxDiag_Welch_p": p_int,
            })

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "mumtaz_reference_interaction_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(out_df)} rows)")
    print(out_df[out_df["Regime"] == "Dedup_N56"][["Band", "d_LE", "p_LE", "d_CAR", "p_CAR", "Delta_d_CAR_minus_LE", "RefxDiag_Welch_t", "RefxDiag_Welch_df", "RefxDiag_Welch_p"]].round(4).to_string(index=False))


def run_mumtaz_lag_connectivity_audit():
    print("\n" + "=" * 72)
    print("7. MUMTAZ RAW EDF LAG-BASED CONNECTIVITY AUDIT (|ImCoh| & dwPLI)")
    print("=" * 72)
    ch19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
    bands = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 25), "gamma": (30, 40)}
    edfs = sorted(glob.glob(str(BASE_DIR / "data" / "raw" / "mumtaz_mdd" / "*.edf")))
    assert len(edfs) == 58, f"Expected 58 EDFs, found {len(edfs)}"

    hashes = {}
    dup_files = set()
    for fp in edfs:
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        fn = Path(fp).name
        if h in hashes:
            dup_files.add(fn)
        else:
            hashes[h] = fn

    i_fp1, i_fz = ch19.index("Fp1"), ch19.index("Fz")

    def _extract_epoch_metrics(step_frac: float) -> pd.DataFrame:
        per_file = []
        for fp in edfs:
            fn = Path(fp).name
            if fn in dup_files:
                continue
            grp = "HC" if fn.startswith("H_") else "MDD"
            raw = mne.io.read_raw_edf(fp, preload=True, verbose="ERROR")
            pick = [next(c for c in raw.ch_names if c.split()[1].split("-")[0] == ch) for ch in ch19]
            x = raw.get_data(picks=pick)
            fs = float(raw.info["sfreq"])
            n_samp = int(2.0 * fs)
            step = int(n_samp * step_frac)
            hann = np.hanning(n_samp)

            for ref in ("LE", "CAR"):
                xr = x - x.mean(axis=0, keepdims=True) if ref == "CAR" else x
                starts = range(0, xr.shape[1] - n_samp + 1, step)
                ep = np.stack([xr[:, s : s + n_samp] for s in starts])
                keep = np.ptp(ep, axis=2).max(axis=1) < 200e-6
                ep = ep[keep]
                ep = ep - ep.mean(axis=2, keepdims=True)
                X = np.fft.rfft(ep * hann, axis=2)
                f = np.fft.rfftfreq(n_samp, 1.0 / fs)
                kept_k = int(keep.sum())
                for band, (lo, hi) in bands.items():
                    m = (f >= lo) & (f < hi)
                    xf = X[:, i_fp1, m]
                    xz = X[:, i_fz, m]
                    c_ep = xf * np.conj(xz)
                    s_xy = c_ep.mean(axis=0)
                    s_xx = (np.abs(xf) ** 2).mean(axis=0)
                    s_yy = (np.abs(xz) ** 2).mean(axis=0)
                    msc = float(np.mean(np.abs(s_xy) ** 2 / np.maximum(s_xx * s_yy, 1e-30)))
                    abs_icoh = float(np.mean(np.abs(np.imag(s_xy)) / np.sqrt(np.maximum(s_xx * s_yy, 1e-30))))
                    im_ep = np.imag(c_ep)
                    s1 = np.sum(im_ep, axis=0)
                    s2 = np.sum(im_ep ** 2, axis=0)
                    s_abs = np.sum(np.abs(im_ep), axis=0)
                    den = s_abs ** 2 - s2
                    dwpli_f = np.where(den > 1e-30, (s1 ** 2 - s2) / den, 0.0)
                    dwpli = float(np.mean(dwpli_f))
                    per_file.append({
                        "file": fn, "group": grp, "ref": ref, "band": band,
                        "kept_epochs": kept_k, "MSC": msc, "Abs_ImCoh": abs_icoh, "dwPLI": dwpli,
                    })
        return pd.DataFrame(per_file)

    pf_df = _extract_epoch_metrics(step_frac=0.25)
    # Cross-check MSC against frozen mumtaz_edge_coherence_long.csv
    ref_long = pd.read_csv(OUT_DIR / "mumtaz_edge_coherence_long.csv")
    ref_fp = ref_long[(~ref_long["is_duplicate_sha256"]) & (ref_long["edge"] == "Fp1-Fz")]
    chk = pf_df.merge(ref_fp[["file", "ref", "band", "coh"]], on=["file", "ref", "band"])
    max_diff = float(np.max(np.abs(chk["MSC"] - chk["coh"])))
    assert max_diff < 1e-10, f"MSC mismatch vs 02e: {max_diff}"
    print(f"✓ Exact EDF/epoch alignment verified against 02e_mumtaz_portability_audit.py (max MSC diff = {max_diff:.2e})")

    def _cohen_d(a: np.ndarray, h: np.ndarray) -> float:
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(h) - 1) * h.var(ddof=1)) / (len(a) + len(h) - 2))
        return float((a.mean() - h.mean()) / sp)

    ep_meta = pf_df[pf_df["ref"] == "LE"].drop_duplicates("file")
    ep_hc = ep_meta[ep_meta["group"] == "HC"]["kept_epochs"]
    ep_mdd = ep_meta[ep_meta["group"] == "MDD"]["kept_epochs"]
    print(f"Kept 75%-overlap epochs (N=56): HC={ep_hc.mean():.1f} [{ep_hc.min()}-{ep_hc.max()}], MDD={ep_mdd.mean():.1f} [{ep_mdd.min()}-{ep_mdd.max()}]")

    rng = np.random.default_rng(42)
    rows = []
    for metric in ("Abs_ImCoh", "dwPLI", "MSC"):
        piv = pf_df.pivot(index=["file", "group", "band"], columns="ref", values=metric).reset_index()
        piv["diff"] = piv["CAR"] - piv["LE"]
        for band in ("delta", "theta", "alpha", "beta", "gamma"):
            b = piv[piv["band"] == band]
            mdd, hc = b[b["group"] == "MDD"], b[b["group"] == "HC"]
            le_m, le_h = mdd["LE"].to_numpy(), hc["LE"].to_numpy()
            car_m, car_h = mdd["CAR"].to_numpy(), hc["CAR"].to_numpy()
            dm, dh = mdd["diff"].to_numpy(), hc["diff"].to_numpy()
            d_le = _cohen_d(le_m, le_h)
            _, p_le = stats.ttest_ind(le_m, le_h, equal_var=False)
            d_car = _cohen_d(car_m, car_h)
            _, p_car = stats.ttest_ind(car_m, car_h, equal_var=False)
            res_int = stats.ttest_ind(dm, dh, equal_var=False)
            boot_dd = np.empty(2000, dtype=float)
            for bi in range(2000):
                im = rng.integers(0, len(le_m), size=len(le_m))
                ih = rng.integers(0, len(le_h), size=len(le_h))
                boot_dd[bi] = _cohen_d(car_m[im], car_h[ih]) - _cohen_d(le_m[im], le_h[ih])
            ci_lo, ci_hi = np.percentile(boot_dd, [2.5, 97.5])
            le_all = b["LE"].to_numpy()
            car_all = b["CAR"].to_numpy()
            r_le_car, p_r_le_car = stats.pearsonr(le_all, car_all)
            rho_le_car, _ = stats.spearmanr(le_all, car_all)
            rows.append({
                "Metric": metric, "Band": band, "Edge": "Fp1-Fz",
                "N_MDD": len(mdd), "N_HC": len(hc),
                "HC_Epochs_Mean": float(ep_hc.mean()), "MDD_Epochs_Mean": float(ep_mdd.mean()),
                "d_LE": d_le, "p_LE": float(p_le),
                "d_CAR": d_car, "p_CAR": float(p_car),
                "Delta_d_CAR_minus_LE": d_car - d_le,
                "Delta_d_BootCI95_Low": float(ci_lo),
                "Delta_d_BootCI95_High": float(ci_hi),
                "WithinSubj_LE_CAR_r": float(r_le_car),
                "WithinSubj_LE_CAR_p": float(p_r_le_car),
                "WithinSubj_LE_CAR_rho": float(rho_le_car),
                "RefxDiag_Welch_t": float(res_int.statistic),
                "RefxDiag_Welch_df": float(res_int.df),
                "RefxDiag_Welch_p": float(res_int.pvalue),
            })

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "mumtaz_lag_connectivity_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(out_df)} rows)")
    print(out_df[out_df["Metric"].isin(["Abs_ImCoh", "dwPLI"])][["Metric", "Band", "d_LE", "p_LE", "d_CAR", "p_CAR", "Delta_d_BootCI95_Low", "Delta_d_BootCI95_High", "RefxDiag_Welch_p"]].round(4).to_string(index=False))

    # Non-overlapping (0% overlap, step = 2.0 s) sensitivity (1/K approximates the finite-sample bound under an independence assumption)
    no_df = _extract_epoch_metrics(step_frac=1.0)
    no_meta = no_df[no_df["ref"] == "LE"].drop_duplicates("file")
    no_hc = no_meta[no_meta["group"] == "HC"]["kept_epochs"]
    no_mdd = no_meta[no_meta["group"] == "MDD"]["kept_epochs"]
    max_invk = float(1.0 / min(int(no_hc.min()), int(no_mdd.min())))
    print(f"Non-overlapping 2-s epochs (N=56): HC={no_hc.mean():.1f} [{no_hc.min()}-{no_hc.max()}], MDD={no_mdd.mean():.1f} [{no_mdd.min()}-{no_mdd.max()}], max 1/K={max_invk:.4f}")

    no_rows = []
    for metric in ("Abs_ImCoh", "dwPLI", "MSC"):
        piv = no_df.pivot(index=["file", "group", "band"], columns="ref", values=metric).reset_index()
        piv["diff"] = piv["CAR"] - piv["LE"]
        for band in ("delta", "theta", "alpha", "beta", "gamma"):
            b = piv[piv["band"] == band]
            mdd, hc = b[b["group"] == "MDD"], b[b["group"] == "HC"]
            le_m, le_h = mdd["LE"].to_numpy(), hc["LE"].to_numpy()
            car_m, car_h = mdd["CAR"].to_numpy(), hc["CAR"].to_numpy()
            dm, dh = mdd["diff"].to_numpy(), hc["diff"].to_numpy()
            d_le = _cohen_d(le_m, le_h)
            _, p_le = stats.ttest_ind(le_m, le_h, equal_var=False)
            d_car = _cohen_d(car_m, car_h)
            _, p_car = stats.ttest_ind(car_m, car_h, equal_var=False)
            res_int = stats.ttest_ind(dm, dh, equal_var=False)
            no_rows.append({
                "Metric": metric, "Band": band, "Edge": "Fp1-Fz",
                "N_MDD": len(mdd), "N_HC": len(hc),
                "HC_Epochs_Mean": float(no_hc.mean()), "HC_Epochs_Min": int(no_hc.min()), "HC_Epochs_Max": int(no_hc.max()),
                "MDD_Epochs_Mean": float(no_mdd.mean()), "MDD_Epochs_Min": int(no_mdd.min()), "MDD_Epochs_Max": int(no_mdd.max()),
                "Max_InvK_Bound": max_invk,
                "d_LE": d_le, "p_LE": float(p_le),
                "d_CAR": d_car, "p_CAR": float(p_car),
                "Delta_d_CAR_minus_LE": d_car - d_le,
                "RefxDiag_Welch_t": float(res_int.statistic),
                "RefxDiag_Welch_df": float(res_int.df),
                "RefxDiag_Welch_p": float(res_int.pvalue),
            })
    no_out = pd.DataFrame(no_rows)
    no_p = OUT_DIR / "mumtaz_lag_nonoverlap_sensitivity.csv"
    no_out.to_csv(no_p, index=False)
    print(f"✓ Saved {no_p.name} ({len(no_out)} rows)")


def run_incremental_ablation_and_svm_audit(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("8. INCREMENTAL BASELINES (AGE+SEX, LOYO/FWD), 7-D/1-D ABLATION, PLATT SVM & 8-D PERMUTATION")
    print("=" * 72)
    df_feat = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df_feat = audit.extract_features(df_feat)
    ab_cols = [c for c in df_feat.columns if c.startswith("AB.")]
    coh_cols = [c for c in df_feat.columns if c.startswith("COH.")]
    fall_cols = ab_cols + coh_cols

    mood = df_feat[df_feat["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (mood["specific.disorder"] == "Bipolar disorder").astype(int).values
    mood["is_female"] = (mood["sex"] == "F").astype(int)
    dt = pd.to_datetime(mood["eeg.date"], format="mixed")
    mood["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    yrs = dt.dt.year.values

    f7 = ["Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha", "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch"]
    f1 = ["Fronto_Temporal_Slow_Coherence"]
    f8 = f7 + f1
    X8, X7, X1, XA = mood[f8].values, mood[f7].values, mood[f1].values, mood[fall_cols].values
    XAS = mood[["age", "is_female"]].values
    XAS8 = np.hstack([XAS, X8])
    XASY = mood[["age", "is_female", "rec_year"]].values
    XASY8 = np.hstack([XASY, X8])

    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_svm = lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s)

    def _oof_5x5_both(X, clf_fn, use_dec=False):
        P_rep, folds = [], []
        for s in SEEDS:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            oof = np.zeros(len(y))
            for tr, te in skf.split(X, y):
                sc = StandardScaler().fit(X[tr])
                clf = clf_fn(s).fit(sc.transform(X[tr]), y[tr])
                score = clf.decision_function(sc.transform(X[te])) if use_dec else clf.predict_proba(sc.transform(X[te]))[:, 1]
                oof[te] = score
                folds.append(float(roc_auc_score(y[te], score)))
            P_rep.append(oof)
        return np.stack(P_rep), np.array(folds, dtype=float)

    rows = []

    def _add_pair(section, regime, comp, P_a, f_a, P_b, f_b, y_t):
        res = _paired_boot_and_nb(P_a, f_a, P_b, f_b, y_t)
        auc_a = float(np.mean([roc_auc_score(y_t, p) for p in P_a]))
        auc_b = float(np.mean([roc_auc_score(y_t, p) for p in P_b]))
        rows.append({
            "Section": section, "Regime": regime, "Comparison": comp,
            "AUC_A": auc_a, "AUC_B": auc_b,
            "Delta_OOF_AUC": res["Delta_OOF_AUC"],
            "Boot_CI95_Low": res["Boot_CI95_Low"], "Boot_CI95_High": res["Boot_CI95_High"], "p_boot": res["p_boot"],
            "Delta_Fold_Mean": res["Delta_Fold_Mean"], "SE_NB": res["SE_NB"],
            "NB_CI95_Low": res["NB_CI95_Low"], "NB_CI95_High": res["NB_CI95_High"], "p_NB": res["p_NB"],
        })

    # A1. Random 5x5 CV: Age+Sex+8-D vs Age+Sex + 7-D/1-D ablation
    for mod_lbl, fn in [("RF", make_rf), ("Ridge", make_ridge)]:
        Pa, fa = _oof_5x5_both(XAS8, fn)
        Pb, fb = _oof_5x5_both(XAS, fn)
        _add_pair("Incremental_AgeSex", "Random_5x5", f"Age+Sex+8-D vs. Age+Sex ({mod_lbl})", Pa, fa, Pb, fb, y)

    P8_rf, f8_rf = _oof_5x5_both(X8, make_rf)
    P7_rf, f7_rf = _oof_5x5_both(X7, make_rf)
    P1_rf, f1_rf = _oof_5x5_both(X1, make_rf)
    _add_pair("Ablation", "Random_5x5", "8-D vs. 7-D Power-Only (RF)", P8_rf, f8_rf, P7_rf, f7_rf, y)
    _add_pair("Ablation", "Random_5x5", "8-D vs. 1-D Slow Coherence (RF)", P8_rf, f8_rf, P1_rf, f1_rf, y)
    _add_pair("Ablation", "Random_5x5", "7-D Power-Only vs. Chance (RF)", P7_rf, f7_rf, np.full_like(P7_rf, 0.5), np.full_like(f7_rf, 0.5), y)
    _add_pair("Ablation", "Random_5x5", "1-D Coherence vs. Chance (RF)", P1_rf, f1_rf, np.full_like(P1_rf, 0.5), np.full_like(f1_rf, 0.5), y)

    P8_rd, f8_rd = _oof_5x5_both(X8, make_ridge)
    P7_rd, f7_rd = _oof_5x5_both(X7, make_ridge)
    P1_rd, f1_rd = _oof_5x5_both(X1, make_ridge)
    _add_pair("Ablation", "Random_5x5", "8-D vs. 7-D Power-Only (Ridge)", P8_rd, f8_rd, P7_rd, f7_rd, y)
    _add_pair("Ablation", "Random_5x5", "7-D Power-Only vs. 1-D Coherence (Ridge)", P7_rd, f7_rd, P1_rd, f1_rd, y)

    P8_sv_p, f8_sv_p = _oof_5x5_both(X8, make_svm, use_dec=False)
    P7_sv_p, f7_sv_p = _oof_5x5_both(X7, make_svm, use_dec=False)
    P1_sv_p, f1_sv_p = _oof_5x5_both(X1, make_svm, use_dec=False)
    _add_pair("Ablation", "Random_5x5", "8-D vs. 7-D Power-Only (RBF-SVM)", P8_sv_p, f8_sv_p, P7_sv_p, f7_sv_p, y)
    _add_pair("Ablation", "Random_5x5", "7-D Power-Only vs. 1-D Coherence (RBF-SVM)", P7_sv_p, f7_sv_p, P1_sv_p, f1_sv_p, y)

    # C. SVM decision_function vs Platt predict_proba
    P8_sv_d, f8_sv_d = _oof_5x5_both(X8, make_svm, use_dec=True)
    P1140_sv_d, f1140_sv_d = _oof_5x5_both(XA, make_svm, use_dec=True)
    P1140_sv_p, f1140_sv_p = _oof_5x5_both(XA, make_svm, use_dec=False)
    _add_pair("SVM_Platt_Check", "Random_5x5", "8-D vs. 1,140-D RBF-SVM (decision_function)", P8_sv_d, f8_sv_d, P1140_sv_d, f1140_sv_d, y)
    _add_pair("SVM_Platt_Check", "Random_5x5", "8-D vs. 1,140-D RBF-SVM (Platt predict_proba)", P8_sv_p, f8_sv_p, P1140_sv_p, f1140_sv_p, y)
    _add_pair("SVM_Platt_Check", "Random_5x5", "1,140-D RBF-SVM: decision_function vs. predict_proba", P1140_sv_d, f1140_sv_d, P1140_sv_p, f1140_sv_p, y)

    # A2. Out-of-time LOYO and Rolling Forward-Chaining incremental tests
    def _loyo_oof(X, clf_fn):
        oof = np.zeros(len(y))
        per_yr = {}
        for yr in sorted(np.unique(yrs)):
            tr, te = yrs != yr, yrs == yr
            sc = StandardScaler().fit(X[tr])
            prob = clf_fn(42).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
            oof[te] = prob
            if y[te].sum() >= 4 and (len(y[te]) - y[te].sum()) >= 4:
                per_yr[int(yr)] = float(roc_auc_score(y[te], prob))
        return oof, per_yr

    def _boot_oof_diff(pa, pb, y_t):
        rng = np.random.default_rng(123)
        diffs = np.empty(N_BOOT, dtype=float)
        for b in range(N_BOOT):
            while True:
                idx = rng.integers(0, len(y_t), len(y_t))
                if 0 < y_t[idx].sum() < len(y_t):
                    break
            diffs[b] = roc_auc_score(y_t[idx], pa[idx]) - roc_auc_score(y_t[idx], pb[idx])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pb_val = min(max(float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))), 1.0 / (N_BOOT + 1)), 1.0)
        return float(roc_auc_score(y_t, pa)), float(roc_auc_score(y_t, pb)), float(roc_auc_score(y_t, pa) - roc_auc_score(y_t, pb)), float(lo), float(hi), pb_val

    for mod_lbl, fn in [("RF", make_rf), ("Ridge", make_ridge)]:
        for cname, Xa, Xb in [
            (f"Age+Sex+8-D vs. Age+Sex ({mod_lbl})", XAS8, XAS),
            (f"Age+Sex+Year+8-D vs. Age+Sex+Year ({mod_lbl})", XASY8, XASY),
        ]:
            pa, pya = _loyo_oof(Xa, fn)
            pb, pyb = _loyo_oof(Xb, fn)
            aa, ab, d_loyo, lo, hi, p_b = _boot_oof_diff(pa, pb, y)
            d_macro = float(np.mean([pya[k] for k in pya]) - np.mean([pyb[k] for k in pyb]))
            rows.append({
                "Section": "Temporal_LOYO", "Regime": "LOYO_Pooled_OOF", "Comparison": cname,
                "AUC_A": aa, "AUC_B": ab, "Delta_OOF_AUC": d_loyo,
                "Boot_CI95_Low": lo, "Boot_CI95_High": hi, "p_boot": p_b,
                "Delta_Fold_Mean": d_macro, "SE_NB": np.nan, "NB_CI95_Low": np.mean(list(pya.values())), "NB_CI95_High": np.mean(list(pyb.values())), "p_NB": np.nan,
            })
            for cut_yr, te_lbl in [(2014, "2015-2018"), (2015, "2016-2018"), (2016, "2017-2018")]:
                tr, te = yrs <= cut_yr, yrs > cut_yr
                sca = StandardScaler().fit(Xa[tr])
                pa_f = fn(42).fit(sca.transform(Xa[tr]), y[tr]).predict_proba(sca.transform(Xa[te]))[:, 1]
                scb = StandardScaler().fit(Xb[tr])
                pb_f = fn(42).fit(scb.transform(Xb[tr]), y[tr]).predict_proba(scb.transform(Xb[te]))[:, 1]
                aa_f, ab_f, d_f, lo_f, hi_f, pb_val_f = _boot_oof_diff(pa_f, pb_f, y[te])
                rows.append({
                    "Section": "Temporal_Forward", "Regime": f"Forward_{te_lbl}", "Comparison": cname,
                    "AUC_A": aa_f, "AUC_B": ab_f, "Delta_OOF_AUC": d_f,
                    "Boot_CI95_Low": lo_f, "Boot_CI95_High": hi_f, "p_boot": pb_val_f,
                    "Delta_Fold_Mean": np.nan, "SE_NB": np.nan, "NB_CI95_Low": np.nan, "NB_CI95_High": np.nan, "p_NB": np.nan,
                })

    # Compute 4-contrast Holm-corrected NB p-values on strict_c17_and_nadeau_bengio_audit.csv
    nb_df = pd.read_csv(OUT_DIR / "strict_c17_and_nadeau_bengio_audit.csv")
    fixed_mask = nb_df["Contrast"].str.startswith("Fixed 8-D minus 1,140-D")
    nb_fixed = nb_df[fixed_mask].copy()
    nb_fixed["p_NB_Holm_4"] = multipletests(nb_fixed["p_NB_TwoSided"], method="holm")[1]
    print("Fixed 8-D vs 1,140-D Nadeau-Bengio Holm(4):")
    print(nb_fixed[["Contrast", "p_NB_TwoSided", "p_NB_Holm_4"]].to_string(index=False))
    nb_df["p_NB_Holm_4Fixed"] = np.nan
    nb_df.loc[fixed_mask, "p_NB_Holm_4Fixed"] = nb_fixed["p_NB_Holm_4"].values
    nb_df.to_csv(OUT_DIR / "strict_c17_and_nadeau_bengio_audit.csv", index=False)

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "incremental_baseline_and_ablation_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"✓ Saved {out_p.name} ({len(out_df)} rows)")
    print(out_df[out_df["Section"].isin(["Incremental_AgeSex", "Ablation", "SVM_Platt_Check"])][["Section", "Comparison", "AUC_A", "AUC_B", "Delta_OOF_AUC", "Boot_CI95_Low", "Boot_CI95_High", "p_boot", "p_NB"]].round(4).to_string(index=False))

    # D. 1,000-iteration label permutation test for 8-D EEG-only (seed=42)
    def _one_perm_8d(X, y_perm, clf_fn):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(y_perm))
        for tr, te in skf.split(X, y_perm):
            sc = StandardScaler().fit(X[tr])
            clf = clf_fn(42).fit(sc.transform(X[tr]), y_perm[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        return float(roc_auc_score(y_perm, oof))

    perm_rows = []
    rng_p = np.random.default_rng(42)
    perm_ys = [rng_p.permutation(y) for _ in range(1000)]
    for mod_lbl, fn, P_rep in [("RF", make_rf, P8_rf), ("RBF-SVM", make_svm, P8_sv_p), ("Ridge", make_ridge, P8_rd)]:
        obs_seed42 = _one_perm_8d(X8, y, fn)
        obs_5rep = float(np.mean([roc_auc_score(y, p) for p in P_rep]))
        null_aucs = np.array(Parallel(n_jobs=-1)(delayed(_one_perm_8d)(X8, yp, fn) for yp in perm_ys), dtype=float)
        p_perm = float((np.sum(null_aucs >= obs_seed42) + 1) / (len(null_aucs) + 1))
        perm_rows.append({
            "Space": "8-D Non-Frontopolar", "Model": mod_lbl,
            "Mean_5Rep_AUC": obs_5rep, "Obs_Seed42_AUC": obs_seed42,
            "Null_Mean": float(null_aucs.mean()), "Null_SD": float(null_aucs.std()),
            "Null_95th": float(np.percentile(null_aucs, 95)), "p_perm": p_perm,
        })
    p_df = pd.DataFrame(perm_rows)
    p_df.to_csv(OUT_DIR / "permutation_8d_eeg_only.csv", index=False)
    print("✓ Saved permutation_8d_eeg_only.csv:")
    print(p_df.round(4).to_string(index=False))


def run_bd_mdd_univariate_and_global_ancova_audit(df_raw: pd.DataFrame):
    print("\n" + "=" * 72)
    print("9. BD vs. MDD 8-FEATURE UNIVARIATE AUDIT & GLOBAL POWER / GROUPxYEAR CHECKS")
    print("=" * 72)
    df = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed")]).copy()
    df = audit.extract_features(df)
    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    dt = pd.to_datetime(df["eeg.date"], format="mixed")
    df["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    df["year_int"] = dt.dt.year
    imp = IterativeImputer(random_state=42, max_iter=20)
    df[["education", "IQ"]] = imp.fit_transform(df[["education", "IQ"]])
    df["Global_All114"] = np.log10(df[ab_cols].clip(lower=1e-6)).mean(axis=1)

    target_ab = {
        "Central_Beta": [c for c in ab_cols if ("beta" in c and "highbeta" not in c) and any(c.endswith(f".{ch}") for ch in ("C3", "Cz", "C4"))],
        "High_Beta": [c for c in ab_cols if "highbeta" in c and any(c.endswith(f".{ch}") for ch in ("F3", "Fz", "F4", "C3", "Cz", "C4"))],
        "Posterior_Alpha": [c for c in ab_cols if "alpha" in c and any(c.endswith(f".{ch}") for ch in ("P3", "Pz", "P4", "O1", "O2"))],
        "Frontal_Theta_NoFp": [c for c in ab_cols if "theta" in c and any(c.endswith(f".{ch}") for ch in ("F7", "F3", "Fz", "F4", "F8"))],
    }
    assert len(target_ab["Central_Beta"]) == 3
    assert len(target_ab["High_Beta"]) == 6
    assert len(target_ab["Posterior_Alpha"]) == 5
    assert len(target_ab["Frontal_Theta_NoFp"]) == 5
    for mk, tcols in target_ab.items():
        rem = [c for c in ab_cols if c not in tcols]
        df[f"Global_LTO_{mk}"] = np.log10(df[rem].clip(lower=1e-6)).mean(axis=1)
    # Leave-target-out global coherence for seeded slow coherence
    coh_seeds = ("F7", "F3", "F8", "T3", "T5")
    slow_seed_cols = [c for c in coh_cols if (".delta." in c or ".theta." in c) and any(s in c.split(".")[3:] for s in coh_seeds)]
    assert len(slow_seed_cols) == 160
    rem_coh = [c for c in coh_cols if c not in slow_seed_cols]
    df["Global_LTO_Coh"] = df[rem_coh].mean(axis=1)

    # A. Complete BD vs MDD (N = 266) univariate table across all 8 features + Global_All114
    mood = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy()
    mood["tgt"] = (mood["specific.disorder"] == "Bipolar disorder").astype(int)
    n1, n0 = int((mood["tgt"] == 1).sum()), int((mood["tgt"] == 0).sum())
    fac = float(np.sqrt(1.0 / n1 + 1.0 / n0))

    f8_list = [
        ("Frontal_Theta_NoFp", "Global_LTO_Frontal_Theta_NoFp"),
        ("Central_Beta", "Global_LTO_Central_Beta"),
        ("High_Beta", "Global_LTO_High_Beta"),
        ("Posterior_Alpha", "Global_LTO_Posterior_Alpha"),
        ("FAA_F4_F3", "Global_All114"),
        ("FAA_F8_F7", "Global_All114"),
        ("Spectral_Tilt_17ch", "Global_All114"),
        ("Fronto_Temporal_Slow_Coherence", "Global_LTO_Coh"),
        ("Global_All114", None),
    ]
    uni_rows = []
    for mk, gcol in f8_list:
        a = mood.loc[mood["tgt"] == 1, mk].to_numpy()
        b = mood.loc[mood["tgt"] == 0, mk].to_numpy()
        sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n0 - 1) * b.var(ddof=1)) / (n1 + n0 - 2))
        d_raw = float((a.mean() - b.mean()) / sp)
        se_raw = float(np.sqrt(1.0 / n1 + 1.0 / n0 + d_raw ** 2 / (2.0 * (n1 + n0))))
        _, p_raw = stats.ttest_ind(a, b, equal_var=False)

        m1 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ", data=mood).fit()
        d_m1 = float(m1.tvalues["tgt"] * fac)
        se_m1 = float(np.sqrt(1.0 / n1 + 1.0 / n0 + d_m1 ** 2 / (2.0 * m1.df_resid)))
        d_m1_beta = float(m1.params["tgt"] / np.sqrt(m1.mse_resid))

        if gcol is not None:
            m2 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {gcol}", data=mood).fit()
            d_m2 = float(m2.tvalues["tgt"] * fac)
            se_m2 = float(np.sqrt(1.0 / n1 + 1.0 / n0 + d_m2 ** 2 / (2.0 * m2.df_resid)))
            d_m2_beta = float(m2.params["tgt"] / np.sqrt(m2.mse_resid))
            p_m2 = float(m2.pvalues["tgt"])
            m2y = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {gcol} + rec_year", data=mood).fit()
            d_m2y = float(m2y.tvalues["tgt"] * fac)
            p_m2y = float(m2y.pvalues["tgt"])
        else:
            d_m2, se_m2, d_m2_beta, p_m2, d_m2y, p_m2y = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

        uni_rows.append({
            "Feature": mk, "N_BD": n1, "N_MDD": n0,
            "d_Unadj": d_raw, "CI95_Unadj_Low": d_raw - 1.96 * se_raw, "CI95_Unadj_High": d_raw + 1.96 * se_raw, "p_Unadj": float(p_raw),
            "d_M1_Demog": d_m1, "CI95_M1_Low": d_m1 - 1.96 * se_m1, "CI95_M1_High": d_m1 + 1.96 * se_m1, "d_beta_M1": d_m1_beta, "p_M1_Demog": float(m1.pvalues["tgt"]),
            "d_M2_Global": d_m2, "CI95_M2_Low": d_m2 - 1.96 * se_m2 if np.isfinite(se_m2) else np.nan, "CI95_M2_High": d_m2 + 1.96 * se_m2 if np.isfinite(se_m2) else np.nan, "d_beta_M2": d_m2_beta, "p_M2_Global": p_m2,
            "d_M2_PlusYear": d_m2y, "p_M2_PlusYear": p_m2y,
        })
    uni_df = pd.DataFrame(uni_rows)
    mask8 = uni_df["Feature"] != "Global_All114"
    for p_col, q_col in [
        ("p_Unadj", "q_BH8_Unadj"),
        ("p_M1_Demog", "q_BH8_M1"),
        ("p_M2_Global", "q_BH8_M2"),
        ("p_M2_PlusYear", "q_BH8_M2_PlusYear"),
    ]:
        uni_df[q_col] = np.nan
        uni_df.loc[mask8, q_col] = multipletests(uni_df.loc[mask8, p_col].to_numpy(), method="fdr_bh")[1]
    uni_df.to_csv(OUT_DIR / "bd_vs_mdd_univariate_8d_audit.csv", index=False)
    print("✓ Saved bd_vs_mdd_univariate_8d_audit.csv:")
    print(uni_df[["Feature", "d_Unadj", "p_Unadj", "d_M1_Demog", "p_M1_Demog", "d_M2_Global", "p_M2_Global", "q_BH8_M2", "d_M2_PlusYear", "p_M2_PlusYear"]].round(4).to_string(index=False))

    # B. Global Power group differences, Group x Year interactions, and Cohen d formula check
    disorders = sorted(d for d in df["specific.disorder"].unique() if d != "Healthy control")
    g_rows = []
    for win_name, d_win in [("All_945", df), ("Window_2013_2018", df[df["year_int"] >= 2013].copy())]:
        w_rows = []
        for dis in disorders:
            sub = d_win[d_win["specific.disorder"].isin([dis, "Healthy control"])].copy()
            sub["tgt"] = (sub["specific.disorder"] == dis).astype(int)
            nc, nh = int((sub["tgt"] == 1).sum()), int((sub["tgt"] == 0).sum())
            f_uneq = float(np.sqrt(1.0 / nc + 1.0 / nh))

            mg = ols("Global_All114 ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
            mg_y = ols("Global_All114 ~ tgt + age + C(sex) + education + IQ + rec_year", data=sub).fit()
            m1_cb = ols("Central_Beta ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
            m2_cb = ols("Central_Beta ~ tgt + age + C(sex) + education + IQ + Global_LTO_Central_Beta", data=sub).fit()
            mint_m1 = ols("Central_Beta ~ tgt * rec_year + age + C(sex) + education + IQ", data=sub).fit()
            mint_m2 = ols("Central_Beta ~ tgt * rec_year + age + C(sex) + education + IQ + Global_LTO_Central_Beta", data=sub).fit()

            d_g = float(mg.tvalues["tgt"] * f_uneq)
            se_g = float(np.sqrt(1.0 / nc + 1.0 / nh + d_g ** 2 / (2.0 * mg.df_resid)))
            d_cb2 = float(m2_cb.tvalues["tgt"] * f_uneq)
            se_cb2 = float(np.sqrt(1.0 / nc + 1.0 / nh + d_cb2 ** 2 / (2.0 * m2_cb.df_resid)))

            w_rows.append({
                "Window": win_name, "Disorder": dis, "N_Case": nc, "N_HC": nh,
                "GlobalPow_d_2t": float(2.0 * mg.tvalues["tgt"] / np.sqrt(mg.df_resid)),
                "GlobalPow_d_uneq": d_g, "GlobalPow_CI95_Low": d_g - 1.96 * se_g, "GlobalPow_CI95_High": d_g + 1.96 * se_g,
                "GlobalPow_d_beta": float(mg.params["tgt"] / np.sqrt(mg.mse_resid)), "GlobalPow_p": float(mg.pvalues["tgt"]),
                "GlobalPow_PlusYear_d": float(mg_y.tvalues["tgt"] * f_uneq), "GlobalPow_PlusYear_p": float(mg_y.pvalues["tgt"]),
                "CB_M1_d_2t": float(2.0 * m1_cb.tvalues["tgt"] / np.sqrt(m1_cb.df_resid)),
                "CB_M1_d_uneq": float(m1_cb.tvalues["tgt"] * f_uneq),
                "CB_M1_d_beta": float(m1_cb.params["tgt"] / np.sqrt(m1_cb.mse_resid)),
                "CB_LTO_d_2t": float(2.0 * m2_cb.tvalues["tgt"] / np.sqrt(m2_cb.df_resid)),
                "CB_LTO_d_uneq": d_cb2, "CB_LTO_CI95_Low": d_cb2 - 1.96 * se_cb2, "CB_LTO_CI95_High": d_cb2 + 1.96 * se_cb2,
                "CB_LTO_d_beta": float(m2_cb.params["tgt"] / np.sqrt(m2_cb.mse_resid)), "CB_LTO_p": float(m2_cb.pvalues["tgt"]),
                "CB_GxYr_M1_t": float(mint_m1.tvalues["tgt:rec_year"]), "CB_GxYr_M1_p": float(mint_m1.pvalues["tgt:rec_year"]),
                "CB_GxYr_M2LTO_t": float(mint_m2.tvalues["tgt:rec_year"]), "CB_GxYr_M2LTO_p": float(mint_m2.pvalues["tgt:rec_year"]),
            })
        w_df = pd.DataFrame(w_rows)
        w_df["GlobalPow_q11"] = multipletests(w_df["GlobalPow_p"], method="fdr_bh")[1]
        w_df["CB_LTO_q11"] = multipletests(w_df["CB_LTO_p"], method="fdr_bh")[1]
        w_df["CB_GxYr_M1_q11"] = multipletests(w_df["CB_GxYr_M1_p"], method="fdr_bh")[1]
        g_rows.append(w_df)

    g_out = pd.concat(g_rows, ignore_index=True)
    g_out.to_csv(OUT_DIR / "global_power_and_group_by_year_audit.csv", index=False)
    print("✓ Saved global_power_and_group_by_year_audit.csv")
    print(g_out[(g_out["Window"] == "All_945") & (g_out["Disorder"].isin(["Bipolar disorder", "Depressive disorder", "Posttraumatic stress disorder", "Alcohol use disorder", "Schizophrenia"]))][["Disorder", "GlobalPow_d_uneq", "GlobalPow_p", "GlobalPow_q11", "CB_LTO_d_uneq", "CB_LTO_d_beta", "CB_GxYr_M1_p"]].round(4).to_string(index=False))

    for lbl, sub in [("HC_N95", df[df["specific.disorder"] == "Healthy control"]), ("Mood_N266", mood), ("AllPatients_N850", df[df["specific.disorder"] != "Healthy control"])]:
        r_g, p_g = stats.pearsonr(sub["rec_year"], sub["Global_All114"])
        r_c, p_c = stats.pearsonr(sub["rec_year"], sub["Central_Beta"])
        print(f"Within {lbl}: r(Year, Global_All114)={r_g:+.4f} (p={p_g:.4f}), r(Year, Central_Beta)={r_c:+.4f} (p={p_c:.4f})")

    # C. Direct OLS Global_All114 Group x Year slope interactions (age + sex adjusted)
    gp_int_rows = []
    contrasts = [
        ("All_Patients_vs_HC", None),
        ("Mood_MDD_BD_vs_HC", ["Depressive disorder", "Bipolar disorder", "Healthy control"]),
        ("MDD_vs_HC", ["Depressive disorder", "Healthy control"]),
        ("BD_vs_HC", ["Bipolar disorder", "Healthy control"]),
    ]
    for win_name, d_win in [("All_945", df), ("Window_2013_2018", df[df["year_int"] >= 2013].copy())]:
        for cname, keep_dis in contrasts:
            sub = (d_win if keep_dis is None else d_win[d_win["specific.disorder"].isin(keep_dis)]).copy()
            sub["tgt"] = (sub["specific.disorder"] != "Healthy control").astype(int)
            sub["yr_c"] = sub["rec_year"] - sub["rec_year"].mean()
            m_gxy = ols("Global_All114 ~ tgt * yr_c + age + C(sex)", data=sub).fit()
            ci = m_gxy.conf_int().loc["tgt:yr_c"]
            slope_hc = float(m_gxy.params["yr_c"])
            beta_int = float(m_gxy.params["tgt:yr_c"])
            gp_int_rows.append({
                "Contrast": cname,
                "Window": win_name,
                "N_Total": len(sub),
                "N_Case": int((sub["tgt"] == 1).sum()),
                "N_HC": int((sub["tgt"] == 0).sum()),
                "Beta_GxYr": beta_int,
                "SE_GxYr": float(m_gxy.bse["tgt:yr_c"]),
                "CI95_Low": float(ci[0]),
                "CI95_High": float(ci[1]),
                "t_GxYr": float(m_gxy.tvalues["tgt:yr_c"]),
                "p_GxYr": float(m_gxy.pvalues["tgt:yr_c"]),
                "Slope_Case": slope_hc + beta_int,
                "Slope_HC": slope_hc,
            })
    gp_int_df = pd.DataFrame(gp_int_rows)
    gp_int_df.to_csv(OUT_DIR / "global_power_group_by_year_interaction.csv", index=False)
    print("✓ Saved global_power_group_by_year_interaction.csv:")
    print(gp_int_df[["Contrast", "Window", "Beta_GxYr", "CI95_Low", "CI95_High", "p_GxYr"]].round(4).to_string(index=False))


def main():
    append_only = "--append" in sys.argv[1:]
    df_raw = pd.read_csv(audit.RAW_CSV)
    if not append_only:
        run_missingness_audit(df_raw)
        run_ancova_lto_and_year_sensitivity(df_raw)
        run_education_iq_incremental_audit(df_raw)
        run_temporal_validation_sensitivity(df_raw)
        run_pr_auc_paired_contrast_audit(df_raw)
    run_mumtaz_reference_interaction_audit()
    run_mumtaz_lag_connectivity_audit()
    run_incremental_ablation_and_svm_audit(df_raw)
    run_bd_mdd_univariate_and_global_ancova_audit(df_raw)
    print("\n✓ All Phase 1 Brain Topography re-analyses complete.")


if __name__ == "__main__":
    main()
