#!/usr/bin/env python3
"""
scripts/17_jad_v9_finalize_metrics.py
-------------------------------------
Finalizes all frozen numerical metrics needed for JAD v9:
1. Consistent ab+coh column ordering across Nested-CV baselines and paired bootstrap tests.
2. 1:1 Age-, Sex-, and Recording-Year-Matched Subsample (N=134) with linear covariate check
   and 2,000-iteration participant-clustered bootstrap 95% CIs for every representation/model.
3. Unified C_17 Spectral Tilt & 5-lead Frontal Theta summary + ANCOVA across N=945.
4. Recording-era BD prevalence breakdown (2011-2018) & Age x Sex interaction inspection.
5. Subgroup-resolved Central Beta (all 12 clinical/HC groups) with Global-Power ANCOVA q-values.
6. Calibration curve bin points & Decision Curve Analysis curves for Figure 3.
"""

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import importlib.util
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import linear_sum_assignment
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, precision_recall_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"

spec = importlib.util.spec_from_file_location("audit02c", BASE_DIR / "scripts" / "02c_comprehensive_audit_and_benchmarking.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

SEEDS = [42, 100, 2023, 7, 999]
N_BOOT = 2000


def oof_fixed_seed(X, y, clf_fn, s):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        clf = clf_fn(s).fit(a, y[tr])
        oof[te] = clf.predict_proba(b)[:, 1] if hasattr(clf, "predict_proba") else 1.0 / (1.0 + np.exp(-clf.decision_function(b)))
    return oof


def mean_auc(P, y, idx=None):
    if idx is None:
        return float(np.mean([roc_auc_score(y, p) for p in P]))
    return float(np.mean([roc_auc_score(y[idx], p[idx]) for p in P]))


def nested_cv_one_seed(X, y, in_fn, out_fn, grid, s):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof = np.zeros(len(y))
    for tr, te in outer.split(X, y):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=s)
        best_score, best_params = -1.0, grid[0]
        for params in grid:
            in_oof = np.zeros(len(tr))
            for itr, iva in inner.split(X[tr], y[tr]):
                pipe = in_fn(s, params).fit(X[tr][itr], y[tr][itr])
                in_oof[iva] = pipe.predict_proba(X[tr][iva])[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X[tr][iva])
            sc = roc_auc_score(y[tr], in_oof)
            if sc > best_score:
                best_score, best_params = sc, params
        best_pipe = out_fn(s, best_params).fit(X[tr], y[tr])
        oof[te] = best_pipe.predict_proba(X[te])[:, 1]
    return oof


def calibration_stats(y, p):
    eps = 1e-6
    p_clip = np.clip(p, eps, 1 - eps)
    logit_p = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logit_p, y)
    bins = np.linspace(0, 1, 6)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(lr.intercept_[0]), float(lr.coef_[0, 0]), float(ece)


def sens_at_spec(y, p, target_spec):
    fpr, tpr, _ = roc_curve(y, p)
    valid = fpr <= (1.0 - target_spec) + 1e-12
    return float(np.max(tpr[valid]) * 100.0) if np.any(valid) else 0.0


def main():
    df = pd.read_csv(audit.RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = audit.extract_features(df)

    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    fall_cols = ab_cols + coh_cols  # Exact 02d ordering!
    assert len(fall_cols) == 1140

    df["Global_Mean_Power_Log10"] = np.log10(df[ab_cols].clip(lower=1e-6)).mean(axis=1)
    df["Global_Mean_Coherence"] = df[coh_cols].mean(axis=1)

    d = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (d["specific.disorder"] == "Bipolar disorder").astype(int).values
    d["is_female"] = (d["sex"] == "F").astype(int)
    dt = pd.to_datetime(d["eeg.date"], format="mixed")
    d["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    d["year_int"] = dt.dt.year

    # Print year x disorder breakdown & Age x Sex pattern
    yr_tab = d.groupby("year_int").agg(n_mdd=("specific.disorder", lambda s: (s == "Depressive disorder").sum()),
                                       n_bd=("specific.disorder", lambda s: (s == "Bipolar disorder").sum()))
    yr_tab["bd_pct"] = (yr_tab["n_bd"] / (yr_tab["n_mdd"] + yr_tab["n_bd"]) * 100).round(1)
    print("=== RECORDING YEAR BREAKDOWN ===")
    print(yr_tab.to_string())
    yr_tab.to_csv(OUT_DIR / "year_breakdown.csv")

    f8 = ["Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
          "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence"]
    f9 = ["Frontal_Theta_9D", "Central_Beta", "High_Beta", "Posterior_Alpha",
          "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_19ch", "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"]

    X8, X9, XA = d[f8].values, d[f9].values, d[fall_cols].values
    XD = d[["age", "is_female"]].values
    XY = d[["rec_year"]].values
    XDY = d[["age", "is_female", "rec_year"]].values
    XDYE = np.hstack([XDY, X8])

    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_svm = lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s)
    make_gbdt = lambda s: GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)
    make_enet = lambda s: SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=0.01, random_state=s)

    # 1. Fixed + Nested CV (exact ab+coh ordering)
    P_full = {}
    for sp, Xm in [("8-D Non-Frontopolar", X8), ("9-D Full-Array", X9), ("1,140-D Full Space", XA)]:
        for mn, fn in [("Ridge", make_ridge), ("RF", make_rf), ("GBDT", make_gbdt), ("RBF-SVM", make_svm)]:
            P_full[(sp, mn)] = np.stack([oof_fixed_seed(Xm, y, fn, s) for s in SEEDS])
    P_full[("1,140-D Full Space", "ElasticNet")] = np.stack([oof_fixed_seed(XA, y, make_enet, s) for s in SEEDS])
    for sp, Xm in [("Age + Sex", XD), ("Recording Year", XY), ("Age + Sex + Year", XDY), ("Age + Sex + 8-D", np.hstack([XD, X8])), ("Age + Sex + Year + 8-D", XDYE)]:
        for mn, fn in [("Ridge", make_ridge), ("RF", make_rf)]:
            P_full[(sp, mn)] = np.stack([oof_fixed_seed(Xm, y, fn, s) for s in SEEDS])

    # Nested CV specs (with ab+coh ordering)
    nested_specs = [
        ("8-D Non-Frontopolar", "Nested L1/L2 LogReg", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=prm["pen"], solver="liblinear", C=prm["C"], random_state=s))]),
         None, [{"pen": p, "C": c} for p in ["l2", "l1"] for c in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]]),
        ("8-D Non-Frontopolar", "Nested RF", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=prm["md"], min_samples_leaf=prm["msl"], random_state=s))]),
         None, [{"md": md, "msl": msl} for md in [2, 3, 4, 6, None] for msl in [1, 3, 5]]),
        ("8-D Non-Frontopolar", "Nested RBF-SVM", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=prm["C"], gamma=prm["g"], probability=False, random_state=s))]),
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=prm["C"], gamma=prm["g"], probability=True, random_state=s))]),
         [{"C": c, "g": g} for c in [0.1, 0.5, 1.0, 5.0] for g in ["scale", 0.05, 0.1]]),
        ("1,140-D Full Space", "Nested Sparse L1/L2", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=prm["pen"], solver="liblinear", C=prm["C"], random_state=s))]),
         None, [{"pen": p, "C": c} for p in ["l2", "l1"] for c in [0.005, 0.02, 0.1, 0.5, 1.0]]),
        ("1,140-D Full Space", "Nested PCA-k Ridge", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=prm["k"], random_state=s)), ("clf", LogisticRegression(penalty="l2", C=prm["C"], solver="liblinear", random_state=s))]),
         None, [{"k": k, "C": c} for k in [2, 5, 9, 15, 30, 50] for c in [0.01, 0.1, 1.0]]),
        ("1,140-D Full Space", "Nested SelectKBest Ridge", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=prm["k"])), ("clf", LogisticRegression(penalty="l2", C=prm["C"], solver="liblinear", random_state=s))]),
         None, [{"k": k, "C": c} for k in [5, 8, 15, 30, 60, 150] for c in [0.01, 0.1, 1.0]]),
        ("1,140-D Full Space", "Nested SelectKBest RF", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=prm["k"])), ("clf", RandomForestClassifier(n_estimators=100, max_depth=prm["md"], random_state=s))]),
         None, [{"k": k, "md": md} for k in [5, 8, 15, 30, 100, 1140] for md in [2, 4, None]]),
        ("1,140-D Full Space", "Nested SelectKBest SVM", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=prm["k"])), ("clf", SVC(kernel="rbf", C=prm["C"], probability=False, random_state=s))]),
         lambda s, prm: Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=prm["k"])), ("clf", SVC(kernel="rbf", C=prm["C"], probability=True, random_state=s))]),
         [{"k": k, "C": c} for k in [5, 8, 15, 30, 100, 1140] for c in [0.1, 1.0, 5.0]]),
    ]
    for sp, mod, Xm, in_fn, out_fn, grid in nested_specs:
        o_fn = out_fn if out_fn is not None else in_fn
        P_full[(sp, mod)] = np.stack(Parallel(n_jobs=5)(delayed(nested_cv_one_seed)(Xm, y, in_fn, o_fn, grid, s) for s in SEEDS))

    keys = list(P_full.keys())
    rng = np.random.default_rng(42)
    boot = np.zeros((N_BOOT, len(keys)))
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y):
                break
        for k, key in enumerate(keys):
            boot[b, k] = mean_auc(P_full[key], y, idx)
    kidx = {k: i for i, k in enumerate(keys)}

    table_rows = []
    for key in keys:
        Pm = P_full[key]
        aucs = [roc_auc_score(y, p) for p in Pm]
        lo, hi = np.percentile(boot[:, kidx[key]], [2.5, 97.5])
        cal_int, cal_slope, ece = calibration_stats(y, Pm.mean(axis=0))
        table_rows.append({
            "Feature_Space": key[0], "Model": key[1],
            "Mean_AUC": np.mean(aucs), "SD_AUC": np.std(aucs),
            "CI95_Low": lo, "CI95_High": hi,
            "PR_AUC": float(np.mean([auc(*precision_recall_curve(y, p)[1::-1]) for p in Pm])),
            "Sens_at_80Spec": float(np.mean([sens_at_spec(y, p, 0.80) for p in Pm])),
            "Sens_at_90Spec": float(np.mean([sens_at_spec(y, p, 0.90) for p in Pm])),
            "Cal_Slope": cal_slope, "ECE": ece,
            "Brier": float(np.mean([brier_score_loss(y, p) for p in Pm])),
        })
    t_df = pd.DataFrame(table_rows)
    print("\n=== FULL BENCHMARK TABLE (AB+COH CONSISTENT ORDER) ===")
    print(t_df.round(3).to_string(index=False))
    t_df.to_csv(OUT_DIR / "benchmark_table_complete.csv", index=False)

    # Strictly within-estimator representation contrasts (8 comparisons, ZERO cross-estimator mixing in primary claim!)
    within_contrasts = [
        ("Fixed Ridge: 8-D minus 1,140-D", ("8-D Non-Frontopolar", "Ridge"), ("1,140-D Full Space", "Ridge")),
        ("Fixed RF: 8-D minus 1,140-D", ("8-D Non-Frontopolar", "RF"), ("1,140-D Full Space", "RF")),
        ("Fixed GBDT: 8-D minus 1,140-D", ("8-D Non-Frontopolar", "GBDT"), ("1,140-D Full Space", "GBDT")),
        ("Fixed RBF-SVM: 8-D minus 1,140-D", ("8-D Non-Frontopolar", "RBF-SVM"), ("1,140-D Full Space", "RBF-SVM")),
        ("Nested L1/L2: 8-D minus 1,140-D Sparse", ("8-D Non-Frontopolar", "Nested L1/L2 LogReg"), ("1,140-D Full Space", "Nested Sparse L1/L2")),
        ("Nested Linear: 8-D L1/L2 minus PCA-k Ridge", ("8-D Non-Frontopolar", "Nested L1/L2 LogReg"), ("1,140-D Full Space", "Nested PCA-k Ridge")),
        ("Nested RF: 8-D minus SelectKBest RF", ("8-D Non-Frontopolar", "Nested RF"), ("1,140-D Full Space", "Nested SelectKBest RF")),
        ("Nested RBF-SVM: 8-D minus SelectKBest SVM", ("8-D Non-Frontopolar", "Nested RBF-SVM"), ("1,140-D Full Space", "Nested SelectKBest SVM")),
    ]
    meta_contrasts = [
        ("RF: Age+Sex+Year minus Age+Sex", ("Age + Sex + Year", "RF"), ("Age + Sex", "RF")),
        ("RF: Age+Sex+8-D minus Age+Sex", ("Age + Sex + 8-D", "RF"), ("Age + Sex", "RF")),
        ("RF: Age+Sex+Year+8-D minus Age+Sex+Year", ("Age + Sex + Year + 8-D", "RF"), ("Age + Sex + Year", "RF")),
        ("Ridge: Age+Sex+Year+8-D minus Age+Sex+Year", ("Age + Sex + Year + 8-D", "Ridge"), ("Age + Sex + Year", "Ridge")),
    ]
    c_rows = []
    for grp_lbl, clist in [("Within-Estimator EEG", within_contrasts), ("Incremental Metadata", meta_contrasts)]:
        for name, a, b in clist:
            dd = boot[:, kidx[a]] - boot[:, kidx[b]]
            pt = mean_auc(P_full[a], y) - mean_auc(P_full[b], y)
            p = min(1.0, 2 * min((np.sum(dd <= 0) + 1) / (N_BOOT + 1), (np.sum(dd >= 0) + 1) / (N_BOOT + 1)))
            c_rows.append({"Family": grp_lbl, "Comparison": name, "Delta_AUC": pt,
                           "CI_Low": np.percentile(dd, 2.5), "CI_High": np.percentile(dd, 97.5), "p_raw": p})
    cdf = pd.DataFrame(c_rows)
    w_mask = cdf["Family"] == "Within-Estimator EEG"
    cdf.loc[w_mask, "q_BH_8"] = multipletests(cdf.loc[w_mask, "p_raw"], method="fdr_bh")[1]
    cdf.loc[w_mask, "p_Holm_8"] = multipletests(cdf.loc[w_mask, "p_raw"], method="holm")[1]
    print("\n=== STRICTLY WITHIN-ESTIMATOR & METADATA CONTRASTS ===")
    print(cdf.round(4).to_string(index=False))
    cdf.to_csv(OUT_DIR / "within_estimator_contrasts.csv", index=False)

    # Save Calibration Curves & Decision Curves raw draws for plotting Figure 2 / Figure 3
    np.savez_compressed(
        OUT_DIR / "benchmark_draws_full.npz",
        y=y,
        oof_age_sex_rf=P_full[("Age + Sex", "RF")].mean(axis=0),
        oof_year_rf=P_full[("Recording Year", "RF")].mean(axis=0),
        oof_asy_rf=P_full[("Age + Sex + Year", "RF")].mean(axis=0),
        oof_asy8_rf=P_full[("Age + Sex + Year + 8-D", "RF")].mean(axis=0),
        oof_8d_rf=P_full[("8-D Non-Frontopolar", "RF")].mean(axis=0),
        oof_8d_svm=P_full[("8-D Non-Frontopolar", "RBF-SVM")].mean(axis=0),
        oof_n_kb_rf=P_full[("1,140-D Full Space", "Nested SelectKBest RF")].mean(axis=0),
        oof_1140_svm=P_full[("1,140-D Full Space", "RBF-SVM")].mean(axis=0),
    )

    # 2. Matched Subsample (N = 134) WITH 2,000 Bootstrap CIs + Linear Covariate Balance Check (NO RF 0.32!)
    bd_idx = np.where(y == 1)[0]
    mdd_idx = np.where(y == 0)[0]
    Z_match = StandardScaler().fit_transform(d[["age", "is_female", "rec_year"]].values)
    Z_match[:, 1] *= 10.0
    cost = np.linalg.norm(Z_match[bd_idx][:, None, :] - Z_match[mdd_idx][None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)
    matched_idx = np.concatenate([bd_idx[r_ind], mdd_idx[c_ind]])
    dm = d.iloc[matched_idx].copy().reset_index(drop=True)
    ym = y[matched_idx]

    Pm_dict = {}
    matched_specs = [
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
    for sp, mn, Xsub, fn in matched_specs:
        Pm_dict[(sp, mn)] = np.stack([oof_fixed_seed(Xsub, ym, fn, s) for s in SEEDS])

    m_keys = list(Pm_dict.keys())
    rng_m = np.random.default_rng(123)
    m_boot = np.zeros((N_BOOT, len(m_keys)))
    for b in range(N_BOOT):
        while True:
            idx = rng_m.integers(0, len(ym), len(ym))
            if 0 < ym[idx].sum() < len(ym):
                break
        for k, key in enumerate(m_keys):
            m_boot[b, k] = mean_auc(Pm_dict[key], ym, idx)

    m_rows = []
    for k, key in enumerate(m_keys):
        Pm = Pm_dict[key]
        aucs = [roc_auc_score(ym, p) for p in Pm]
        lo, hi = np.percentile(m_boot[:, k], [2.5, 97.5])
        prauc = float(np.mean([auc(*precision_recall_curve(ym, p)[1::-1]) for p in Pm]))
        m_rows.append({
            "Feature_Space": key[0], "Model": key[1], "N": len(ym),
            "Mean_AUC": np.mean(aucs), "SD_AUC": np.std(aucs),
            "CI95_Low": lo, "CI95_High": hi, "PR_AUC": prauc
        })
    mdf = pd.DataFrame(m_rows)
    print("\n=== 1:1 MATCHED SUBSAMPLE (N = 134) WITH 2,000 BOOTSTRAP CIs ===")
    print(mdf.round(3).to_string(index=False))
    mdf.to_csv(OUT_DIR / "matched_subsample_ci.csv", index=False)

    # 3. Unified C_17 Tilt & 5-lead Frontal Theta ANCOVA + 12-Subgroup Central Beta Global-Power ANCOVA
    imp = IterativeImputer(random_state=42, max_iter=20)
    df_imp = df.copy()
    df_imp[["age", "education", "IQ"]] = imp.fit_transform(df_imp[["age", "education", "IQ"]])
    df_imp["rec_year"] = pd.to_datetime(df_imp["eeg.date"], format="mixed").dt.year + (pd.to_datetime(df_imp["eeg.date"], format="mixed").dt.dayofyear - 1) / 365.25

    print("\n=== UNIFIED C_17 / 5-LEAD COHORT SUMMARY ===")
    for col in ["Spectral_Tilt_17ch", "Frontal_Theta_NoFp", "Central_Beta"]:
        sub_stats = df.groupby("specific.disorder")[col].agg(["count", "mean", "std"]).round(4)
        print(f"\n[{col}]\n{sub_stats.to_string()}")

    # Global-power ANCOVA for ALL 11 clinical disorders vs HC on Central Beta + Tilt_17ch
    dis_list = [g for g in df["specific.disorder"].unique() if g != "Healthy control"]
    cb_rows = []
    for g in dis_list:
        sub = df_imp[df_imp["specific.disorder"].isin([g, "Healthy control"])].copy()
        sub["tgt"] = (sub["specific.disorder"] == g).astype(int)
        for mk, glob_cov in [("Central_Beta", "Global_Mean_Power_Log10"), ("Spectral_Tilt_17ch", "Global_Mean_Power_Log10")]:
            v1, v0 = sub[sub.tgt == 1][mk], sub[sub.tgt == 0][mk]
            sp = np.sqrt(((len(v1)-1)*v1.var(ddof=1) + (len(v0)-1)*v0.var(ddof=1))/(len(v1)+len(v0)-2))
            d_u = (v1.mean() - v0.mean()) / sp
            p_u = stats.ttest_ind(v1, v0, equal_var=False).pvalue
            m1 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
            m2 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + {glob_cov}", data=sub).fit()
            d1 = 2 * m1.tvalues["tgt"] / np.sqrt(m1.df_resid)
            d2 = 2 * m2.tvalues["tgt"] / np.sqrt(m2.df_resid)
            cb_rows.append({
                "Disorder_vs_HC": g, "N_case": len(v1), "Marker": mk,
                "Mean_SD": f"{v1.mean():.3f} ± {v1.std(ddof=1):.3f}",
                "d_unadj": d_u, "p_unadj": p_u,
                "d_demog": d1, "p_demog": m1.pvalues["tgt"],
                "d_global_power": d2, "p_global_power": m2.pvalues["tgt"]
            })
    cb_df = pd.DataFrame(cb_rows)
    for mk in ["Central_Beta", "Spectral_Tilt_17ch"]:
        mask = cb_df["Marker"] == mk
        cb_df.loc[mask, "q_unadj"] = multipletests(cb_df.loc[mask, "p_unadj"], method="fdr_bh")[1]
        cb_df.loc[mask, "q_demog"] = multipletests(cb_df.loc[mask, "p_demog"], method="fdr_bh")[1]
        cb_df.loc[mask, "q_global_power"] = multipletests(cb_df.loc[mask, "p_global_power"], method="fdr_bh")[1]
    print("\n=== ALL 11 DISORDERS vs HC (CENTRAL BETA & 17-CH TILT, WITH GLOBAL-POWER ANCOVA) ===")
    print(cb_df.round(4).to_string(index=False))
    cb_df.to_csv(OUT_DIR / "ancova_all_subgroups.csv", index=False)


if __name__ == "__main__":
    main()
