#!/usr/bin/env python3
"""
scripts/16_nested_cv_and_sensitivity.py
--------------------------------------
Fast, single-thread-per-worker parallelized nested-CV and supplemental sensitivity analyses:
1. Unified 17-ch Tilt, Global-Power ANCOVA, 12-subgroup Central Beta & TOST power audit.
2. Confound/Year Baselines + Clinical Operating Metrics (Calibration, Sens@80/90%Spec, Youden-J, DCA).
3. Nested-CV Tuned Strong Baselines (Sparse L1/L2, ElasticNet, SelectKBest, PCA-k) + Holm/BH correction.
4. Age-, Sex-, & Recording-Year-Matched 1:1 Subsample Verification (n = 67 vs 67).
5. Paired Participant-Clustered Bootstrap (N = 2,000) Diagnostics.
6. 1,000-Label Permutation Tests on Age+Sex, Recording Year, Age+Sex+Year, and +8-D EEG.
"""

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import importlib.util
import time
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
N_PERM = 1000


def oof_fixed_seed(X, y, clf_fn, s, with_youden=True):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof = np.zeros(len(y))
    thr_preds = np.zeros(len(y), dtype=int) if with_youden else None
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        clf = clf_fn(s).fit(a, y[tr])
        oof[te] = clf.predict_proba(b)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(b)
        if with_youden:
            tr_p = clf.predict_proba(a)[:, 1] if hasattr(clf, "predict_proba") else 1 / (1 + np.exp(-clf.decision_function(a)))
            fpr, tpr, thrs = roc_curve(y[tr], tr_p)
            opt_thr = thrs[np.argmax(tpr - fpr)]
            thr_preds[te] = (oof[te] >= opt_thr).astype(int)
    return oof, thr_preds


def mean_auc(P, y, idx=None):
    if idx is None:
        return float(np.mean([roc_auc_score(y, p) for p in P]))
    return float(np.mean([roc_auc_score(y[idx], p[idx]) for p in P]))


def score_pipe(pipe, Xva):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(Xva)[:, 1]
    return pipe.decision_function(Xva)


def nested_cv_one_seed(X, y, inner_pipe_fn, outer_pipe_fn, grid, s):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof = np.zeros(len(y))
    for tr, te in outer.split(X, y):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=s)
        best_score, best_params = -1.0, grid[0]
        for params in grid:
            in_oof = np.zeros(len(tr))
            for itr, iva in inner.split(X[tr], y[tr]):
                pipe = inner_pipe_fn(s, params).fit(X[tr][itr], y[tr][itr])
                in_oof[iva] = score_pipe(pipe, X[tr][iva])
            sc = roc_auc_score(y[tr], in_oof)
            if sc > best_score:
                best_score, best_params = sc, params
        best_pipe = outer_pipe_fn(s, best_params).fit(X[tr], y[tr])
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
    t0 = time.time()
    df = pd.read_csv(audit.RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = audit.extract_features(df)

    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    df["Global_Mean_Power_Log10"] = np.log10(df[ab_cols].clip(lower=1e-6)).mean(axis=1)
    df["Global_Mean_Coherence"] = df[coh_cols].mean(axis=1)

    d = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy().reset_index(drop=True)
    y = (d["specific.disorder"] == "Bipolar disorder").astype(int).values
    d["is_female"] = (d["sex"] == "F").astype(int)
    dt = pd.to_datetime(d["eeg.date"], format="mixed")
    d["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25

    f8 = ["Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
          "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_17ch", "Fronto_Temporal_Slow_Coherence"]
    f9 = ["Frontal_Theta_9D", "Central_Beta", "High_Beta", "Posterior_Alpha",
          "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_19ch", "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"]

    X8, X9, XA = d[f8].values, d[f9].values, d[coh_cols + ab_cols].values
    XD = d[["age", "is_female"]].values
    XY = d[["rec_year"]].values
    XDY = d[["age", "is_female", "rec_year"]].values
    XDE = np.hstack([XD, X8])
    XDYE = np.hstack([XDY, X8])

    # ---- SECTION 1: UNIFIED 17-CH TILT, GLOBAL-POWER ANCOVA & TOST POWER ----
    print("=" * 80, flush=True)
    print("1. UNIFIED 17-CH TILT, GLOBAL-POWER ANCOVA & TOST POWER", flush=True)
    print("=" * 80, flush=True)
    for col in ["Spectral_Tilt_17ch", "Frontal_Theta_NoFp", "Central_Beta"]:
        print(f"\n[{col}]", flush=True)
        for g in ["Healthy control", "Depressive disorder", "Bipolar disorder", "Panic disorder", "Posttraumatic stress disorder", "Schizophrenia"]:
            v = df[df["specific.disorder"] == g][col]
            print(f"  {g:30s}: {v.mean():.4f} +/- {v.std(ddof=1):.4f} (n={len(v)})", flush=True)

    imp = IterativeImputer(random_state=42, max_iter=20)
    df_imp = df.copy()
    df_imp[["age", "education", "IQ"]] = imp.fit_transform(df_imp[["age", "education", "IQ"]])
    gp_rows = []
    for grp, ref in [("Depressive disorder", "Healthy control"), ("Bipolar disorder", "Healthy control"),
                     ("Bipolar disorder", "Depressive disorder"), ("Posttraumatic stress disorder", "Healthy control"),
                     ("Schizophrenia", "Healthy control")]:
        sub = df_imp[df_imp["specific.disorder"].isin([grp, ref])].copy()
        sub["tgt"] = (sub["specific.disorder"] == grp).astype(int)
        for mk in ["Spectral_Tilt_17ch", "Central_Beta"]:
            v1, v0 = sub[sub.tgt == 1][mk], sub[sub.tgt == 0][mk]
            sp = np.sqrt(((len(v1)-1)*v1.var(ddof=1) + (len(v0)-1)*v0.var(ddof=1))/(len(v1)+len(v0)-2))
            d_u = (v1.mean() - v0.mean()) / sp
            p_u = stats.ttest_ind(v1, v0, equal_var=False).pvalue
            m1 = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
            m2p = ols(f"{mk} ~ tgt + age + C(sex) + education + IQ + Global_Mean_Power_Log10", data=sub).fit()
            d1 = 2 * m1.tvalues["tgt"] / np.sqrt(m1.df_resid)
            d2p = 2 * m2p.tvalues["tgt"] / np.sqrt(m2p.df_resid)
            gp_rows.append({"Contrast": f"{grp} vs {ref}", "Marker": mk, "d_unadj": d_u, "p_unadj": p_u,
                            "d_demog": d1, "p_demog": m1.pvalues["tgt"], "d_global_power": d2p, "p_global_power": m2p.pvalues["tgt"]})
    gp_df = pd.DataFrame(gp_rows)
    gp_df["q_global_power"] = multipletests(gp_df["p_global_power"], method="fdr_bh")[1]
    print("\nGlobal-Power ANCOVA check:", flush=True)
    print(gp_df.round(4).to_string(index=False), flush=True)
    gp_df.to_csv(OUT_DIR / "jad_r1_global_power_ancova.csv", index=False)

    print("\nTOST analytical power (when true d = 0, alpha = 0.05):", flush=True)
    for name, n1, n2 in [("Panic vs MDD", 59, 199), ("Social Anxiety vs MDD", 48, 199), ("Aggregated Anx vs MDD", 107, 199)]:
        se_d = np.sqrt(1/n1 + 1/n2)
        for margin in [0.20, 0.30]:
            z_crit = stats.norm.ppf(0.95)
            c = margin / se_d - z_crit
            pwr = max(0.0, 2 * stats.norm.cdf(c) - 1.0) if c > 0 else 0.0
            print(f"  {name:24s} | +/-{margin:.2f} SD (SE={se_d:.3f}): power = {pwr*100:.1f}%", flush=True)

    # ---- SECTION 2: CONFOUND/YEAR BASELINES & CLINICAL OPERATING METRICS ----
    print("\n" + "=" * 80, flush=True)
    print("2. CONFOUND/YEAR BASELINES & CLINICAL OPERATING METRICS", flush=True)
    print("=" * 80, flush=True)

    make_ridge = lambda s: LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
    make_rf = lambda s: RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    make_svm = lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s)
    make_gbdt = lambda s: GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)

    models_eval = [
        ("Age + Sex", "Ridge", XD, make_ridge),
        ("Age + Sex", "RF", XD, make_rf),
        ("Recording Year", "Ridge", XY, make_ridge),
        ("Recording Year", "RF", XY, make_rf),
        ("Age + Sex + Year", "Ridge", XDY, make_ridge),
        ("Age + Sex + Year", "RF", XDY, make_rf),
        ("8-D Non-Frontopolar", "Ridge", X8, make_ridge),
        ("8-D Non-Frontopolar", "RF", X8, make_rf),
        ("8-D Non-Frontopolar", "RBF-SVM", X8, make_svm),
        ("8-D Non-Frontopolar", "GBDT", X8, make_gbdt),
        ("Age + Sex + 8-D", "Ridge", XDE, make_ridge),
        ("Age + Sex + 8-D", "RF", XDE, make_rf),
        ("Age + Sex + Year + 8-D", "Ridge", XDYE, make_ridge),
        ("Age + Sex + Year + 8-D", "RF", XDYE, make_rf),
        ("1,140-D Full Space", "Ridge", XA, make_ridge),
        ("1,140-D Full Space", "RF", XA, make_rf),
        ("1,140-D Full Space", "RBF-SVM", XA, make_svm),
    ]

    P_dict = {}
    summary_rows = []
    for sp_name, clf_name, Xm, clf_fn in models_eval:
        res_list = [oof_fixed_seed(Xm, y, clf_fn, s, with_youden=True) for s in SEEDS]
        oofs = np.stack([r[0] for r in res_list])
        yj_mat = np.stack([r[1] for r in res_list])
        P_dict[(sp_name, clf_name)] = oofs
        aucs = [roc_auc_score(y, p) for p in oofs]
        p_mean = oofs.mean(axis=0)
        sens80 = float(np.mean([sens_at_spec(y, p, 0.80) for p in oofs]))
        sens90 = float(np.mean([sens_at_spec(y, p, 0.90) for p in oofs]))
        yj_sens = [np.sum((yp == 1) & (y == 1)) / np.sum(y == 1) * 100.0 for yp in yj_mat]
        yj_spec = [np.sum((yp == 0) & (y == 0)) / np.sum(y == 0) * 100.0 for yp in yj_mat]
        cal_int, cal_slope, ece = calibration_stats(y, p_mean)
        prauc = float(np.mean([auc(*precision_recall_curve(y, p)[1::-1]) for p in oofs]))
        brier = float(np.mean([brier_score_loss(y, p) for p in oofs]))
        summary_rows.append({
            "Space": sp_name, "Model": clf_name, "Mean_AUC": np.mean(aucs), "SD_AUC": np.std(aucs),
            "PR_AUC": prauc, "Brier": brier, "Cal_Intercept": cal_int, "Cal_Slope": cal_slope, "ECE": ece,
            "Sens_at_80Spec": sens80, "Sens_at_90Spec": sens90,
            "Youden_Sens": np.mean(yj_sens), "Youden_Spec": np.mean(yj_spec),
        })
    full_sum = pd.DataFrame(summary_rows)
    print(full_sum.round(3).to_string(index=False), flush=True)
    full_sum.to_csv(OUT_DIR / "jad_r1_clinical_operating_metrics.csv", index=False)

    # Decision Curve Analysis
    prev = y.mean()
    dca_rows = []
    for pt in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        nb_all = prev - (1 - prev) * (pt / (1 - pt))
        row = {"Threshold": pt, "Treat_All": nb_all, "Treat_None": 0.0}
        for label, key in [("8D_RF", ("8-D Non-Frontopolar", "RF")),
                           ("8D_SVM", ("8-D Non-Frontopolar", "RBF-SVM")),
                           ("AgeSex_RF", ("Age + Sex", "RF")),
                           ("AgeSexYear_RF", ("Age + Sex + Year", "RF")),
                           ("AgeSexYear8D_RF", ("Age + Sex + Year + 8-D", "RF"))]:
            probs = P_dict[key].mean(axis=0)
            pred = probs >= pt
            tp = np.sum(pred & (y == 1)) / len(y)
            fp = np.sum(pred & (y == 0)) / len(y)
            row[label] = tp - fp * (pt / (1 - pt))
        dca_rows.append(row)
    dca_df = pd.DataFrame(dca_rows)
    print("\nDecision Curve Net Benefit:", flush=True)
    print(dca_df.round(4).to_string(index=False), flush=True)
    dca_df.to_csv(OUT_DIR / "jad_r1_decision_curve.csv", index=False)

    # ---- SECTION 3: NESTED-CV TUNED STRONG BASELINES ----
    print("\n" + "=" * 80, flush=True)
    print("3. NESTED-CV TUNED STRONG BASELINES (OUTER 5x5, INNER 3-FOLD)", flush=True)
    print("=" * 80, flush=True)

    nested_specs = [
        ("8-D Non-Frontopolar", "Nested L1/L2 LogReg", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", LogisticRegression(penalty=prm["pen"], solver="liblinear",
                                                             C=prm["C"], random_state=s))]),
         None,
         [{"pen": p, "C": c} for p in ["l2", "l1"] for c in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]]),
        ("8-D Non-Frontopolar", "Nested RF", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", RandomForestClassifier(n_estimators=100, max_depth=prm["md"],
                                                                 min_samples_leaf=prm["msl"], random_state=s))]),
         None,
         [{"md": md, "msl": msl} for md in [2, 3, 4, 6, None] for msl in [1, 3, 5]]),
        ("8-D Non-Frontopolar", "Nested RBF-SVM", X8,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", SVC(kernel="rbf", C=prm["C"], gamma=prm["g"], probability=False, random_state=s))]),
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", SVC(kernel="rbf", C=prm["C"], gamma=prm["g"], probability=True, random_state=s))]),
         [{"C": c, "g": g} for c in [0.1, 0.5, 1.0, 5.0] for g in ["scale", 0.05, 0.1]]),
        ("1,140-D Full Space", "Nested Sparse L1/L2", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", LogisticRegression(penalty=prm["pen"], solver="liblinear",
                                                             C=prm["C"], random_state=s))]),
         None,
         [{"pen": p, "C": c} for p in ["l2", "l1"] for c in [0.005, 0.02, 0.1, 0.5, 1.0]]),
        ("1,140-D Full Space", "Nested ElasticNet SGD", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("clf", SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=prm["a"],
                                                        l1_ratio=prm["l1"], max_iter=1000, tol=1e-3, random_state=s))]),
         None,
         [{"a": a, "l1": l} for a in [0.001, 0.01, 0.05, 0.1] for l in [0.15, 0.5, 0.85]]),
        ("1,140-D Full Space", "Nested PCA-k Ridge", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("pca", PCA(n_components=prm["k"], random_state=s)),
                                  ("clf", LogisticRegression(penalty="l2", C=prm["C"], solver="liblinear", random_state=s))]),
         None,
         [{"k": k, "C": c} for k in [2, 5, 9, 15, 30, 50] for c in [0.01, 0.1, 1.0]]),
        ("1,140-D Full Space", "Nested SelectKBest Ridge", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("kb", SelectKBest(f_classif, k=prm["k"])),
                                  ("clf", LogisticRegression(penalty="l2", C=prm["C"], solver="liblinear", random_state=s))]),
         None,
         [{"k": k, "C": c} for k in [5, 8, 15, 30, 60, 150] for c in [0.01, 0.1, 1.0]]),
        ("1,140-D Full Space", "Nested SelectKBest RF", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("kb", SelectKBest(f_classif, k=prm["k"])),
                                  ("clf", RandomForestClassifier(n_estimators=100, max_depth=prm["md"], random_state=s))]),
         None,
         [{"k": k, "md": md} for k in [5, 8, 15, 30, 100, 1140] for md in [2, 4, None]]),
        ("1,140-D Full Space", "Nested SelectKBest SVM", XA,
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("kb", SelectKBest(f_classif, k=prm["k"])),
                                  ("clf", SVC(kernel="rbf", C=prm["C"], probability=False, random_state=s))]),
         lambda s, prm: Pipeline([("sc", StandardScaler()),
                                  ("kb", SelectKBest(f_classif, k=prm["k"])),
                                  ("clf", SVC(kernel="rbf", C=prm["C"], probability=True, random_state=s))]),
         [{"k": k, "C": c} for k in [5, 8, 15, 30, 100, 1140] for c in [0.1, 1.0, 5.0]]),
    ]

    nested_rows = []
    for sp, mod, Xm, in_fn, out_fn, grid in nested_specs:
        ts = time.time()
        o_fn = out_fn if out_fn is not None else in_fn
        oofs = np.stack(Parallel(n_jobs=5)(delayed(nested_cv_one_seed)(Xm, y, in_fn, o_fn, grid, s) for s in SEEDS))
        P_dict[(sp, mod)] = oofs
        aucs = [roc_auc_score(y, p) for p in oofs]
        p_mean = oofs.mean(axis=0)
        cal_int, cal_slope, ece = calibration_stats(y, p_mean)
        prauc = float(np.mean([auc(*precision_recall_curve(y, p)[1::-1]) for p in oofs]))
        brier = float(np.mean([brier_score_loss(y, p) for p in oofs]))
        nested_rows.append({
            "Space": sp, "Model": mod, "Mean_AUC": np.mean(aucs), "SD_AUC": np.std(aucs),
            "Min_AUC": np.min(aucs), "Max_AUC": np.max(aucs), "PR_AUC": prauc, "Brier": brier,
            "Cal_Slope": cal_slope, "ECE": ece,
            "Sens_at_80Spec": float(np.mean([sens_at_spec(y, p, 0.80) for p in oofs])),
            "Sens_at_90Spec": float(np.mean([sens_at_spec(y, p, 0.90) for p in oofs])),
        })
        print(f"  {sp:22s} | {mod:24s}: AUC={np.mean(aucs):.4f}+/-{np.std(aucs):.4f} ({time.time()-ts:.1f}s)", flush=True)

    nested_df = pd.DataFrame(nested_rows)
    nested_df.to_csv(OUT_DIR / "jad_r1_nested_cv_baselines.csv", index=False)

    # ---- SECTION 4: PAIRED BOOTSTRAP + MULTIPLE COMPARISON CORRECTION ----
    print("\n" + "=" * 80, flush=True)
    print("4. PAIRED BOOTSTRAP (N = 2,000) + HOLM / BH MULTIPLE-COMPARISON", flush=True)
    print("=" * 80, flush=True)
    all_keys = list(P_dict.keys())
    rng = np.random.default_rng(42)
    boot = np.zeros((N_BOOT, len(all_keys)))
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y):
                break
        for k, key in enumerate(all_keys):
            boot[b, k] = mean_auc(P_dict[key], y, idx)
    kidx = {k: i for i, k in enumerate(all_keys)}

    contrasts = [
        ("Fixed 8-D Ridge minus 1,140-D Ridge", ("8-D Non-Frontopolar", "Ridge"), ("1,140-D Full Space", "Ridge")),
        ("Fixed 8-D RF minus 1,140-D RF", ("8-D Non-Frontopolar", "RF"), ("1,140-D Full Space", "RF")),
        ("Fixed 8-D RBF-SVM minus 1,140-D RBF-SVM", ("8-D Non-Frontopolar", "RBF-SVM"), ("1,140-D Full Space", "RBF-SVM")),
        ("Nested 8-D L1/L2 minus Nested 1,140-D L1/L2", ("8-D Non-Frontopolar", "Nested L1/L2 LogReg"), ("1,140-D Full Space", "Nested Sparse L1/L2")),
        ("Nested 8-D RF minus Nested 1,140-D ElasticNet", ("8-D Non-Frontopolar", "Nested RF"), ("1,140-D Full Space", "Nested ElasticNet SGD")),
        ("Nested 8-D RF minus Nested 1,140-D SelectKBest RF", ("8-D Non-Frontopolar", "Nested RF"), ("1,140-D Full Space", "Nested SelectKBest RF")),
        ("Nested 8-D RBF-SVM minus Nested 1,140-D SelectKBest SVM", ("8-D Non-Frontopolar", "Nested RBF-SVM"), ("1,140-D Full Space", "Nested SelectKBest SVM")),
        ("Nested 8-D L1/L2 minus Nested 1,140-D PCA-k Ridge", ("8-D Non-Frontopolar", "Nested L1/L2 LogReg"), ("1,140-D Full Space", "Nested PCA-k Ridge")),
        ("Age+Sex+8-D RF minus Age+Sex RF", ("Age + Sex + 8-D", "RF"), ("Age + Sex", "RF")),
        ("Age+Sex+Year+8-D RF minus Age+Sex+Year RF", ("Age + Sex + Year + 8-D", "RF"), ("Age + Sex + Year", "RF")),
        ("Age+Sex+Year RF minus Age+Sex RF", ("Age + Sex + Year", "RF"), ("Age + Sex", "RF")),
        ("Age+Sex+Year+8-D Ridge minus Age+Sex+Year Ridge", ("Age + Sex + Year + 8-D", "Ridge"), ("Age + Sex + Year", "Ridge")),
    ]
    c_rows = []
    for name, a, b in contrasts:
        dd = boot[:, kidx[a]] - boot[:, kidx[b]]
        pt = mean_auc(P_dict[a], y) - mean_auc(P_dict[b], y)
        p = min(1.0, 2 * min((np.sum(dd <= 0) + 1) / (N_BOOT + 1), (np.sum(dd >= 0) + 1) / (N_BOOT + 1)))
        corr_ab = np.corrcoef(boot[:, kidx[a]], boot[:, kidx[b]])[0, 1]
        oof_corr = np.corrcoef(P_dict[a].mean(axis=0), P_dict[b].mean(axis=0))[0, 1]
        c_rows.append({
            "Comparison": name, "Delta_AUC": pt,
            "CI_Low": np.percentile(dd, 2.5), "CI_High": np.percentile(dd, 97.5),
            "p_raw": p, "Boot_AUC_Corr": corr_ab, "OOF_Prob_Corr": oof_corr
        })
    cdf = pd.DataFrame(c_rows)
    cdf["q_BH_EEG8"] = np.nan
    cdf["p_Holm_EEG8"] = np.nan
    cdf.loc[:7, "q_BH_EEG8"] = multipletests(cdf.loc[:7, "p_raw"], method="fdr_bh")[1]
    cdf.loc[:7, "p_Holm_EEG8"] = multipletests(cdf.loc[:7, "p_raw"], method="holm")[1]
    print(cdf.round(4).to_string(index=False), flush=True)
    cdf.to_csv(OUT_DIR / "jad_r1_paired_bootstrap_extended.csv", index=False)

    # ---- SECTION 5: 1:1 AGE, SEX & YEAR MATCHED SUBSAMPLE ----
    print("\n" + "=" * 80, flush=True)
    print("5. AGE-, SEX-, & RECORDING-YEAR-MATCHED 1:1 SUBSAMPLE (n = 67 vs 67)", flush=True)
    print("=" * 80, flush=True)
    bd_idx = np.where(y == 1)[0]
    mdd_idx = np.where(y == 0)[0]
    Z_match = StandardScaler().fit_transform(d[["age", "is_female", "rec_year"]].values)
    Z_match[:, 1] *= 10.0
    cost = np.linalg.norm(Z_match[bd_idx][:, None, :] - Z_match[mdd_idx][None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)
    matched_idx = np.concatenate([bd_idx[r_ind], mdd_idx[c_ind]])
    dm = d.iloc[matched_idx].copy().reset_index(drop=True)
    ym = y[matched_idx]
    print(f"Matched sample N={len(ym)} ({ym.sum()} BD, {(1-ym).sum()} MDD)", flush=True)
    print(f"Matched Age: BD={dm[ym==1].age.mean():.2f}, MDD={dm[ym==0].age.mean():.2f}, p={stats.ttest_ind(dm[ym==1].age, dm[ym==0].age).pvalue:.3f}", flush=True)
    print(f"Matched Sex F%: BD={(dm[ym==1].is_female).mean():.3f}, MDD={(dm[ym==0].is_female).mean():.3f}", flush=True)
    print(f"Matched Year: BD={dm[ym==1].rec_year.mean():.2f}, MDD={dm[ym==0].rec_year.mean():.2f}, p={stats.ttest_ind(dm[ym==1].rec_year, dm[ym==0].rec_year).pvalue:.3f}", flush=True)
    m_rows = []
    for lbl, cols, clf_fn in [
        ("Matched Age+Sex+Year RF", ["age", "is_female", "rec_year"], make_rf),
        ("Matched 8-D RF", f8, make_rf),
        ("Matched 8-D RBF-SVM", f8, make_svm),
        ("Matched 8-D Ridge", f8, make_ridge),
        ("Matched 1,140-D RF", coh_cols + ab_cols, make_rf),
        ("Matched 1,140-D RBF-SVM", coh_cols + ab_cols, make_svm),
    ]:
        aucs = [roc_auc_score(ym, oof_fixed_seed(dm[cols].values, ym, clf_fn, s, with_youden=False)[0]) for s in SEEDS]
        print(f"  {lbl:28s}: AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}", flush=True)
        m_rows.append({"Model": lbl, "Mean_AUC": np.mean(aucs), "SD_AUC": np.std(aucs)})
    pd.DataFrame(m_rows).to_csv(OUT_DIR / "jad_r1_matched_subsample.csv", index=False)

    # ---- SECTION 6: 1,000-LABEL PERMUTATION TESTS ON DEMOGRAPHICS & YEAR ----
    print("\n" + "=" * 80, flush=True)
    print("6. 1,000-LABEL PERMUTATION TESTS ON DEMOGRAPHICS, YEAR & 8-D EEG", flush=True)
    print("=" * 80, flush=True)
    perm_targets = [
        ("Age + Sex", "Ridge", XD, make_ridge),
        ("Age + Sex", "RF", XD, make_rf),
        ("Recording Year", "RF", XY, make_rf),
        ("Age + Sex + Year", "Ridge", XDY, make_ridge),
        ("Age + Sex + Year", "RF", XDY, make_rf),
        ("Age + Sex + Year + 8-D", "RF", XDYE, make_rf),
    ]
    perm_rows = []
    for sp_name, clf_name, Xm, clf_fn in perm_targets:
        ts = time.time()
        obs = mean_auc(P_dict[(sp_name, clf_name)], y)

        def one_perm(idx):
            r = np.random.default_rng(20_000 + idx)
            yp = r.permutation(y)
            return float(np.mean([roc_auc_score(yp, oof_fixed_seed(Xm, yp, clf_fn, s, with_youden=False)[0]) for s in SEEDS]))

        nulls = np.array(Parallel(n_jobs=-1)(delayed(one_perm)(i) for i in range(N_PERM)))
        pval = (np.sum(nulls >= obs) + 1) / (N_PERM + 1)
        print(f"  {sp_name:24s} | {clf_name:6s}: obs={obs:.4f}, null={nulls.mean():.4f}+/-{nulls.std():.4f}, p_perm={pval:.4f} ({time.time()-ts:.1f}s)", flush=True)
        perm_rows.append({"Space": sp_name, "Model": clf_name, "Obs_AUC": obs, "Null_Mean": nulls.mean(),
                          "Null_SD": nulls.std(), "Null_95th": np.percentile(nulls, 95), "p_perm": pval})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(OUT_DIR / "jad_r1_permutation_tests.csv", index=False)
    print(f"\nALL SENSITIVITY ANALYSES COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
