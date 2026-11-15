#!/usr/bin/env python3
"""
scripts/02b_paired_bootstrap_and_permutation_audit.py
------------------------------------------------------
Rigorous statistical auditing of MDD vs. BD classification performance:
1. Extended model evaluation (8-D, 9-D, PCA-9, Random-9, 1140-D) across 5 seeds.
2. Paired bootstrap hypothesis testing (N=2,000) comparing 8-D RF vs. 1140-D EN and PCA-9.
3. Diagnostic permutation testing (N=500) establishing empirical null distributions.
4. Exports structured audit tables to reports/confound_audit/.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, precision_recall_curve, auc

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "data" / "raw" / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
AUDIT_DIR = BASE_DIR / "reports" / "confound_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(RAW_CSV)
    if "Unnamed: 122" in df.columns:
        df = df.drop(columns=["Unnamed: 122"])
    mdd_bd = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy()
    y = (mdd_bd["specific.disorder"] == "Bipolar disorder").astype(int).values

    # Extract 9D canonical features
    theta_frontal = [c for c in mdd_bd.columns if "theta" in c and c.startswith("AB.") and any(ch in c for ch in ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"])]
    mdd_bd["Frontal_Theta"] = np.log10(mdd_bd[theta_frontal].mean(axis=1) + 1e-6)

    theta_nonfp = [c for c in mdd_bd.columns if "theta" in c and c.startswith("AB.") and any(ch in c for ch in ["F7", "F3", "Fz", "F4", "F8"])]
    mdd_bd["Frontal_Theta_NoFp"] = np.log10(mdd_bd[theta_nonfp].mean(axis=1) + 1e-6)

    beta_central = [c for c in mdd_bd.columns if ("beta" in c and "highbeta" not in c) and c.startswith("AB.") and any(ch in c for ch in ["C3", "Cz", "C4"])]
    mdd_bd["Central_Beta"] = np.log10(mdd_bd[beta_central].mean(axis=1) + 1e-6)

    highbeta_cols = [c for c in mdd_bd.columns if "highbeta" in c and c.startswith("AB.") and any(ch in c for ch in ["F3", "Fz", "F4", "C3", "Cz", "C4"])]
    mdd_bd["High_Beta"] = np.log10(mdd_bd[highbeta_cols].mean(axis=1) + 1e-6)

    alpha_post = [c for c in mdd_bd.columns if "alpha" in c and c.startswith("AB.") and any(ch in c for ch in ["P3", "Pz", "P4", "O1", "O2"])]
    mdd_bd["Posterior_Alpha"] = np.log10(mdd_bd[alpha_post].mean(axis=1) + 1e-6)

    f4_alpha = [c for c in mdd_bd.columns if "alpha" in c and c.startswith("AB.") and "F4" in c][0]
    f3_alpha = [c for c in mdd_bd.columns if "alpha" in c and c.startswith("AB.") and "F3" in c][0]
    mdd_bd["FAA_F4_F3"] = np.log(mdd_bd[f4_alpha] + 1e-6) - np.log(mdd_bd[f3_alpha] + 1e-6)

    f8_alpha = [c for c in mdd_bd.columns if "alpha" in c and c.startswith("AB.") and "F8" in c][0]
    f7_alpha = [c for c in mdd_bd.columns if "alpha" in c and c.startswith("AB.") and "F7" in c][0]
    mdd_bd["FAA_F8_F7"] = np.log(mdd_bd[f8_alpha] + 1e-6) - np.log(mdd_bd[f7_alpha] + 1e-6)

    delta_cols = [c for c in mdd_bd.columns if "delta" in c and c.startswith("AB.")]
    gamma_cols = [c for c in mdd_bd.columns if "gamma" in c and c.startswith("AB.")]
    all_theta = [c for c in mdd_bd.columns if "theta" in c and c.startswith("AB.")]
    all_beta = [c for c in mdd_bd.columns if ("beta" in c and "highbeta" not in c) and c.startswith("AB.")]
    all_highbeta = [c for c in mdd_bd.columns if "highbeta" in c and c.startswith("AB.")]
    mdd_bd["Spectral_Tilt_LF_HF"] = np.log10(mdd_bd[delta_cols + all_theta].mean(axis=1) + 1e-6) - np.log10(mdd_bd[all_beta + all_highbeta + gamma_cols].mean(axis=1) + 1e-6)

    ft_slow_coh = [c for c in mdd_bd.columns if c.startswith("COH.") and ("delta" in c or "theta" in c) and any(x in c for x in ["F8", "F3", "F7", "T3", "T5"])]
    mdd_bd["Fronto_Temporal_Slow_Coherence"] = mdd_bd[ft_slow_coh].mean(axis=1)

    fpm_coh = [c for c in mdd_bd.columns if c.startswith("COH.") and ("delta" in c or "theta" in c) and any(x in c for x in ["FP1.e.Fz", "FP2.e.Fz", "FP1.f.F4"])]
    mdd_bd["Frontopolar_Midline_Coherence"] = mdd_bd[fpm_coh].mean(axis=1)

    state_9d = [
        "Frontal_Theta", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
        "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"
    ]
    state_8d = [
        "Frontal_Theta_NoFp", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
        "Fronto_Temporal_Slow_Coherence"
    ]
    all_feats = [c for c in mdd_bd.columns if c.startswith("AB.") or c.startswith("COH.")]

    return mdd_bd, y, state_9d, state_8d, all_feats

def run_extended_benchmark():
    mdd_bd, y, state_9d, state_8d, all_feats = load_data()
    X_8d = mdd_bd[state_8d].values
    X_9d = mdd_bd[state_9d].values
    X_all = mdd_bd[all_feats].values

    seeds = [42, 100, 2023, 7, 999]

    # Models to benchmark
    benchmarks = [
        ("8-D Leave-Fp-Out", "Random Forest (100 Trees)", X_8d, "rf", False, 0),
        ("8-D Leave-Fp-Out", "Support Vector Machine (RBF Kernel)", X_8d, "rbf_svm", False, 0),
        ("8-D Leave-Fp-Out", "Gradient Boosting (GBDT)", X_8d, "gbdt", False, 0),
        ("8-D Leave-Fp-Out", "Ridge Classifier (L2)", X_8d, "ridge", False, 0),
        ("8-D Leave-Fp-Out", "Logistic Regression (L2)", X_8d, "lr", False, 0),
        ("8-D Leave-Fp-Out", "Linear SVM (C=0.1)", X_8d, "lin_svm", False, 0),
        ("9-D Canonical Biophysical", "Random Forest (100 Trees)", X_9d, "rf", False, 0),
        ("9-D Canonical Biophysical", "Gradient Boosting (GBDT)", X_9d, "gbdt", False, 0),
        ("9-D Canonical Biophysical", "Ridge Classifier (L2)", X_9d, "ridge", False, 0),
        ("Unsupervised PCA-9", "Ridge Classifier (L2)", X_all, "ridge", True, 9),
        ("Unsupervised PCA-9", "Gradient Boosting (GBDT)", X_all, "gbdt", True, 9),
        ("1,140-D Full Feature Space", "ElasticNet (L1+L2)", X_all, "en", False, 0),
        ("1,140-D Full Feature Space", "Lasso (L1 C=0.1)", X_all, "lasso", False, 0),
        ("1,140-D Full Feature Space", "Ridge (L2 C=0.1)", X_all, "ridge", False, 0),
    ]

    records = []
    oof_predictions = {}

    print("📊 Benchmarking extended model suite across 5 seeds (25 folds per model)...")
    for fset, mname, X_mat, mtype, use_pca, n_comp in benchmarks:
        aucs, baccs, praucs = [], [], []
        oof_per_seed = []
        for s in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            oof_p = np.zeros(len(y))
            for tr, te in skf.split(X_mat, y):
                scaler = StandardScaler().fit(X_mat[tr])
                X_tr = scaler.transform(X_mat[tr])
                X_te = scaler.transform(X_mat[te])

                if use_pca:
                    pca = PCA(n_components=n_comp, random_state=s).fit(X_tr)
                    X_tr = pca.transform(X_tr)
                    X_te = pca.transform(X_te)

                if mtype == "rf":
                    clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
                elif mtype == "gbdt":
                    clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)
                elif mtype == "ridge":
                    clf = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
                elif mtype == "lr":
                    clf = LogisticRegression(penalty="l2", C=1.0, solver="liblinear", random_state=s)
                elif mtype == "rbf_svm":
                    clf = SVC(kernel="rbf", C=1.0, probability=True, random_state=s)
                elif mtype == "lin_svm":
                    clf = SVC(kernel="linear", C=0.1, probability=True, random_state=s)
                elif mtype == "lasso":
                    clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", random_state=s)
                elif mtype == "en":
                    clf = SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=0.01, random_state=s)

                clf.fit(X_tr, y[tr])
                if hasattr(clf, "predict_proba"):
                    oof_p[te] = clf.predict_proba(X_te)[:, 1]
                else:
                    d = clf.decision_function(X_te)
                    oof_p[te] = 1 / (1 + np.exp(-d))

            auc_v = roc_auc_score(y, oof_p)
            bacc_v = balanced_accuracy_score(y, (oof_p >= 0.5).astype(int))
            p_prec, p_rec, _ = precision_recall_curve(y, oof_p)
            prauc_v = auc(p_rec, p_prec)

            aucs.append(auc_v)
            baccs.append(bacc_v)
            praucs.append(prauc_v)
            oof_per_seed.append(oof_p)

        key = f"{fset}::{mname}"
        oof_predictions[key] = oof_per_seed

        records.append({
            "Feature_Space": fset,
            "Model": mname,
            "Dimensionality": X_mat.shape[1] if not use_pca else n_comp,
            "Mean_AUC": np.mean(aucs),
            "Std_AUC": np.std(aucs),
            "Min_AUC": np.min(aucs),
            "Max_AUC": np.max(aucs),
            "Mean_Balanced_Acc": np.mean(baccs),
            "Std_Balanced_Acc": np.std(baccs),
            "Mean_PR_AUC": np.mean(praucs),
            "Std_PR_AUC": np.std(praucs)
        })
        print(f"  {fset:28s} | {mname:35s} : AUC = {np.mean(aucs):.3f} +/- {np.std(aucs):.3f} [{np.min(aucs):.3f}-{np.max(aucs):.3f}], BAcc = {np.mean(baccs)*100:.1f}%, PR-AUC = {np.mean(praucs):.3f}")

    # Random-9 baseline
    np.random.seed(42)
    rand_aucs, rand_baccs, rand_praucs = [], [], []
    for _ in range(10):
        idx = np.random.choice(len(all_feats), 9, replace=False)
        X_rand = X_all[:, idx]
        # eval seed 42
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_p = np.zeros(len(y))
        for tr, te in skf.split(X_rand, y):
            scaler = StandardScaler().fit(X_rand[tr])
            clf = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=42)
            clf.fit(scaler.transform(X_rand[tr]), y[tr])
            oof_p[te] = clf.predict_proba(scaler.transform(X_rand[te]))[:, 1]
        rand_aucs.append(roc_auc_score(y, oof_p))
        rand_baccs.append(balanced_accuracy_score(y, (oof_p >= 0.5).astype(int)))
        p_prec, p_rec, _ = precision_recall_curve(y, oof_p)
        rand_praucs.append(auc(p_rec, p_prec))

    records.append({
        "Feature_Space": "Random 9-Features Baseline",
        "Model": "Ridge (10 Random Draws)",
        "Dimensionality": 9,
        "Mean_AUC": np.mean(rand_aucs),
        "Std_AUC": np.std(rand_aucs),
        "Min_AUC": np.min(rand_aucs),
        "Max_AUC": np.max(rand_aucs),
        "Mean_Balanced_Acc": np.mean(rand_baccs),
        "Std_Balanced_Acc": np.std(rand_baccs),
        "Mean_PR_AUC": np.mean(rand_praucs),
        "Std_PR_AUC": np.std(rand_praucs)
    })
    print(f"  {'Random 9-Features Baseline':28s} | {'Ridge (10 Random Draws)':35s} : AUC = {np.mean(rand_aucs):.3f} +/- {np.std(rand_aucs):.3f} [{np.min(rand_aucs):.3f}-{np.max(rand_aucs):.3f}], BAcc = {np.mean(rand_baccs)*100:.1f}%, PR-AUC = {np.mean(rand_praucs):.3f}")

    df_models = pd.DataFrame(records)
    df_models.to_csv(AUDIT_DIR / "extended_models_mdd_vs_bd_benchmark.csv", index=False)

    # -------------------------------------------------------------
    # Paired Bootstrap Hypothesis Testing (N=2,000 iterations)
    # -------------------------------------------------------------
    print("\n🔬 Running Paired Bootstrap Hypothesis Testing (N=2,000)...")
    oof_rf = oof_predictions["8-D Leave-Fp-Out::Random Forest (100 Trees)"][0] # Seed 42
    oof_en = oof_predictions["1,140-D Full Feature Space::ElasticNet (L1+L2)"][0] # Seed 42
    oof_pca = oof_predictions["Unsupervised PCA-9::Ridge Classifier (L2)"][0] # Seed 42

    np.random.seed(42)
    n_boot = 2000
    boot_diffs_en = []
    boot_diffs_pca = []
    n_samples = len(y)

    for _ in range(n_boot):
        b_idx = np.random.choice(n_samples, n_samples, replace=True)
        if len(np.unique(y[b_idx])) < 2:
            continue
        auc_rf_b = roc_auc_score(y[b_idx], oof_rf[b_idx])
        auc_en_b = roc_auc_score(y[b_idx], oof_en[b_idx])
        auc_pca_b = roc_auc_score(y[b_idx], oof_pca[b_idx])
        boot_diffs_en.append(auc_rf_b - auc_en_b)
        boot_diffs_pca.append(auc_rf_b - auc_pca_b)

    boot_diffs_en = np.array(boot_diffs_en)
    boot_diffs_pca = np.array(boot_diffs_pca)

    delta_en = roc_auc_score(y, oof_rf) - roc_auc_score(y, oof_en)
    ci_en_low = np.percentile(boot_diffs_en, 2.5)
    ci_en_high = np.percentile(boot_diffs_en, 97.5)
    p_en = 2 * min(np.mean(boot_diffs_en <= 0), np.mean(boot_diffs_en >= 0))

    delta_pca = roc_auc_score(y, oof_rf) - roc_auc_score(y, oof_pca)
    ci_pca_low = np.percentile(boot_diffs_pca, 2.5)
    ci_pca_high = np.percentile(boot_diffs_pca, 97.5)
    p_pca = 2 * min(np.mean(boot_diffs_pca <= 0), np.mean(boot_diffs_pca >= 0))

    print(f"  8-D RF vs 1,140-D ElasticNet : Delta AUC = {delta_en:+.3f} [95% CI: {ci_en_low:+.3f}, {ci_en_high:+.3f}], Paired p = {p_en:.4f}")
    print(f"  8-D RF vs PCA-9 Ridge        : Delta AUC = {delta_pca:+.3f} [95% CI: {ci_pca_low:+.3f}, {ci_pca_high:+.3f}], Paired p = {p_pca:.4f}")

    # -------------------------------------------------------------
    # Diagnostic Permutation Testing (N=500 iterations)
    # -------------------------------------------------------------
    print("\n🎲 Running Diagnostic Permutation Testing (N=500 iterations)...")
    np.random.seed(42)
    n_perms = 500
    null_aucs_rf = []
    null_aucs_ridge = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for i in range(n_perms):
        y_perm = np.random.permutation(y)
        oof_rf_p = np.zeros(len(y))
        oof_ridge_p = np.zeros(len(y))
        for tr, te in skf.split(X_8d, y_perm):
            scaler = StandardScaler().fit(X_8d[tr])
            rf_m = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42).fit(scaler.transform(X_8d[tr]), y_perm[tr])
            ridge_m = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=42).fit(scaler.transform(X_8d[tr]), y_perm[tr])
            oof_rf_p[te] = rf_m.predict_proba(scaler.transform(X_8d[te]))[:, 1]
            oof_ridge_p[te] = ridge_m.predict_proba(scaler.transform(X_8d[te]))[:, 1]
        null_aucs_rf.append(roc_auc_score(y_perm, oof_rf_p))
        null_aucs_ridge.append(roc_auc_score(y_perm, oof_ridge_p))

    null_aucs_rf = np.array(null_aucs_rf)
    null_aucs_ridge = np.array(null_aucs_ridge)

    obs_rf = roc_auc_score(y, oof_rf)
    obs_ridge = roc_auc_score(y, oof_predictions["8-D Leave-Fp-Out::Ridge Classifier (L2)"][0])

    p_perm_rf = (np.sum(null_aucs_rf >= obs_rf) + 1) / (n_perms + 1)
    p_perm_ridge = (np.sum(null_aucs_ridge >= obs_ridge) + 1) / (n_perms + 1)

    print(f"  8-D RF Observed AUC={obs_rf:.3f} | Null: Mean={np.mean(null_aucs_rf):.3f} +/- {np.std(null_aucs_rf):.3f}, 95th={np.percentile(null_aucs_rf, 95):.3f} | p_perm = {p_perm_rf:.4f}")
    print(f"  8-D Ridge Observed AUC={obs_ridge:.3f} | Null: Mean={np.mean(null_aucs_ridge):.3f} +/- {np.std(null_aucs_ridge):.3f}, 95th={np.percentile(null_aucs_ridge, 95):.3f} | p_perm = {p_perm_ridge:.4f}")

    # Save summary of hypothesis tests
    tests_df = pd.DataFrame([
        {"Test": "Paired Bootstrap (N=2000)", "Comparison": "8-D RF vs 1,140-D ElasticNet", "Observed_Delta": delta_en, "CI_Low_95": ci_en_low, "CI_High_95": ci_en_high, "p_value": p_en},
        {"Test": "Paired Bootstrap (N=2000)", "Comparison": "8-D RF vs PCA-9 Ridge", "Observed_Delta": delta_pca, "CI_Low_95": ci_pca_low, "CI_High_95": ci_pca_high, "p_value": p_pca},
        {"Test": "Permutation Test (N=500)", "Comparison": "8-D RF vs Null Shuffled Labels", "Observed_Delta": obs_rf - np.mean(null_aucs_rf), "CI_Low_95": np.percentile(null_aucs_rf, 5), "CI_High_95": np.percentile(null_aucs_rf, 95), "p_value": p_perm_rf},
        {"Test": "Permutation Test (N=500)", "Comparison": "8-D Ridge vs Null Shuffled Labels", "Observed_Delta": obs_ridge - np.mean(null_aucs_ridge), "CI_Low_95": np.percentile(null_aucs_ridge, 5), "CI_High_95": np.percentile(null_aucs_ridge, 95), "p_value": p_perm_ridge},
    ])
    tests_df.to_csv(AUDIT_DIR / "mdd_vs_bd_bootstrap_and_permutation_tests.csv", index=False)
    print(f"\n✅ All tests completed and exported to {AUDIT_DIR}")

if __name__ == "__main__":
    run_extended_benchmark()
