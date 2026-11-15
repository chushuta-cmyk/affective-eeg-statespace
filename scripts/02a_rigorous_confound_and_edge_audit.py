#!/usr/bin/env python3
"""
scripts/02a_rigorous_confound_and_edge_audit.py
------------------------------------------------
Comprehensive, publication-grade confound audit, edge scanning, split-half validation,
cross-frequency profiling, TOST equivalence testing, and fair benchmark evaluation.

Follows strict guidelines:
1. Edge scanning across all 171 edges in delta & theta with split-half replication.
2. Cross-frequency band checks (delta through gamma) for frontopolar edges.
3. ANCOVA controlling for Age + Sex + Education + IQ + Global Mean Coherence.
4. MICE imputation for missing demographic variables (Education: 15, IQ: 13).
5. TOST (Two One-Sided Tests) equivalence testing for Anxiety vs. MDD.
6. Multi-seed repeated cross-validation with fair baselines (EN, PCA-9, Random-9).
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
AUDIT_DIR = REPORTS_DIR / "confound_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

def load_and_impute_dataset():
    print("📁 Ingesting Boramae master CSV and handling missing covariates...")
    csv_file = RAW_DIR / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
    df = pd.read_csv(csv_file)
    
    # Clean Unnamed artifact column if present
    if "Unnamed: 122" in df.columns:
        df = df.drop(columns=["Unnamed: 122"])
        
    print(f"  Loaded raw matrix: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Missing before imputation: Education={df['education'].isnull().sum()}, IQ={df['IQ'].isnull().sum()}")
    
    # Impute missing Education and IQ using MICE (IterativeImputer with Bayesian Ridge)
    covariate_cols = ["age", "education", "IQ"]
    imputer = IterativeImputer(random_state=42, max_iter=20)
    df[covariate_cols] = imputer.fit_transform(df[covariate_cols])
    print(f"  Missing after MICE imputation: Education={df['education'].isnull().sum()}, IQ={df['IQ'].isnull().sum()}")
    
    # Global Mean Coherence across all 1,026 coherence edges
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    df["Global_Mean_Coherence"] = df[coh_cols].mean(axis=1)
    
    # Delta and Theta mean global coherence
    coh_delta_cols = [c for c in df.columns if c.startswith("COH.A.delta")]
    coh_theta_cols = [c for c in df.columns if c.startswith("COH.B.theta")]
    coh_gamma_cols = [c for c in df.columns if c.startswith("COH.F.gamma")]
    
    df["Global_Delta_Coherence"] = df[coh_delta_cols].mean(axis=1)
    df["Global_Theta_Coherence"] = df[coh_theta_cols].mean(axis=1)
    df["Global_Gamma_Coherence"] = df[coh_gamma_cols].mean(axis=1)
    
    # Canonical 9-D features
    theta_frontal = [c for c in df.columns if "theta" in c and c.startswith("AB.") and any(ch in c for ch in ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"])]
    df["Frontal_Theta"] = np.log10(df[theta_frontal].mean(axis=1) + 1e-6)
    
    beta_central = [c for c in df.columns if ("beta" in c and "highbeta" not in c) and c.startswith("AB.") and any(ch in c for ch in ["C3", "Cz", "C4"])]
    df["Central_Beta"] = np.log10(df[beta_central].mean(axis=1) + 1e-6)
    
    highbeta_cols = [c for c in df.columns if "highbeta" in c and c.startswith("AB.") and any(ch in c for ch in ["F3", "Fz", "F4", "C3", "Cz", "C4"])]
    df["High_Beta"] = np.log10(df[highbeta_cols].mean(axis=1) + 1e-6)
    
    alpha_post = [c for c in df.columns if "alpha" in c and c.startswith("AB.") and any(ch in c for ch in ["P3", "Pz", "P4", "O1", "O2"])]
    df["Posterior_Alpha"] = np.log10(df[alpha_post].mean(axis=1) + 1e-6)
    
    f4_alpha = [c for c in df.columns if "alpha" in c and c.startswith("AB.") and "F4" in c][0]
    f3_alpha = [c for c in df.columns if "alpha" in c and c.startswith("AB.") and "F3" in c][0]
    df["FAA_F4_F3"] = np.log(df[f4_alpha] + 1e-6) - np.log(df[f3_alpha] + 1e-6)
    
    f8_alpha = [c for c in df.columns if "alpha" in c and c.startswith("AB.") and "F8" in c][0]
    f7_alpha = [c for c in df.columns if "alpha" in c and c.startswith("AB.") and "F7" in c][0]
    df["FAA_F8_F7"] = np.log(df[f8_alpha] + 1e-6) - np.log(df[f7_alpha] + 1e-6)
    
    delta_cols = [c for c in df.columns if "delta" in c and c.startswith("AB.")]
    gamma_cols = [c for c in df.columns if "gamma" in c and c.startswith("AB.")]
    all_theta = [c for c in df.columns if "theta" in c and c.startswith("AB.")]
    all_beta = [c for c in df.columns if ("beta" in c and "highbeta" not in c) and c.startswith("AB.")]
    all_highbeta = [c for c in df.columns if "highbeta" in c and c.startswith("AB.")]
    df["Spectral_Tilt_LF_HF"] = np.log10(df[delta_cols + all_theta].mean(axis=1) + 1e-6) - np.log10(df[all_beta + all_highbeta + gamma_cols].mean(axis=1) + 1e-6)
    
    ft_slow_coh = [c for c in df.columns if c.startswith("COH.") and ("delta" in c or "theta" in c) and any(x in c for x in ["F8", "F3", "F7", "T3", "T5"])]
    df["Fronto_Temporal_Slow_Coherence"] = df[ft_slow_coh].mean(axis=1)
    
    fpm_coh = [c for c in df.columns if c.startswith("COH.") and ("delta" in c or "theta" in c) and any(x in c for x in ["FP1.e.Fz", "FP2.e.Fz", "FP1.f.F4"])]
    df["Frontopolar_Midline_Coherence"] = df[fpm_coh].mean(axis=1)
    
    return df

def audit_171_edges_and_split_half(df):
    print("\n🔍 --- Test 1: Full 171-Edge Scanning & Split-Half Winner's Curse Check ---")
    
    mdd_hc = df[df["specific.disorder"].isin(["Depressive disorder", "Healthy control"])].copy()
    mdd_hc["is_mdd"] = (mdd_hc["specific.disorder"] == "Depressive disorder").astype(int)
    
    coh_delta = [c for c in df.columns if c.startswith("COH.A.delta")]
    
    # 1. Full-sample Edge Ranking
    edge_records = []
    for col in coh_delta:
        edge_name = ".".join(col.split(".")[3:])
        v_mdd = mdd_hc[mdd_hc["is_mdd"] == 1][col].values
        v_hc = mdd_hc[mdd_hc["is_mdd"] == 0][col].values
        
        n1, n2 = len(v_mdd), len(v_hc)
        s_pool = np.sqrt(((n1 - 1)*np.var(v_mdd, ddof=1) + (n2 - 1)*np.var(v_hc, ddof=1)) / (n1 + n2 - 2))
        d_val = (np.mean(v_mdd) - np.mean(v_hc)) / s_pool
        t_stat, p_val = stats.ttest_ind(v_mdd, v_hc, equal_var=False)
        
        edge_records.append({
            "col": col,
            "edge": edge_name,
            "d_full": d_val,
            "t_stat": t_stat,
            "p_val": p_val,
            "has_fp": ("FP1" in edge_name or "FP2" in edge_name)
        })
        
    edge_df = pd.DataFrame(edge_records)
    edge_df["rank"] = edge_df["d_full"].rank(ascending=True).astype(int)
    edge_df = edge_df.sort_values("rank")
    
    # Save full ranking
    edge_df.to_csv(AUDIT_DIR / "delta_171_edge_full_ranking.csv", index=False)
    print(f"  Full 171 delta edges ranked. Top 5 most negative edges (MDD vs HC):")
    for _, r in edge_df.head(5).iterrows():
        print(f"    Rank {r['rank']:2d}: {r['edge']:20s} d = {r['d_full']:+.3f}, p = {r['p_val']:.2e} (Fp edge: {r['has_fp']})")
        
    # 2. Split-Half Validation (50% Discovery, 50% Replication)
    np.random.seed(42)
    # Stratified split
    mdd_idx = mdd_hc[mdd_hc["is_mdd"] == 1].index.values
    hc_idx = mdd_hc[mdd_hc["is_mdd"] == 0].index.values
    
    disc_mdd = np.random.choice(mdd_idx, len(mdd_idx)//2, replace=False)
    repl_mdd = np.setdiff1d(mdd_idx, disc_mdd)
    
    disc_hc = np.random.choice(hc_idx, len(hc_idx)//2, replace=False)
    repl_hc = np.setdiff1d(hc_idx, disc_hc)
    
    disc_df = mdd_hc.loc[np.concatenate([disc_mdd, disc_hc])]
    repl_df = mdd_hc.loc[np.concatenate([repl_mdd, repl_hc])]
    
    print(f"\n  Split-half design: Discovery (N={len(disc_df)}: {len(disc_mdd)} MDD / {len(disc_hc)} HC) vs Replication (N={len(repl_df)}: {len(repl_mdd)} MDD / {len(repl_hc)} HC)")
    
    split_records = []
    for col in coh_delta:
        edge_name = ".".join(col.split(".")[3:])
        # Discovery
        d_disc = (disc_df[disc_df["is_mdd"] == 1][col].mean() - disc_df[disc_df["is_mdd"] == 0][col].mean()) / \
                 np.sqrt((disc_df[disc_df["is_mdd"] == 1][col].var() + disc_df[disc_df["is_mdd"] == 0][col].var()) / 2)
        # Replication
        d_repl = (repl_df[repl_df["is_mdd"] == 1][col].mean() - repl_df[repl_df["is_mdd"] == 0][col].mean()) / \
                 np.sqrt((repl_df[repl_df["is_mdd"] == 1][col].var() + repl_df[repl_df["is_mdd"] == 0][col].var()) / 2)
        t_repl, p_repl = stats.ttest_ind(repl_df[repl_df["is_mdd"] == 1][col], repl_df[repl_df["is_mdd"] == 0][col], equal_var=False)
        
        split_records.append({
            "edge": edge_name,
            "d_discovery": d_disc,
            "d_replication": d_repl,
            "shrinkage_pct": (d_disc - d_repl) / d_disc * 100 if d_disc != 0 else 0,
            "t_replication": t_repl,
            "p_replication": p_repl
        })
        
    split_df = pd.DataFrame(split_records)
    split_df["disc_rank"] = split_df["d_discovery"].rank().astype(int)
    split_df = split_df.sort_values("disc_rank")
    
    split_df.to_csv(AUDIT_DIR / "delta_split_half_shrinkage.csv", index=False)
    print("  Top 5 edges selected in Discovery and their honest Replication effect size:")
    for _, r in split_df.head(5).iterrows():
        print(f"    Disc Rank {r['disc_rank']:2d}: {r['edge']:18s} | Discovery d = {r['d_discovery']:+.3f} -> Replication d = {r['d_replication']:+.3f} (p_repl = {r['p_replication']:.3e})")
        
    return edge_df, split_df

def audit_cross_frequency_profile(df):
    print("\n🔍 --- Test 2: Cross-Frequency Profile for Frontopolar Edges ---")
    mdd = df[df["specific.disorder"] == "Depressive disorder"]
    hc = df[df["specific.disorder"] == "Healthy control"]
    
    bands = [
        ("Delta (1-4 Hz)", "COH.A.delta"),
        ("Theta (4-8 Hz)", "COH.B.theta"),
        ("Alpha (8-12 Hz)", "COH.C.alpha"),
        ("Beta (12-25 Hz)", "COH.D.beta"),
        ("High Beta (25-30 Hz)", "COH.E.highbeta"),
        ("Gamma (30-40 Hz)", "COH.F.gamma")
    ]
    
    target_edges = ["a.FP1.e.Fz", "b.FP2.e.Fz", "a.FP1.b.FP2", "m.T5.n.P3"]
    records = []
    
    for band_name, prefix in bands:
        all_cols = [c for c in df.columns if c.startswith(prefix)]
        # compute d for all 171 edges in this band
        band_d = {}
        for c in all_cols:
            edge_short = ".".join(c.split(".")[3:])
            d = (mdd[c].mean() - hc[c].mean()) / np.sqrt((mdd[c].var() + hc[c].var())/2)
            band_d[edge_short] = d
        sorted_edges = sorted(band_d.items(), key=lambda x: x[1])
        edge_to_rank = {k: i+1 for i, (k, _) in enumerate(sorted_edges)}
        
        for t_edge in target_edges:
            records.append({
                "band": band_name,
                "edge": t_edge,
                "cohens_d": band_d.get(t_edge, np.nan),
                "rank_out_of_171": edge_to_rank.get(t_edge, np.nan),
                "mean_mdd": mdd[f"{prefix}.{t_edge}"].mean(),
                "mean_hc": hc[f"{prefix}.{t_edge}"].mean()
            })
            
    freq_df = pd.DataFrame(records)
    freq_df.to_csv(AUDIT_DIR / "frontopolar_cross_frequency_profile.csv", index=False)
    
    print("  Cross-frequency profile for FP1-Fz (a.FP1.e.Fz):")
    for _, r in freq_df[freq_df["edge"] == "a.FP1.e.Fz"].iterrows():
        print(f"    {r['band']:20s}: d = {r['cohens_d']:+.3f} (Rank {r['rank_out_of_171']:2d}/171), MDD={r['mean_mdd']:.1f} vs HC={r['mean_hc']:.1f}")
        
    print("\n  Cross-frequency profile for FP1-FP2 adjacent pair (a.FP1.b.FP2):")
    for _, r in freq_df[freq_df["edge"] == "a.FP1.b.FP2"].iterrows():
        print(f"    {r['band']:20s}: d = {r['cohens_d']:+.3f} (Rank {r['rank_out_of_171']:2d}/171), MDD={r['mean_mdd']:.1f} vs HC={r['mean_hc']:.1f}")

def run_ancova_with_covariates_and_global_mean(df):
    print("\n🔍 --- Test 3: ANCOVA with Demographics (Age, Sex, Edu, IQ) and Global Mean Coherence ---")
    
    comparisons = [
        ("MDD vs. HC", "Depressive disorder", "Healthy control"),
        ("Bipolar vs. HC", "Bipolar disorder", "Healthy control"),
        ("Panic vs. HC", "Panic disorder", "Healthy control"),
        ("Social Anxiety vs. HC", "Social anxiety disorder", "Healthy control"),
        ("Schizophrenia vs. HC", "Schizophrenia", "Healthy control"),
        ("PTSD vs. HC", "Posttraumatic stress disorder", "Healthy control"),
        ("Alcohol Disorder vs. HC", "Alcohol use disorder", "Healthy control"),
        ("MDD vs. Bipolar", "Bipolar disorder", "Depressive disorder"),
        ("Anxiety vs. MDD", "Panic disorder", "Depressive disorder")
    ]
    
    target_markers = [
        "Frontopolar_Midline_Coherence",
        "Central_Beta",
        "Fronto_Temporal_Slow_Coherence",
        "Frontal_Theta",
        "Spectral_Tilt_LF_HF"
    ]
    
    ancova_records = []
    
    for comp_name, g1_name, g2_name in comparisons:
        sub_df = df[df["specific.disorder"].isin([g1_name, g2_name])].copy()
        sub_df["target_group"] = (sub_df["specific.disorder"] == g1_name).astype(int)
        
        for marker in target_markers:
            # 1. Unadjusted Welch t-test & Cohen's d
            v1 = sub_df[sub_df["target_group"] == 1][marker].values
            v0 = sub_df[sub_df["target_group"] == 0][marker].values
            n1, n0 = len(v1), len(v0)
            s_pool = np.sqrt(((n1-1)*np.var(v1, ddof=1) + (n0-1)*np.var(v0, ddof=1)) / (n1 + n0 - 2))
            d_unadj = (np.mean(v1) - np.mean(v0)) / s_pool
            t_unadj, p_unadj = stats.ttest_ind(v1, v0, equal_var=False)
            
            # 2. Model 1: Adjusted for Age + Sex + Education + IQ
            mod1 = ols(f"{marker} ~ target_group + age + C(sex) + education + IQ", data=sub_df).fit()
            t_adj_demog = mod1.tvalues["target_group"]
            p_adj_demog = mod1.pvalues["target_group"]
            # Convert t-value to partial Cohen's d: d = 2*t / sqrt(df_resid)
            d_adj_demog = 2 * t_adj_demog / np.sqrt(mod1.df_resid)
            
            # 3. Model 2: Adjusted for Demographics + Global Mean Coherence
            mod2 = ols(f"{marker} ~ target_group + age + C(sex) + education + IQ + Global_Mean_Coherence", data=sub_df).fit()
            t_adj_global = mod2.tvalues["target_group"]
            p_adj_global = mod2.pvalues["target_group"]
            d_adj_global = 2 * t_adj_global / np.sqrt(mod2.df_resid)
            
            ancova_records.append({
                "contrast": comp_name,
                "marker": marker,
                "n_case": n1,
                "n_control": n0,
                "d_unadjusted": d_unadj,
                "p_unadjusted": p_unadj,
                "d_adj_demographics": d_adj_demog,
                "p_adj_demographics": p_adj_demog,
                "d_adj_demog_plus_global_coh": d_adj_global,
                "p_adj_demog_plus_global_coh": p_adj_global
            })
            
    res_df = pd.DataFrame(ancova_records)
    # Apply FDR across all tests
    _, q_unadj, _, _ = multipletests(res_df["p_unadjusted"], method="fdr_bh")
    _, q_adj1, _, _ = multipletests(res_df["p_adj_demographics"], method="fdr_bh")
    _, q_adj2, _, _ = multipletests(res_df["p_adj_demog_plus_global_coh"], method="fdr_bh")
    
    res_df["fdr_q_unadj"] = q_unadj
    res_df["fdr_q_adj_demog"] = q_adj1
    res_df["fdr_q_adj_global"] = q_adj2
    
    res_df.to_csv(AUDIT_DIR / "ancova_covariate_and_global_mean_audit.csv", index=False)
    
    print("  Key Contrasts Under Three Levels of Control (Unadjusted -> +Demographics -> +Global Mean):")
    key_rows = res_df[res_df["contrast"].isin(["MDD vs. HC", "Bipolar vs. HC", "Panic vs. HC", "MDD vs. Bipolar"])]
    for _, r in key_rows.iterrows():
        print(f"    {r['contrast']:18s} | {r['marker']:30s} : d_unadj={r['d_unadjusted']:+.3f} (q={r['fdr_q_unadj']:.2e}) -> d_demog={r['d_adj_demographics']:+.3f} (q={r['fdr_q_adj_demog']:.2e}) -> d_global={r['d_adj_demog_plus_global_coh']:+.3f} (q={r['fdr_q_adj_global']:.2e})")

def run_tost_equivalence_testing(df):
    print("\n🔍 --- Test 4: Two One-Sided Tests (TOST) Equivalence for Anxiety vs. Unipolar MDD ---")
    
    mdd = df[df["specific.disorder"] == "Depressive disorder"]
    # Aggregated Anxiety (Panic + SAD)
    anx = df[df["specific.disorder"].isin(["Panic disorder", "Social anxiety disorder"])]
    
    markers = [
        ("Frontopolar_Midline_Coherence", 0.20),
        ("Frontopolar_Midline_Coherence", 0.30),
        ("Central_Beta", 0.20),
        ("Central_Beta", 0.30),
        ("Frontal_Theta", 0.20),
        ("Frontal_Theta", 0.30),
        ("Spectral_Tilt_LF_HF", 0.20),
        ("Spectral_Tilt_LF_HF", 0.30)
    ]
    
    tost_records = []
    print(f"  Sample sizes: Anxiety (N={len(anx)}) vs. Unipolar MDD (N={len(mdd)})")
    
    for marker, delta_bound in markers:
        x1 = anx[marker].values
        x2 = mdd[marker].values
        n1, n2 = len(x1), len(x2)
        m1, m2 = np.mean(x1), np.mean(x2)
        s1, s2 = np.std(x1, ddof=1), np.std(x2, ddof=1)
        
        s_pool = np.sqrt(((n1 - 1)*s1**2 + (n2 - 1)*s2**2) / (n1 + n2 - 2))
        se_diff = s_pool * np.sqrt(1/n1 + 1/n2)
        d_val = (m1 - m2) / s_pool
        
        # Upper and lower raw bound corresponding to Cohen's d bound
        bound_raw = delta_bound * s_pool
        
        # Test 1: (m1 - m2) > -bound_raw
        t_lower = (m1 - m2 - (-bound_raw)) / se_diff
        df_deg = n1 + n2 - 2
        p_lower = 1 - stats.t.cdf(t_lower, df=df_deg)
        
        # Test 2: (m1 - m2) < +bound_raw
        t_upper = (m1 - m2 - bound_raw) / se_diff
        p_upper = stats.t.cdf(t_upper, df=df_deg)
        
        p_tost = max(p_lower, p_upper)
        is_equivalent = p_tost < 0.05
        
        tost_records.append({
            "marker": marker,
            "equivalence_bound_d": delta_bound,
            "cohens_d": d_val,
            "mean_anx": m1,
            "mean_mdd": m2,
            "p_lower": p_lower,
            "p_upper": p_upper,
            "p_tost": p_tost,
            "is_statistically_equivalent": is_equivalent
        })
        
    tost_df = pd.DataFrame(tost_records)
    tost_df.to_csv(AUDIT_DIR / "tost_anxiety_vs_mdd_equivalence.csv", index=False)
    
    print("  TOST Results (Anxiety vs. MDD):")
    for _, r in tost_df.iterrows():
        eq_str = "EQUIVALENT (p < 0.05)" if r["is_statistically_equivalent"] else "Inconclusive"
        print(f"    {r['marker']:30s} | Bound Δ=±{r['equivalence_bound_d']:.2f} : observed d = {r['cohens_d']:+.3f}, p_TOST = {r['p_tost']:.4f} -> {eq_str}")

def run_repeated_cv_fair_baselines(df):
    print("\n🔍 --- Test 5: Multi-Seed Repeated Stratified CV with Fair Baselines (MDD vs. BD) ---")
    
    mdd_bd = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy()
    y = (mdd_bd["specific.disorder"] == "Bipolar disorder").astype(int).values
    
    all_feats = [c for c in mdd_bd.columns if c.startswith("AB.") or c.startswith("COH.")]
    state_feats = [
        "Frontal_Theta", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
        "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"
    ]
    
    X_all = mdd_bd[all_feats].values
    X_9d = mdd_bd[state_feats].values
    
    seeds = [42, 100, 2023, 7, 999]
    
    def eval_suite(X_mat, m_type="ridge", use_pca=False, n_comp=9):
        aucs = []
        baccs = []
        for s in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            oof_probs = np.zeros(len(y))
            for tr_idx, te_idx in skf.split(X_mat, y):
                X_tr, X_te = X_mat[tr_idx], X_mat[te_idx]
                y_tr = y[tr_idx]
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_te = scaler.transform(X_te)
                
                if use_pca:
                    pca = PCA(n_components=n_comp, random_state=s)
                    X_tr = pca.fit_transform(X_tr)
                    X_te = pca.transform(X_te)
                    
                if m_type == "ridge":
                    clf = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=s)
                elif m_type == "lasso":
                    clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", random_state=s)
                elif m_type == "en":
                    clf = SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=0.01, random_state=s)
                elif m_type == "rf":
                    clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
                elif m_type == "gbdt":
                    clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)
                    
                clf.fit(X_tr, y_tr)
                if hasattr(clf, "predict_proba"):
                    oof_probs[te_idx] = clf.predict_proba(X_te)[:, 1]
                else:
                    d = clf.decision_function(X_te)
                    oof_probs[te_idx] = 1 / (1 + np.exp(-d))
                    
            aucs.append(roc_auc_score(y, oof_probs))
            preds = (oof_probs >= 0.5).astype(int)
            baccs.append(balanced_accuracy_score(y, preds))
        return np.mean(aucs), np.std(aucs), aucs, np.mean(baccs), np.std(baccs)

    benchmark_configs = [
        ("9-D Canonical Biophysical", "Random Forest (100 Trees)", X_9d, "rf", False, 0),
        ("9-D Canonical Biophysical", "Gradient Boosting (GBDT)", X_9d, "gbdt", False, 0),
        ("9-D Canonical Biophysical", "Ridge Classifier (L2)", X_9d, "ridge", False, 0),
        ("1,140-D Full (All Features)", "ElasticNet (L1+L2)", X_all, "en", False, 0),
        ("1,140-D Full (All Features)", "Ridge (L2 C=0.1)", X_all, "ridge", False, 0),
        ("1,140-D Full (All Features)", "Lasso (L1 C=0.1)", X_all, "lasso", False, 0),
        ("1,140-D PCA-9 (Unsupervised)", "Ridge Classifier (L2)", X_all, "ridge", True, 9),
        ("1,140-D PCA-9 (Unsupervised)", "Gradient Boosting (GBDT)", X_all, "gbdt", True, 9)
    ]
    
    bench_records = []
    print("  Running multi-seed CV across 8 model configurations...")
    for fset, mname, X_m, m_type, use_pca, nc in benchmark_configs:
        m_auc, s_auc, all_aucs, m_bacc, s_bacc = eval_suite(X_m, m_type=m_type, use_pca=use_pca, n_comp=nc)
        bench_records.append({
            "feature_set": fset,
            "model": mname,
            "mean_auc": m_auc,
            "std_auc": s_auc,
            "seed_aucs": all_aucs,
            "mean_balanced_acc": m_bacc,
            "std_balanced_acc": s_bacc
        })
        print(f"    {fset:30s} | {mname:25s} : AUC = {m_auc:.3f} ± {s_auc:.3f} | BAcc = {m_bacc*100:.1f}%")
        
    # Random 9 Features Baseline (10 draws)
    np.random.seed(42)
    rand_aucs, rand_baccs = [], []
    for _ in range(10):
        idx = np.random.choice(len(all_feats), 9, replace=False)
        m_auc, s_auc, _, m_bacc, _ = eval_suite(X_all[:, idx], m_type="ridge")
        rand_aucs.append(m_auc)
        rand_baccs.append(m_bacc)
        
    bench_records.append({
        "feature_set": "Random 9-Features Baseline",
        "model": "Ridge (10 random draws)",
        "mean_auc": np.mean(rand_aucs),
        "std_auc": np.std(rand_aucs),
        "seed_aucs": rand_aucs,
        "mean_balanced_acc": np.mean(rand_baccs),
        "std_balanced_acc": np.std(rand_baccs)
    })
    print(f"    {'Random 9-Features Baseline':30s} | {'Ridge (10 random draws)':25s} : AUC = {np.mean(rand_aucs):.3f} ± {np.std(rand_aucs):.3f} | BAcc = {np.mean(rand_baccs)*100:.1f}%")
    
    bench_df = pd.DataFrame(bench_records)
    bench_df.to_csv(AUDIT_DIR / "repeated_cv_fair_baselines_mdd_vs_bd.csv", index=False)

def main():
    print("=" * 80)
    print("🚀 EXECUTING RIGOROUS CONFOUND, EDGE SCAN, TOST & BENCHMARK AUDIT")
    print("=" * 80)
    
    df = load_and_impute_dataset()
    audit_171_edges_and_split_half(df)
    audit_cross_frequency_profile(df)
    run_ancova_with_covariates_and_global_mean(df)
    run_tost_equivalence_testing(df)
    run_repeated_cv_fair_baselines(df)
    
    print("\n" + "=" * 80)
    print("✅ AUDIT COMPLETE! All sensitive checks and reports written to:")
    print(f"   {AUDIT_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    main()
