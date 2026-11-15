#!/usr/bin/env python3
"""
scripts/02_extract_biophysical_statespace.py
--------------------------------------------
Computes the 2D/3D biophysical state-space coordinates and comprehensive
transdiagnostic statistical contrast table across Anxiety, Unipolar Depression,
Bipolar Disorder, Schizophrenia, and Healthy Controls (N=945).
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def compute_statespace_features():
    print("🧠 Extracting Biophysical State-Space Markers...")
    csv_file = RAW_DIR / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
    df = pd.read_csv(csv_file)

    # 1. Frontal Theta Power (Fp1, Fp2, F7, F3, Fz, F4, F8)
    theta_frontal = [c for c in df.columns if 'theta' in c and c.startswith('AB.') and any(ch in c for ch in ['FP1', 'FP2', 'F7', 'F3', 'Fz', 'F4', 'F8'])]
    df['Frontal_Theta'] = np.log10(df[theta_frontal].mean(axis=1) + 1e-6)

    # 2. Central Beta Power (Arousal / Sensorimotor)
    beta_central = [c for c in df.columns if ('beta' in c and 'highbeta' not in c) and c.startswith('AB.') and any(ch in c for ch in ['C3', 'Cz', 'C4'])]
    df['Central_Beta'] = np.log10(df[beta_central].mean(axis=1) + 1e-6)

    # 3. High Beta Power (Hyperarousal / Cortical Excitability)
    highbeta_cols = [c for c in df.columns if 'highbeta' in c and c.startswith('AB.') and any(ch in c for ch in ['F3', 'Fz', 'F4', 'C3', 'Cz', 'C4'])]
    df['High_Beta'] = np.log10(df[highbeta_cols].mean(axis=1) + 1e-6)

    # 4. Posterior Alpha Power (P3, Pz, P4, O1, O2)
    alpha_post = [c for c in df.columns if 'alpha' in c and c.startswith('AB.') and any(ch in c for ch in ['P3', 'Pz', 'P4', 'O1', 'O2'])]
    df['Posterior_Alpha'] = np.log10(df[alpha_post].mean(axis=1) + 1e-6)

    # 5. Frontal Alpha Asymmetry (FAA = ln(F4) - ln(F3))
    f4_alpha = [c for c in df.columns if 'alpha' in c and c.startswith('AB.') and 'F4' in c][0]
    f3_alpha = [c for c in df.columns if 'alpha' in c and c.startswith('AB.') and 'F3' in c][0]
    df['FAA_F4_F3'] = np.log(df[f4_alpha] + 1e-6) - np.log(df[f3_alpha] + 1e-6)

    # 6. Lateral Frontal Alpha Asymmetry (FAA_lateral = ln(F8) - ln(F7))
    f8_alpha = [c for c in df.columns if 'alpha' in c and c.startswith('AB.') and 'F8' in c][0]
    f7_alpha = [c for c in df.columns if 'alpha' in c and c.startswith('AB.') and 'F7' in c][0]
    df['FAA_F8_F7'] = np.log(df[f8_alpha] + 1e-6) - np.log(df[f7_alpha] + 1e-6)

    # 7. Spectral Tilt / Approximate Aperiodic Exponent proxy: log(LF) - log(HF)
    delta_cols = [c for c in df.columns if 'delta' in c and c.startswith('AB.')]
    gamma_cols = [c for c in df.columns if 'gamma' in c and c.startswith('AB.')]
    all_theta = [c for c in df.columns if 'theta' in c and c.startswith('AB.')]
    all_beta = [c for c in df.columns if ('beta' in c and 'highbeta' not in c) and c.startswith('AB.')]
    all_highbeta = [c for c in df.columns if 'highbeta' in c and c.startswith('AB.')]

    df['LF_Power'] = np.log10(df[delta_cols + all_theta].mean(axis=1) + 1e-6)
    df['HF_Power'] = np.log10(df[all_beta + all_highbeta + gamma_cols].mean(axis=1) + 1e-6)
    df['Spectral_Tilt_LF_HF'] = df['LF_Power'] - df['HF_Power']  # Higher = steeper tilt (slowing), Lower = flatter tilt (hyperarousal)

    # 8. Fronto-Temporal Slow Wave Functional Coherence (Delta + Theta on F8, F3, F7, T3, T5)
    ft_slow_coh = [c for c in df.columns if c.startswith('COH.') and ('delta' in c or 'theta' in c) and any(x in c for x in ['F8', 'F3', 'F7', 'T3', 'T5'])]
    df['Fronto_Temporal_Slow_Coherence'] = df[ft_slow_coh].mean(axis=1)

    # 9. Frontopolar-Midline Coherence (FP1/FP2 with Fz/F4)
    fpm_coh = [c for c in df.columns if c.startswith('COH.') and ('delta' in c or 'theta' in c) and any(x in c for x in ['FP1.e.Fz', 'FP2.e.Fz', 'FP1.f.F4'])]
    df['Frontopolar_Midline_Coherence'] = df[fpm_coh].mean(axis=1)

    # Save processed dataset
    out_csv = PROCESSED_DIR / "brmh_biophysical_statespace.csv"
    df.to_csv(out_csv, index=False)
    print(f"✓ Processed state-space dataframe saved to: {out_csv} ({df.shape[0]} rows, {df.shape[1]} cols)")
    return df

def run_statistical_contrasts(df):
    print("\n📊 Computing Transdiagnostic Group Contrasts with Benjamini-Hochberg FDR Control...")

    # Define groups
    groups = {
        "HC": df[df["specific.disorder"] == "Healthy control"],
        "MDD": df[df["specific.disorder"] == "Depressive disorder"],
        "BD": df[df["specific.disorder"] == "Bipolar disorder"],
        "Anxiety": df[df["specific.disorder"].isin(["Panic disorder", "Social anxiety disorder"])],
        "Panic": df[df["specific.disorder"] == "Panic disorder"],
        "SAD": df[df["specific.disorder"] == "Social anxiety disorder"],
        "SCZ": df[df["specific.disorder"] == "Schizophrenia"],
        "PTSD": df[df["specific.disorder"] == "Posttraumatic stress disorder"],
        "OCD": df[df["specific.disorder"] == "Obsessive compulsitve disorder"]
    }

    contrasts = [
        ("Unipolar MDD vs. Healthy Control", "MDD", "HC"),
        ("Bipolar Disorder vs. Healthy Control", "BD", "HC"),
        ("Unipolar MDD vs. Bipolar Disorder (Clinical Challenge)", "BD", "MDD"),
        ("Anxiety Spectrum vs. Healthy Control", "Anxiety", "HC"),
        ("Anxiety Spectrum vs. Unipolar MDD", "Anxiety", "MDD"),
        ("Panic Disorder vs. Healthy Control", "Panic", "HC"),
        ("Social Anxiety vs. Healthy Control", "SAD", "HC"),
        ("Schizophrenia vs. Healthy Control", "SCZ", "HC"),
        ("Schizophrenia vs. Bipolar Disorder", "SCZ", "BD"),
        ("PTSD vs. Healthy Control", "PTSD", "HC"),
        ("OCD vs. Healthy Control", "OCD", "HC")
    ]

    target_markers = [
        "Frontal_Theta",
        "Central_Beta",
        "High_Beta",
        "Posterior_Alpha",
        "FAA_F4_F3",
        "FAA_F8_F7",
        "Spectral_Tilt_LF_HF",
        "Fronto_Temporal_Slow_Coherence",
        "Frontopolar_Midline_Coherence"
    ]

    records = []
    for contrast_name, g1_key, g2_key in contrasts:
        g1 = groups[g1_key]
        g2 = groups[g2_key]
        n1 = len(g1)
        n2 = len(g2)

        for marker in target_markers:
            v1 = g1[marker].dropna().values
            v2 = g2[marker].dropna().values

            m1, s1 = np.mean(v1), np.std(v1, ddof=1)
            m2, s2 = np.mean(v2), np.std(v2, ddof=1)

            t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            df_deg = len(v1) + len(v2) - 2

            # Cohen's d
            pooled_sd = np.sqrt(((len(v1) - 1) * (s1 ** 2) + (len(v2) - 1) * (s2 ** 2)) / df_deg)
            cohens_d = (m1 - m2) / (pooled_sd + 1e-12)
            
            # 95% CI
            se_d = np.sqrt((n1 + n2) / (n1 * n2) + (cohens_d ** 2) / (2 * (n1 + n2)))
            ci_lower = cohens_d - 1.96 * se_d
            ci_upper = cohens_d + 1.96 * se_d

            records.append({
                "contrast": contrast_name,
                "group1": g1_key,
                "group2": g2_key,
                "n_group1": n1,
                "n_group2": n2,
                "marker": marker,
                "group1_mean": m1,
                "group2_mean": m2,
                "t_statistic": t_stat,
                "df": df_deg,
                "p_value": p_val,
                "cohens_d": cohens_d,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper
            })

    results_df = pd.DataFrame(records)

    # Global Benjamini-Hochberg FDR correction
    rej, q_vals, _, _ = multipletests(results_df["p_value"].values, alpha=0.05, method="fdr_bh")
    results_df["fdr_q"] = q_vals
    results_df["fdr_sig"] = rej

    out_csv = REPORTS_DIR / "biophysical_contrasts_statespace.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"✓ Complete contrast table ({len(results_df)} tests) saved to: {out_csv}")
    print(f"  Total tests surviving global FDR (q < 0.05): {rej.sum()} / {len(rej)}")

    # Print Key Contrast Summary (BD vs MDD)
    print("\n--- Key Clinical Challenge: Bipolar Disorder vs. Unipolar MDD ---")
    bd_mdd = results_df[results_df["contrast"] == "Unipolar MDD vs. Bipolar Disorder (Clinical Challenge)"]
    for _, r in bd_mdd.iterrows():
        sig = "***" if r["fdr_q"] < 0.001 else ("**" if r["fdr_q"] < 0.01 else ("*" if r["fdr_q"] < 0.05 else "ns"))
        print(f"  {r['marker']:32s}: d = {r['cohens_d']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}], t = {r['t_statistic']:+.3f}, p = {r['p_value']:.4e}, q = {r['fdr_q']:.4e} ({sig})")

    # Print Anxiety vs HC
    print("\n--- Anxiety Spectrum vs. Healthy Controls ---")
    anx_hc = results_df[results_df["contrast"] == "Anxiety Spectrum vs. Healthy Control"]
    for _, r in anx_hc.iterrows():
        sig = "***" if r["fdr_q"] < 0.001 else ("**" if r["fdr_q"] < 0.01 else ("*" if r["fdr_q"] < 0.05 else "ns"))
        print(f"  {r['marker']:32s}: d = {r['cohens_d']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}], t = {r['t_statistic']:+.3f}, p = {r['p_value']:.4e}, q = {r['fdr_q']:.4e} ({sig})")

def main():
    print("=" * 70)
    print("🚀 Step 2: Extracting Biophysical State-Space & Running Statistical Profiling")
    print("=" * 70)
    df = compute_statespace_features()
    run_statistical_contrasts(df)
    print("\n🎉 Step 2 complete! Biophysical state-space extracted and profiled.")

if __name__ == "__main__":
    main()
