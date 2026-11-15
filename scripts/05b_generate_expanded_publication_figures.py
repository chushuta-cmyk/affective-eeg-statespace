#!/usr/bin/env python3
"""
scripts/05b_generate_expanded_publication_figures.py
------------------------------------------------------
Generates 4 publication-grade figures (300 DPI, PDF + PNG) for Paper 3:
Affective EEG State-Space.

Figure 1: 19-Ch Array, Transdiagnostic 2D Manifold & Leave-One-Out ANCOVA Forest Plot
Figure 2: Whole-Brain 171-Edge Scan, Split-Half Replication, Broadband Audit & Cross-Dataset Discordance
Figure 3: Full ROC/PR Curves, Matched-Model Matrix, Incremental Value, Clustered Bootstrap & Permutation Null
Figure 4: Frontopolar Coherence Breakdown, Disaggregated TOST Forest Plot & Transdiagnostic Beta Hyperarousal
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# Styling
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.labelsize'] = 10.5
plt.rcParams['axes.titlesize'] = 11.5
plt.rcParams['xtick.labelsize'] = 9.5
plt.rcParams['ytick.labelsize'] = 9.5
plt.rcParams['legend.fontsize'] = 9.0

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "data" / "raw" / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
FROZEN_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df_raw = pd.read_csv(RAW_CSV)
if "Unnamed: 122" in df_raw.columns:
    df_raw = df_raw.drop(columns=["Unnamed: 122"])

# Map 6 broad diagnostic families
family_map = {
    'Depressive disorder': 'Mood Disorders',
    'Bipolar disorder': 'Mood Disorders',
    'Panic disorder': 'Anxiety Disorders',
    'Social anxiety disorder': 'Anxiety Disorders',
    'Schizophrenia': 'Schizophrenia Spectrum',
    'Posttraumatic stress disorder': 'Trauma & Stress-Related',
    'Acute stress disorder': 'Trauma & Stress-Related',
    'Adjustment disorder': 'Trauma & Stress-Related',
    'Obsessive compulsitve disorder': 'Obsessive-Compulsive',
    'Alcohol use disorder': 'Addictive Disorders',
    'Behavioral addiction disorder': 'Addictive Disorders',
    'Healthy control': 'Healthy Controls'
}
df_raw['diagnostic_family'] = df_raw['specific.disorder'].map(family_map)

# Precompute features
delta_19 = [c for c in df_raw.columns if 'delta' in c and c.startswith('AB.')]
theta_19 = [c for c in df_raw.columns if 'theta' in c and c.startswith('AB.')]
beta_19 = [c for c in df_raw.columns if ('beta' in c and 'highbeta' not in c) and c.startswith('AB.')]
highbeta_19 = [c for c in df_raw.columns if 'highbeta' in c and c.startswith('AB.')]
gamma_19 = [c for c in df_raw.columns if 'gamma' in c and c.startswith('AB.')]
df_raw['Spectral_Tilt_19ch'] = np.log10(df_raw[delta_19 + theta_19].mean(axis=1) + 1e-6) - np.log10(df_raw[beta_19 + highbeta_19 + gamma_19].mean(axis=1) + 1e-6)

theta_frontal = [c for c in df_raw.columns if 'theta' in c and c.startswith('AB.') and any(ch in c for ch in ['FP1', 'FP2', 'F7', 'F3', 'Fz', 'F4', 'F8'])]
df_raw['Frontal_Theta'] = np.log10(df_raw[theta_frontal].mean(axis=1) + 1e-6)

beta_central = [c for c in df_raw.columns if ('beta' in c and 'highbeta' not in c) and c.startswith('AB.') and any(ch in c for ch in ['C3', 'Cz', 'C4'])]
df_raw['Central_Beta'] = np.log10(df_raw[beta_central].mean(axis=1) + 1e-6)

fpm_coh = [c for c in df_raw.columns if c.startswith('COH.') and ('delta' in c or 'theta' in c) and any(x in c for x in ['FP1.e.Fz', 'FP2.e.Fz', 'FP1.f.F4'])]
df_raw['Frontopolar_Midline_Coherence'] = df_raw[fpm_coh].mean(axis=1)

ft_slow_coh = [c for c in df_raw.columns if c.startswith('COH.') and ('delta' in c or 'theta' in c) and any(x in c for x in ['F8', 'F3', 'F7', 'T3', 'T5'])]
df_raw['Fronto_Temporal_Slow_Coherence'] = df_raw[ft_slow_coh].mean(axis=1)


# ==============================================================================
# FIGURE 1: 19-Ch Topography, 2D State-Space & Confound-Adjusted Forest Plot
# ==============================================================================
def plot_figure_1():
    print("🎨 Rendering Figure 1 (3-Panel): Cohort Architecture & Transdiagnostic State-Space...")
    fig = plt.figure(figsize=(16, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.4, 1.2])

    # Panel A: 19-Channel Electrode Layout Schematic
    ax1 = fig.add_subplot(gs[0])
    # Approximate 2D 10-20 layout coordinates
    coords = {
        'Fp1': (-0.3, 0.75), 'Fp2': (0.3, 0.75),
        'F7': (-0.7, 0.45), 'F3': (-0.35, 0.45), 'Fz': (0.0, 0.45), 'F4': (0.35, 0.45), 'F8': (0.7, 0.45),
        'T3': (-0.8, 0.0), 'C3': (-0.4, 0.0), 'Cz': (0.0, 0.0), 'C4': (0.4, 0.0), 'T4': (0.8, 0.0),
        'T5': (-0.7, -0.45), 'P3': (-0.35, -0.45), 'Pz': (0.0, -0.45), 'P4': (0.35, -0.45), 'T6': (0.7, -0.45),
        'O1': (-0.3, -0.8), 'O2': (0.3, -0.8)
    }
    
    # Draw head outline
    head_circle = plt.Circle((0, 0), 0.95, color='lightgray', fill=False, linewidth=2.0)
    ax1.add_patch(head_circle)
    # Nose
    ax1.plot([-0.1, 0.0, 0.1], [0.95, 1.05, 0.95], color='lightgray', linewidth=2.0)
    # Ears
    ax1.plot([-0.95, -1.02, -0.95], [-0.15, 0.0, 0.15], color='lightgray', linewidth=2.0)
    ax1.plot([0.95, 1.02, 0.95], [-0.15, 0.0, 0.15], color='lightgray', linewidth=2.0)

    # Functional groupings
    color_map = {
        'Fp1': '#E11D48', 'Fp2': '#E11D48', # Frontopolar
        'F7': '#F59E0B', 'F3': '#F59E0B', 'Fz': '#F59E0B', 'F4': '#F59E0B', 'F8': '#F59E0B', # Frontal
        'C3': '#10B981', 'Cz': '#10B981', 'C4': '#10B981', # Sensorimotor Central
        'T3': '#0D9488', 'T4': '#0D9488', 'T5': '#0D9488', 'T6': '#0D9488', # Temporal
        'P3': '#3B82F6', 'Pz': '#3B82F6', 'P4': '#3B82F6', 'O1': '#3B82F6', 'O2': '#3B82F6' # Parieto-Occipital
    }

    for ch, (x, y) in coords.items():
        c = color_map.get(ch, '#64748B')
        ax1.scatter(x, y, s=260, color=c, edgecolor='black', linewidth=1.2, zorder=4)
        ax1.text(x, y, ch, ha='center', va='center', fontsize=8.0, weight='bold', color='white', zorder=5)

    ax1.set_xlim(-1.15, 1.15)
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title('(A) Standardized 19-Channel 10–20 Array\n& Functional Region Groupings', weight='bold')

    # Panel B: Transdiagnostic 2D Feature-Space Manifold
    ax2 = fig.add_subplot(gs[1])
    family_palette = {
        'Healthy Controls': '#2563EB',
        'Mood Disorders': '#0D9488',
        'Anxiety Disorders': '#D97706',
        'Schizophrenia Spectrum': '#7C3AED',
        'Trauma & Stress-Related': '#E11D48',
        'Addictive Disorders': '#64748B',
        'Obsessive-Compulsive': '#EC4899'
    }

    sns.scatterplot(
        data=df_raw,
        x='Spectral_Tilt_19ch',
        y='Frontal_Theta',
        hue='diagnostic_family',
        palette=family_palette,
        alpha=0.45,
        s=30,
        ax=ax2,
        legend=True
    )

    centroids = df_raw.groupby('diagnostic_family')[['Spectral_Tilt_19ch', 'Frontal_Theta']].mean().reset_index()
    for _, r in centroids.iterrows():
        fam = r['diagnostic_family']
        ax2.scatter(
            r['Spectral_Tilt_19ch'], r['Frontal_Theta'],
            color=family_palette.get(fam, 'black'),
            s=160, edgecolor='black', linewidth=1.8, zorder=5
        )

    ax2.set_title('(B) Transdiagnostic 2D Distribution (N = 945)', weight='bold')
    ax2.set_xlabel('Macroscopic Spectral Tilt (Low-to-High Frequency Power Ratio)')
    ax2.set_ylabel('Frontal Midline Theta Power [log10(μV²)]')
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend(loc='lower left', frameon=True, framealpha=0.85, fontsize=8.0)

    # Panel C: Sequential ANCOVA Forest Plot
    ax3 = fig.add_subplot(gs[2])
    forest_items = [
        {"Label": "MDD vs. HC : Fp1–Fz Delta", "unadj": -0.728, "demog": -0.506, "global": -0.584, "q": "q < 0.001***"},
        {"Label": "Panic vs. HC : Fp1–Fz Delta", "unadj": -0.836, "demog": -0.553, "global": -0.501, "q": "q < 0.05*"},
        {"Label": "BD vs. HC : Central Beta", "unadj": +0.685, "demog": +0.536, "global": +0.533, "q": "q < 0.05*"},
        {"Label": "MDD vs. HC : Central Beta", "unadj": +0.388, "demog": +0.322, "global": +0.321, "q": "q < 0.05*"},
        {"Label": "MDD vs. BD : FT-Slow Coherence", "unadj": +0.386, "demog": +0.313, "global": +0.336, "q": "q = 0.058 (Exp)"},
        {"Label": "BD vs. HC : Spectral Tilt", "unadj": -0.432, "demog": -0.350, "global": -0.356, "q": "q = 0.091 (NS)"}
    ]
    f_df = pd.DataFrame(forest_items)
    y_pos = np.arange(len(f_df))

    ax3.scatter(f_df["unadj"], y_pos + 0.2, color="#94A3B8", s=50, label="Unadjusted (Model 0)", zorder=3)
    ax3.scatter(f_df["demog"], y_pos, color="#3B82F6", s=60, label="Demographics-Adj (Model 1)", zorder=3)
    ax3.scatter(f_df["global"], y_pos - 0.2, color="#E11D48", s=70, marker="D", label="Leave-Out Global (Model 2)", zorder=3)

    for i, r in f_df.iterrows():
        ax3.plot([r["unadj"], r["global"]], [i + 0.2, i - 0.2], color="gray", linestyle=":", alpha=0.6)
        ax3.text(max(r["unadj"], r["global"]) + 0.06, i, r["q"], va="center", fontsize=8.0, weight="bold", color="#1E293B")

    ax3.axvline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(f_df["Label"], fontsize=8.5)
    ax3.set_xlim(-1.15, +1.15)
    ax3.set_xlabel("Standardized Effect Size (Cohen's d)")
    ax3.set_title("(C) Confound & Global-Baseline ANCOVA", weight="bold")
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend(loc="lower right", frameon=True, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "Figure_1_Cohort_Distribution_And_ANCOVA.png")
    fig.savefig(FIG_DIR / "Figure_1_Cohort_Distribution_And_ANCOVA.pdf")
    plt.close()
    print("  ✓ Figure 1 saved.")


# ==============================================================================
# FIGURE 2: Whole-Brain Edge Scan & Technical Artifact Audit
# ==============================================================================
def plot_figure_2():
    print("🎨 Rendering Figure 2 (4-Panel): 171-Edge Screening & Technical Acquisition Audit...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: Whole-Brain 171-Edge Delta Coherence Scan (MDD vs HC)
    ax1 = axes[0, 0]
    rank_csv = BASE_DIR / "reports" / "confound_audit" / "delta_171_edge_full_ranking.csv"
    if rank_csv.exists():
        r_df = pd.read_csv(rank_csv).sort_values("rank")
        # Color frontopolar edges red, others slate
        colors = ['#E11D48' if r['has_fp'] else '#64748B' for _, r in r_df.iterrows()]
        ax1.scatter(r_df['rank'], r_df['d_full'], c=colors, s=25, alpha=0.75, zorder=3)
        ax1.axhline(0, color='black', linestyle='--', linewidth=0.9)
        # Highlight Rank 1 FP1-Fz
        ax1.annotate('Rank 1: Fp1–Fz\n$d = -0.728, p = 2.1 \\times 10^{-7}$', xy=(1, -0.728), xytext=(25, -0.65),
                     ha='left', fontsize=8.5, weight='bold', color='#E11D48',
                     arrowprops=dict(arrowstyle='->', lw=1.2, color='#E11D48'))
        ax1.scatter([], [], color='#E11D48', label='Frontopolar Edges (Fp1/Fp2)')
        ax1.scatter([], [], color='#64748B', label='Non-Polar Edges')
        ax1.set_xlabel('Edge Rank (1 to 171)')
        ax1.set_ylabel("Cohen's d (MDD vs. HC)")
        ax1.set_title('(A) Whole-Brain 171-Edge Delta Coherence Ranking', weight='bold')
        ax1.grid(True, linestyle='--', alpha=0.3)
        ax1.legend(loc='lower right', frameon=True)

    # Panel B: 50/50 Split-Half Discovery vs. Replication Scatter
    ax2 = axes[0, 1]
    split_csv = BASE_DIR / "reports" / "confound_audit" / "delta_split_half_shrinkage.csv"
    if split_csv.exists():
        s_df = pd.read_csv(split_csv)
        ax2.scatter(s_df['d_discovery'], s_df['d_replication'], color='#64748B', s=20, alpha=0.6, label='171 Sensor Pairs')
        # Identity line
        lims = [-0.85, 0.45]
        ax2.plot(lims, lims, color='gray', linestyle='--', label='Identity Line (Disc d = Repl d)')
        # Highlight Fp1-Fz
        fp_row = s_df[s_df['edge'] == 'a.FP1.e.Fz'].iloc[0]
        ax2.scatter(fp_row['d_discovery'], fp_row['d_replication'], color='#E11D48', s=100, zorder=5, label='Fp1–Fz Candidate')
        ax2.annotate(f"Fp1–Fz:\nDisc d = {fp_row['d_discovery']:.3f}\nRepl d = {fp_row['d_replication']:.3f}",
                     xy=(fp_row['d_discovery'], fp_row['d_replication']), xytext=(-0.55, -0.80),
                     ha='center', fontsize=8.5, weight='bold', color='#E11D48',
                     arrowprops=dict(arrowstyle='->', lw=1.2, color='#E11D48'))
        ax2.set_xlabel("Discovery Partition d (N = 146)")
        ax2.set_ylabel("Replication Partition d (N = 148)")
        ax2.set_title('(B) 50/50 Split-Half Internal Replication', weight='bold')
        ax2.grid(True, linestyle='--', alpha=0.3)
        ax2.legend(loc='upper left', frameon=True)

    # Panel C: Cross-Frequency Broadband Profiling (Delta to Gamma, consistent pooled-SD d)
    ax3 = axes[1, 0]
    freq_csv = FROZEN_DIR / "frontopolar_cross_frequency_pooled_d.csv"
    if freq_csv.exists():
        f_df = pd.read_csv(freq_csv)
        bands = ["Delta (1-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-12 Hz)", "Beta (12-25 Hz)", "High Beta (25-30 Hz)", "Gamma (30-40 Hz)"]
        short_bands = ["Delta", "Theta", "Alpha", "Beta", "High Beta", "Gamma"]
        d_fp1_fz = [f_df[(f_df['edge'] == 'a.FP1.e.Fz') & (f_df['band'] == b)]['cohens_d_pooled'].values[0] for b in bands]
        d_fp1_fp2 = [f_df[(f_df['edge'] == 'a.FP1.b.FP2') & (f_df['band'] == b)]['cohens_d_pooled'].values[0] for b in bands]

        x_idx = np.arange(len(short_bands))
        ax3.plot(x_idx, d_fp1_fz, marker='o', linewidth=2.0, color='#E11D48', label='Frontopolar–Midline (Fp1–Fz)')
        ax3.plot(x_idx, d_fp1_fp2, marker='s', linewidth=2.0, color='#F59E0B', linestyle='--', label='Adjacent Forehead (Fp1–Fp2, ~3 cm)')
        ax3.axhline(0, color='black', linestyle=':', alpha=0.7)
        ax3.set_xticks(x_idx)
        ax3.set_xticklabels(short_bands)
        ax3.set_ylabel("Standardized Effect Size (Cohen's d)")
        ax3.set_title('(C) Cross-Frequency Broadband Attenuation', weight='bold')
        ax3.grid(True, linestyle='--', alpha=0.3)
        ax3.legend(loc='lower right', frameon=True)

    # Panel D: External Dataset Non-Portability (Boramae vs. Mumtaz LE vs. Mumtaz CAR)
    ax4 = axes[1, 1]
    datasets = ["Boramae (N=294)\nLinked Mastoids", "Mumtaz (N=58)\nLinked Earlobe (LE)", "Mumtaz (N=58)\nCommon Average (CAR)"]
    d_vals = [-0.728, +0.954, -0.491]
    p_vals = [r"$p = 2.1 \times 10^{-7}$", "p = 0.0008", "p = 0.074"]
    bar_colors = ['#0D9488', '#E11D48', '#94A3B8']

    y_p = np.arange(len(datasets))
    ax4.barh(y_p, d_vals, color=bar_colors, height=0.55, edgecolor='black', linewidth=1.0)
    ax4.axvline(0, color='black', linestyle='--', linewidth=1.0)
    for i, (d, p) in enumerate(zip(d_vals, p_vals)):
        x_pos = max(d, 0) + 0.04
        ha = 'left'
        ax4.text(x_pos, i, f"d = {d:+.3f} ({p})", va='center', ha=ha, fontsize=9.0, weight='bold')

    ax4.set_yticks(y_p)
    ax4.set_yticklabels(datasets)
    ax4.set_xlim(-1.15, +1.68)
    ax4.set_xlabel("Cohen's d (MDD − HC), delta Fp1–Fz coherence")
    ax4.set_title('(D) External check (Mumtaz): sign depends on reference', weight='bold')
    ax4.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "Figure_3_Fp1Fz_Coherence_And_Montage_Sensitivity.png")
    fig.savefig(FIG_DIR / "Figure_3_Fp1Fz_Coherence_And_Montage_Sensitivity.pdf")
    plt.close()
    print("  ✓ Figure 3 saved.")


# ==============================================================================
# FIGURE 3: Machine Learning Benchmark & Diagnostic Boundaries (6-Panel)
# ==============================================================================
def plot_figure_3():
    print("🎨 Rendering Figure 3 (6-Panel): matched-model benchmark (all panels from frozen draws)...")
    from scipy.interpolate import interp1d
    raw = np.load(FROZEN_DIR / "benchmark_raw_draws.npz", allow_pickle=True)
    y_true = raw['y']
    bench = pd.read_csv(FROZEN_DIR / "matched_model_benchmark_table_2.csv")
    boot = pd.read_csv(FROZEN_DIR / "participant_clustered_bootstrap_tests.csv")
    perm = pd.read_csv(FROZEN_DIR / "diagnostic_permutation_tests.csv")

    def P(space, model):
        return raw[f'oof::{space}::{model}']

    def mean_auc(space, model):
        return float(np.mean([roc_auc_score(y_true, p) for p in P(space, model)]))

    RF, RG, GB, SV = 'Random Forest (100 Trees)', 'Ridge Classifier (L2)', 'Gradient Boosting (GBDT)', 'RBF Support Vector Machine'
    EN = 'ElasticNet (L1+L2 Regularized)'
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))

    curves = [
        ('8-D Leave-Fp-Out Pure', RF, '8-D RF', '#E11D48', 2.2),
        ('8-D Leave-Fp-Out Pure', SV, '8-D RBF-SVM', '#F59E0B', 2.0),
        ('8-D Leave-Fp-Out Pure', RG, '8-D Ridge', '#10B981', 1.8),
        ('Unsupervised PCA-9', RG, 'PCA-9 Ridge', '#8B5CF6', 1.6),
        ('1,140-D Full Feature Space', EN, '1,140-D ElasticNet', '#64748B', 1.5),
        ('Demographics Alone (Age + Sex)', RF, 'Age + Sex RF', '#0EA5E9', 1.8),
    ]
    grid = np.linspace(0, 1, 201)

    # (A) ROC: mean of the 5 per-seed ROC curves; legend AUC = mean of per-seed AUCs (= Table 1)
    ax = axes[0, 0]
    for sp, md, lbl, col, lw in curves:
        tprs = []
        for p in P(sp, md):
            fpr, tpr, _ = roc_curve(y_true, p)
            tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(grid, np.mean(tprs, axis=0), color=col, lw=lw, label=f"{lbl} ({mean_auc(sp, md):.3f})")
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Chance')
    ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_title('(A) ROC (mean of 5 seed-wise curves)', weight='bold'); ax.grid(True, ls='--', alpha=.3)
    ax.legend(loc='lower right', fontsize=8)

    # (B) PR
    ax = axes[0, 1]
    rgrid = np.linspace(0, 1, 201)
    for sp, md, lbl, col, lw in curves:
        precs, praucs = [], []
        for p in P(sp, md):
            pr, rc, _ = precision_recall_curve(y_true, p)
            order = np.argsort(rc)
            precs.append(np.interp(rgrid, rc[order], pr[order])); praucs.append(auc(rc, pr))
        ax.plot(rgrid, np.mean(precs, axis=0), color=col, lw=lw, label=f"{lbl} ({np.mean(praucs):.3f})")
    ax.axhline(y_true.mean(), color='gray', ls='--', label=f'Prevalence ({y_true.mean():.3f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('(B) Precision–recall (MDD vs. BD)', weight='bold'); ax.grid(True, ls='--', alpha=.3)
    ax.legend(loc='upper right', fontsize=8)

    # (C) matched estimator x representation, with participant-bootstrap 95% CI
    ax = axes[0, 2]
    spaces = [
        ('8-D Leave-Fp-Out Pure', '8-D Non-Frontopolar'),
        ('9-D Canonical Biophysical', '9-D Full-Array'),
        ('Unsupervised PCA-9', 'Unsupervised PCA-9'),
        ('1,140-D Full Feature Space', '1,140-D Full Space')
    ]
    cols = ['#E11D48', '#F59E0B', '#3B82F6', '#64748B']
    w = 0.2
    for i, (sp_key, sp_label) in enumerate(spaces):
        vals, lo, hi = [], [], []
        for md in (RG, RF, GB, SV):
            r = bench[(bench.Feature_Space == sp_key) & (bench.Model == md)].iloc[0]
            vals.append(r.Mean_AUC); lo.append(r.Mean_AUC - r.CI95_Low_participant_bootstrap); hi.append(r.CI95_High_participant_bootstrap - r.Mean_AUC)
        ax.bar(np.arange(4) + (i - 1.5) * w, vals, w, yerr=[lo, hi], color=cols[i], edgecolor='black', lw=.6, capsize=2, label=sp_label)
    ax.axhline(0.5, color='black', ls='--', lw=1); ax.set_ylim(0.40, 0.74)
    ax.set_xticks(range(4)); ax.set_xticklabels(['Ridge', 'RF', 'GBDT', 'RBF-SVM'])
    ax.set_ylabel('ROC-AUC (mean of 5 seeds; bars = 95% participant-bootstrap CI)')
    ax.set_title('(C) Same estimators, different representations', weight='bold'); ax.grid(True, ls='--', alpha=.3)
    ax.legend(loc='upper right', fontsize=7.5)

    # (D) matched demographic baselines (same estimator in every bar group)
    ax = axes[1, 0]
    groups = [('Random forest', RF), ('Ridge', RG)]
    labs = [('Age + Sex', 'Demographics Alone (Age + Sex)', '#94A3B8'), ('8-D EEG', '8-D Leave-Fp-Out Pure', '#E11D48'),
            ('Age + Sex + 8-D EEG', 'Demographics + 8-D EEG', '#7C3AED')]
    for gi, (gn, md) in enumerate(groups):
        for li, (ln, sp, col) in enumerate(labs):
            r = bench[(bench.Feature_Space == sp) & (bench.Model == md)].iloc[0]
            ax.bar(gi + (li - 1) * 0.26, r.Mean_AUC, 0.24, color=col, edgecolor='black', lw=.6,
                   yerr=[[r.Mean_AUC - r.CI95_Low_participant_bootstrap], [r.CI95_High_participant_bootstrap - r.Mean_AUC]], capsize=3,
                   label=ln if gi == 0 else None)
            ax.text(gi + (li - 1) * 0.26, r.CI95_High_participant_bootstrap + .004, f"{r.Mean_AUC:.3f}", ha='center', fontsize=8)
    ax.axhline(0.5, color='gray', ls='--', lw=1); ax.set_ylim(0.45, 0.78)
    ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylabel('ROC-AUC (95% participant-bootstrap CI)')
    ax.set_title('(D) EEG vs. demographics, same estimator', weight='bold'); ax.grid(True, ls='--', alpha=.3); ax.legend(loc='upper right', fontsize=8)
    ax.text(0.02, 0.94, "RF incremental ΔAUC = +0.029, p = 0.599 (NS)", transform=ax.transAxes, fontsize=8.0, color='#334155', bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#CBD5E1', alpha=0.9))

    # (E) paired participant-clustered contrasts (forest)
    ax = axes[1, 1]
    order = ['8-D RF minus 1,140-D ElasticNet', 'Matched Ridge Classifier: 8-D minus 1,140-D', 'Matched Random Forest: 8-D minus 1,140-D',
             'Matched Gradient Boosting: 8-D minus 1,140-D', 'Matched RBF Support Vector Machine: 8-D minus 1,140-D',
             'Matched RF: 8-D minus PCA-9', 'RF: 8-D minus Age+Sex', 'RF: Age+Sex+8-D minus Age+Sex']
    nice = ['8-D RF − 1,140-D ElasticNet', 'Ridge: 8-D − 1,140-D', 'RF: 8-D − 1,140-D', 'GBDT: 8-D − 1,140-D', 'RBF-SVM: 8-D − 1,140-D',
            'RF: 8-D − PCA-9', 'RF: 8-D − Age+Sex', 'RF: (Age+Sex+8-D) − Age+Sex']
    for k, (o, nm) in enumerate(zip(order, nice)):
        r = boot[boot.Comparison == o].iloc[0]
        c = '#0D9488' if (r.CI_95_Low > 0) else '#64748B'
        ax.errorbar(r.Delta_AUC, k, xerr=[[r.Delta_AUC - r.CI_95_Low], [r.CI_95_High - r.Delta_AUC]], fmt='o', color=c, capsize=3)
        ax.text(0.30, k, f"p = {r.Paired_p:.3f}", va='center', fontsize=8)
    ax.axvline(0, color='black', ls='--', lw=1); ax.set_yticks(range(len(nice))); ax.set_yticklabels(nice, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(-0.2, 0.38); ax.set_xlabel('Paired ΔAUC (95% participant-bootstrap CI, N = 2,000)')
    ax.set_title('(E) Which differences are reliable?', weight='bold'); ax.grid(True, ls='--', alpha=.3)

    # (F) permutation null, same statistic (mean of 5 seed-wise AUCs) and pipeline as Table 1
    ax = axes[1, 2]
    null = raw['null::8-D Pure RF']; r = perm[perm.Model == '8-D Pure RF'].iloc[0]
    ax.hist(null, bins=35, color='#64748B', alpha=.65, density=True)
    ax.axvline(r.Null_95th, color='#D97706', ls=':', lw=1.8, label=f'Null 95th percentile ({r.Null_95th:.3f})')
    ax.axvline(r.Observed_AUC, color='#E11D48', lw=2.2, label=f'Observed 8-D RF ({r.Observed_AUC:.3f})')
    ax.set_xlabel('Mean AUC over 5 seeds, 1,000 label permutations'); ax.set_ylabel('Density')
    ax.set_title(f'(F) Permutation test, 8-D RF (p = {r.p_perm:.3f})', weight='bold'); ax.grid(True, ls='--', alpha=.3); ax.legend(loc='upper left', fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "Figure_2_Machine_Learning_Benchmark_ROC_PR.png")
    fig.savefig(FIG_DIR / "Figure_2_Machine_Learning_Benchmark_ROC_PR.pdf")
    plt.close()
    print("  ✓ Figure 3 saved.")


# ==============================================================================
# FIGURE 4: Internalizing Equivalence & Cross-Disorder Beta Non-Specificity
# ==============================================================================
def plot_figure_4():
    print("🎨 Rendering Figure 4 (3-Panel): Internalizing Spectrum & TOST Equivalence...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # Panel A: Frontopolar Coherence Collapse across Internalizing Spectrum
    ax1 = axes[0]
    anx_sub = df_raw[df_raw['specific.disorder'].isin(['Healthy control', 'Panic disorder', 'Social anxiety disorder', 'Depressive disorder'])].copy()
    anx_sub['Group'] = anx_sub['specific.disorder'].map({
        'Healthy control': 'HC\n(n=95)',
        'Panic disorder': 'Panic\n(n=59)',
        'Social anxiety disorder': 'SAD\n(n=48)',
        'Depressive disorder': 'MDD\n(n=199)'
    })
    palette = {'HC\n(n=95)': '#2563EB', 'Panic\n(n=59)': '#D97706', 'SAD\n(n=48)': '#F59E0B', 'MDD\n(n=199)': '#0D9488'}
    sns.boxplot(data=anx_sub, x='Group', y='Frontopolar_Midline_Coherence', palette=palette, ax=ax1, width=0.45, fliersize=2)
    sns.stripplot(data=anx_sub, x='Group', y='Frontopolar_Midline_Coherence', color='black', alpha=0.2, jitter=0.2, size=3, ax=ax1)
    ax1.set_title('(A) Frontopolar–Midline Slow-Wave Coherence', weight='bold')
    ax1.set_ylabel('Frontopolar-Midline Delta/Theta Coherence')
    ax1.set_xlabel('')
    ax1.grid(True, linestyle='--', alpha=0.3)

    # Panel B: Complete 24-Test TOST Equivalence Forest Plot (12 unique pairs x 2 margins)
    ax2 = axes[1]
    from statsmodels.stats.multitest import multipletests
    tost_full = pd.read_csv(BASE_DIR / "reports" / "frozen_benchmark_results" / "comprehensive_tost_equivalence_table.csv")
    _, q_bh24, _, _ = multipletests(tost_full["p_TOST"], method="fdr_bh")
    tost_full["q_BH24"] = q_bh24

    tost_30 = tost_full[tost_full["Equivalence_Margin_SD"] == "±0.30"].copy().reset_index(drop=True)
    comp_short = {
        "Panic Disorder vs. Unipolar MDD": "Panic vs. MDD",
        "Social Anxiety vs. Unipolar MDD": "SAD vs. MDD",
        "Aggregated Anxiety vs. Unipolar MDD": "Agg. Anx vs. MDD",
    }
    mark_short = {
        "Macroscopic Spectral Tilt": "Spectral Tilt",
        "Central Beta Power": "Central Beta",
        "Frontal Midline Theta": "Frontal Theta",
        "Frontopolar-Midline Coherence": "Fp Coherence",
    }
    tost_30["ShortLabel"] = tost_30.apply(
        lambda r: f"{comp_short.get(r['Comparison'], r['Comparison'])} : {mark_short.get(r['Biophysical_Marker'], r['Biophysical_Marker'])}",
        axis=1
    )
    # Order by Marker then Comparison so Panic / SAD / Agg.Anx sit cleanly together
    tost_30 = tost_30.sort_values(by=["Biophysical_Marker", "Comparison"], key=lambda s: s.map({
        "Macroscopic Spectral Tilt": 0, "Frontopolar-Midline Coherence": 1, "Central Beta Power": 2, "Frontal Midline Theta": 3,
        "Panic Disorder vs. Unipolar MDD": 0, "Aggregated Anxiety vs. Unipolar MDD": 1, "Social Anxiety vs. Unipolar MDD": 2
    })).reset_index(drop=True)

    y_pos = np.arange(len(tost_30))
    # Shaded equivalence zones (neutral gray-teal zones, since none survive BH FDR q < 0.05)
    ax2.axvspan(-0.30, +0.30, color="#94A3B8", alpha=0.14, label="Margin Δ = ±0.30 SD")
    ax2.axvspan(-0.20, +0.20, color="#94A3B8", alpha=0.22, label="Margin Δ = ±0.20 SD")
    ax2.axvline(0, color="gray", linestyle="--", linewidth=1.0)
    ax2.axvline(-0.30, color="#475569", linestyle=":", linewidth=1.1)
    ax2.axvline(+0.30, color="#475569", linestyle=":", linewidth=1.1)

    for i, r in tost_30.iterrows():
        is_unadj_sig = r["p_TOST"] < 0.05
        is_fdr_sig = r["q_BH24"] < 0.05
        if is_fdr_sig:
            col = "#059669"
            lbl = f"Equivalent (q = {r['q_BH24']:.3f})"
        elif is_unadj_sig:
            col = "#D97706"
            lbl = f"Unadj. p = {r['p_TOST']:.4f}; q = {r['q_BH24']:.3f} (NS)"
        else:
            col = "#64748B"
            lbl = f"Inconclusive (p = {r['p_TOST']:.3f}, q = {r['q_BH24']:.3f})"
        ax2.plot([r["CI_90_Low"], r["CI_90_High"]], [i, i], color=col, linewidth=2.2, solid_capstyle="round")
        ax2.scatter(r["Cohen_d"], i, color=col, s=55, edgecolor="black", linewidth=0.8, zorder=4)
        ax2.text(max(r["CI_90_High"] + 0.04, 0.34), i, lbl, va="center", fontsize=7.6,
                 weight="bold" if is_unadj_sig else "normal", color=col)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tost_30["ShortLabel"], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.58, +1.55)
    ax2.set_ylim(len(tost_30) + 0.65, -0.75)
    ax2.set_xlabel("Cohen's d [90% CI for Two One-Sided Tests]")
    ax2.set_title('(B) 24-Test TOST Equivalence Matrix (All BH q ≥ 0.320)', weight='bold')
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend(loc='lower left', frameon=True, fontsize=7.8, ncol=2)

    # Panel C: Central Beta across All 6 Diagnostic Families (Non-Specificity)
    ax3 = axes[2]
    fam_order = ['Healthy Controls', 'Mood Disorders', 'Anxiety Disorders', 'Schizophrenia Spectrum', 'Trauma & Stress-Related', 'Addictive Disorders']
    sub_fam = df_raw[df_raw['diagnostic_family'].isin(fam_order)].copy()
    fam_labels = {'Healthy Controls': 'HC\n(n=95)', 'Mood Disorders': 'Mood\n(n=266)', 'Anxiety Disorders': 'Anx\n(n=107)',
                  'Schizophrenia Spectrum': 'SCZ\n(n=117)', 'Trauma & Stress-Related': 'Trauma\n(n=128)', 'Addictive Disorders': 'Addict\n(n=186)'}
    sub_fam['FamPlot'] = sub_fam['diagnostic_family'].map(fam_labels)
    fam_plot_order = [fam_labels[f] for f in fam_order]

    sns.boxplot(data=sub_fam, x='FamPlot', y='Central_Beta', order=fam_plot_order, palette='Set2', ax=ax3, width=0.5, fliersize=1.5)
    ax3.set_title('(C) Transdiagnostic Sensorimotor Beta Activity', weight='bold')
    ax3.set_ylabel('Central Beta Power [log10(μV²)]')
    ax3.set_xlabel('')
    ax3.set_ylim(0.35, 2.08)
    ax3.grid(True, linestyle='--', alpha=0.3)
    ax3.text(0.5, 0.94, 'Elevated across BD, SCZ, and PTSD vs. HC (q < 0.05)', transform=ax3.transAxes,
             ha='center', va='top', fontsize=8.5, weight='bold', color='#E11D48',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#FECDD3', alpha=0.9))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "Figure_4_Transdiagnostic_Overlap_And_TOST.png")
    fig.savefig(FIG_DIR / "Figure_4_Transdiagnostic_Overlap_And_TOST.pdf")
    plt.close()
    print("  ✓ Figure 4 saved.")


def main():
    print("=" * 80)
    print("🚀 GENERATING 4 PUBLICATION-GRADE COMPREHENSIVE FIGURES (PNG + PDF)")
    print("=" * 80)
    plot_figure_1()
    plot_figure_2()
    plot_figure_3()
    plot_figure_4()
    print("\n🎉 ALL 4 FIGURES RENDERED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
