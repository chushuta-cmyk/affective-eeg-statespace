#!/usr/bin/env python3
"""
scripts/18_generate_figures.py
-------------------------------------
Generates the complete multi-panel figure suite (300 DPI PNG + PDF):

Main Manuscript Figures (4 total, keeping Main Display Items = 1 Table + 4 Figures = 5 <= 6):
  1. Figure_1_Cohort_And_Year_Confounding.{png,pdf}
     (A) 19-ch array & unified 17-channel / 5-lead feature architecture
     (B) Non-monotonic recording-year BD prevalence wave (2011-2018, chi2=27.65, p=2.54e-4)
     (C) Unified C_17 ANCOVA forest plot (Unadjusted -> Demog -> Global-Power / LOO Coherence)
  2. Figure_2_Confounding_Nested_And_Matched_Benchmarks.{png,pdf}
     (A) Strictly within-estimator contrasts (Delta AUC, 95% CI, BH q & Holm p across 8 tests)
     (B) Recording-year confounding & permutation null vs incremental EEG utility
     (C) 5x5 outer x 3-fold inner Nested-CV across 8-D vs 1,140-D feature-reduction baselines
     (D) 1:1 Age/Sex/Year matched subsample (N=134, |SMD|<=0.014) with 2,000-boot 95% CIs
  3. Figure_3_Clinical_Operating_Calibration_DCA.{png,pdf}
     (A) ROC curves (5-seed OOF mean)
     (B) Precision-Recall curves (relative to 0.252 BD prevalence)
     (C) 5-bin probability calibration curves (slope & ECE)
     (D) Decision Curve Analysis (Net Benefit, pt = 0.10-0.50) + Sens@80%/90%Spec summary
  4. Figure_4_Montage_Sensitivity_And_Broadband_Coupling.{png,pdf}
     (A) Cross-frequency broadband attenuation (Fp1-Fz & Fp1-Fp2 ~3 cm, Delta to Gamma)
     (B) External Mumtaz EC check (N=56): LE vs CAR polarity reversal vs BRMH linked mastoids
     (C) Transdiagnostic non-specificity of frontopolar-midline slow coherence across all 11 DSM disorders

Supplementary Figures (2 total):
  S1. Figure_S1_Exploratory_171Edge_SplitHalf_And_TOST_Power.{png,pdf}
  S2. Figure_S2_All_11_Disorders_GlobalPower_Beta_Audit.{png,pdf}
"""

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

# Styling
plt.rcParams["font.sans-serif"] = "Arial"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.labelsize"] = 10.0
plt.rcParams["axes.titlesize"] = 11.0
plt.rcParams["xtick.labelsize"] = 9.0
plt.rcParams["ytick.labelsize"] = 9.0
plt.rcParams["legend.fontsize"] = 8.2

BASE_DIR = Path(__file__).resolve().parent.parent
FROZEN_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"
AUDIT_DIR = BASE_DIR / "reports" / "confound_audit"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "audit02c", BASE_DIR / "scripts" / "02c_comprehensive_audit_and_benchmarking.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def compute_and_save_supplementary_ancovas():
    """Compute exact C_17 key contrasts (Panel 1C) & 11-disorder coherence ANCOVAs (Panel 4C)."""
    df = pd.read_csv(audit.RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = audit.extract_features(df)
    ab_cols = [c for c in df.columns if c.startswith("AB.")]
    coh_cols = [c for c in df.columns if c.startswith("COH.")]
    df["Global_Mean_Power_Log10"] = np.log10(df[ab_cols].clip(lower=1e-6)).mean(axis=1)
    cb_cols = [c for c in ab_cols if ("beta" in c and "highbeta" not in c) and any(c.endswith(f".{ch}") for ch in ("C3", "Cz", "C4"))]
    ft_cols = [c for c in ab_cols if "theta" in c and any(c.endswith(f".{ch}") for ch in ("F7", "F3", "Fz", "F4", "F8"))]
    assert len(cb_cols) == 3 and len(ft_cols) == 5
    df["Global_LTO_Central_Beta"] = np.log10(df[[c for c in ab_cols if c not in cb_cols]].clip(lower=1e-6)).mean(axis=1)
    df["Global_LTO_Frontal_Theta_NoFp"] = np.log10(df[[c for c in ab_cols if c not in ft_cols]].clip(lower=1e-6)).mean(axis=1)
    df["Global_Mean_Coherence"] = df[coh_cols].mean(axis=1)
    # Leave-Fp-frontopolar-midline-out global coherence (excluding the 3 Fp midline edges)
    fpm_edges = [c for c in coh_cols if ("delta" in c or "theta" in c) and any(x in c for x in ["FP1.e.Fz", "FP2.e.Fz", "FP1.f.F4"])]
    other_coh = [c for c in coh_cols if c not in fpm_edges]
    df["Global_Coherence_LOO"] = df[other_coh].mean(axis=1)

    imp = IterativeImputer(random_state=42, max_iter=20)
    df[["age", "education", "IQ"]] = imp.fit_transform(df[["age", "education", "IQ"]])
    dt = pd.to_datetime(df["eeg.date"], format="mixed")
    df["rec_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25

    # Key C_17 contrasts for Figure 1C
    specs = [
        ("BD vs. HC", "Bipolar disorder", "Healthy control", "Spectral_Tilt_17ch", "17-ch Spectral Tilt", "Global_Mean_Power_Log10"),
        ("BD vs. MDD", "Bipolar disorder", "Depressive disorder", "Spectral_Tilt_17ch", "17-ch Spectral Tilt", "Global_Mean_Power_Log10"),
        ("BD vs. HC", "Bipolar disorder", "Healthy control", "Central_Beta", "Central Beta Power", "Global_LTO_Central_Beta"),
        ("MDD vs. HC", "Depressive disorder", "Healthy control", "Central_Beta", "Central Beta Power", "Global_LTO_Central_Beta"),
        ("MDD vs. HC", "Depressive disorder", "Healthy control", "Frontal_Theta_NoFp", "5-Lead Frontal Theta", "Global_LTO_Frontal_Theta_NoFp"),
        ("MDD vs. HC", "Depressive disorder", "Healthy control", "Frontopolar_Midline_Coherence", "Fp–Midline Slow Coh.†", "Global_Coherence_LOO"),
    ]
    rows = []
    for clbl, g1, g0, col, mlbl, gcov in specs:
        sub = df[df["specific.disorder"].isin([g1, g0])].copy()
        sub["tgt"] = (sub["specific.disorder"] == g1).astype(int)
        v1, v0 = sub[sub.tgt == 1][col], sub[sub.tgt == 0][col]
        sp = np.sqrt(((len(v1) - 1) * v1.var(ddof=1) + (len(v0) - 1) * v0.var(ddof=1)) / (len(v1) + len(v0) - 2))
        d0 = (v1.mean() - v0.mean()) / sp
        p0 = stats.ttest_ind(v1, v0, equal_var=False).pvalue
        se0 = np.sqrt(len(v1) ** -1 + len(v0) ** -1 + d0**2 / (2 * (len(v1) + len(v0))))
        m1 = ols(f"{col} ~ tgt + age + C(sex) + education + IQ", data=sub).fit()
        d1 = 2 * m1.tvalues["tgt"] / np.sqrt(m1.df_resid)
        se1 = abs(d1 / m1.tvalues["tgt"]) if abs(m1.tvalues["tgt"]) > 1e-9 else se0
        m2 = ols(f"{col} ~ tgt + age + C(sex) + education + IQ + {gcov}", data=sub).fit()
        d2 = 2 * m2.tvalues["tgt"] / np.sqrt(m2.df_resid)
        se2 = abs(d2 / m2.tvalues["tgt"]) if abs(m2.tvalues["tgt"]) > 1e-9 else se0
        rows.append({
            "Label": f"{clbl}\n({mlbl})", "Contrast": clbl, "Marker": mlbl,
            "d_unadj": d0, "se_unadj": se0, "p_unadj": p0,
            "d_demog": d1, "se_demog": se1, "p_demog": m1.pvalues["tgt"],
            "d_global": d2, "se_global": se2, "p_global": m2.pvalues["tgt"],
        })
    kdf = pd.DataFrame(rows)
    for tag in ["unadj", "demog", "global"]:
        kdf[f"q_{tag}"] = multipletests(kdf[f"p_{tag}"], method="fdr_bh")[1]
    kdf.to_csv(FROZEN_DIR / "ancova_key_17ch.csv", index=False)

    # All 11 disorders vs HC for Frontopolar_Midline_Coherence
    dis_list = [g for g in df["specific.disorder"].unique() if g != "Healthy control"]
    crows = []
    for g in dis_list:
        s = df[df["specific.disorder"].isin([g, "Healthy control"])].copy()
        s["tgt"] = (s["specific.disorder"] == g).astype(int)
        v1, v0 = s[s.tgt == 1]["Frontopolar_Midline_Coherence"], s[s.tgt == 0]["Frontopolar_Midline_Coherence"]
        sp = np.sqrt(((len(v1) - 1) * v1.var(ddof=1) + (len(v0) - 1) * v0.var(ddof=1)) / (len(v1) + len(v0) - 2))
        d0 = (v1.mean() - v0.mean()) / sp
        p0 = stats.ttest_ind(v1, v0, equal_var=False).pvalue
        m1 = ols("Frontopolar_Midline_Coherence ~ tgt + age + C(sex) + education + IQ", data=s).fit()
        m2 = ols("Frontopolar_Midline_Coherence ~ tgt + age + C(sex) + education + IQ + Global_Coherence_LOO", data=s).fit()
        d1 = 2 * m1.tvalues["tgt"] / np.sqrt(m1.df_resid)
        d2 = 2 * m2.tvalues["tgt"] / np.sqrt(m2.df_resid)
        crows.append({
            "Disorder_vs_HC": g, "N_case": len(v1),
            "Mean_SD": f"{v1.mean():.2f} ± {v1.std(ddof=1):.2f}",
            "d_unadj": d0, "p_unadj": p0,
            "d_demog": d1, "p_demog": m1.pvalues["tgt"], "se_demog": abs(d1 / m1.tvalues["tgt"]),
            "d_global_coh": d2, "p_global_coh": m2.pvalues["tgt"], "se_global_coh": abs(d2 / m2.tvalues["tgt"]),
        })
    cdf = pd.DataFrame(crows)
    for col in ["p_unadj", "p_demog", "p_global_coh"]:
        cdf[col.replace("p_", "q_")] = multipletests(cdf[col], method="fdr_bh")[1]
    cdf.to_csv(FROZEN_DIR / "coherence_all_subgroups.csv", index=False)
    return kdf, cdf


def plot_figure_1(kdf):
    print("Rendering Figure 1: Cohort Architecture, Recording-Era Shift & C_17 ANCOVA...")
    yr_df = pd.read_csv(FROZEN_DIR / "year_breakdown.csv")

    fig = plt.figure(figsize=(17.0, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.35], wspace=0.35)

    # Panel A: 19-Channel 10-20 Topology (Unified C_17)
    ax1 = fig.add_subplot(gs[0])
    coords = {
        "Fp1": (-0.30, 0.75), "Fp2": (0.30, 0.75),
        "F7": (-0.70, 0.45), "F3": (-0.35, 0.45), "Fz": (0.0, 0.45), "F4": (0.35, 0.45), "F8": (0.70, 0.45),
        "T3": (-0.80, 0.0), "C3": (-0.40, 0.0), "Cz": (0.0, 0.0), "C4": (0.40, 0.0), "T4": (0.80, 0.0),
        "T5": (-0.70, -0.45), "P3": (-0.35, -0.45), "Pz": (0.0, -0.45), "P4": (0.35, -0.45), "T6": (0.70, -0.45),
        "O1": (-0.30, -0.80), "O2": (0.30, -0.80),
    }
    ax1.add_patch(Circle((0, 0), 1.0, fill=False, color="#1E293B", lw=1.6))
    ax1.plot([-0.1, 0, 0.1], [1.0, 1.09, 1.0], color="#1E293B", lw=1.6)
    ax1.plot([-0.30, 0.0], [0.75, 0.45], color="#94A3B8", lw=1.4, ls=":", zorder=2)
    ax1.plot([0.30, 0.0], [0.75, 0.45], color="#94A3B8", lw=1.4, ls=":", zorder=2)

    for ch, (x, y) in coords.items():
        if ch in ["Fp1", "Fp2"]:
            col, edge, lbl = "#CBD5E1", "#475569", "Excluded from 17-ch Set (Fp1/Fp2)"
        elif ch in ["F7", "F3", "Fz", "F4", "F8"]:
            col, edge, lbl = "#E11D48", "black", "5-Lead Frontal Theta"
        elif ch in ["C3", "Cz", "C4"]:
            col, edge, lbl = "#0EA5E9", "black", "Central Beta (C3/Cz/C4)"
        elif ch in ["P3", "Pz", "P4", "O1", "O2"]:
            col, edge, lbl = "#10B981", "black", "Posterior Alpha"
        else:
            col, edge, lbl = "#F59E0B", "black", "Temporal/Tilt 17-ch"
        ax1.scatter(x, y, s=270, color=col, edgecolor=edge, lw=1.1, zorder=4)
        ax1.text(x, y, ch, ha="center", va="center", fontsize=7.6, weight="bold",
                 color="white" if col in ["#E11D48", "#0EA5E9"] else "black", zorder=5)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="5-Lead Frontal Theta (no Fp)", markerfacecolor="#E11D48", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Central Beta (C3, Cz, C4)", markerfacecolor="#0EA5E9", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Posterior Alpha (P3–O2)", markerfacecolor="#10B981", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Temporal 17-ch (T3–T6)", markerfacecolor="#F59E0B", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Excluded from 17-ch Set (Fp1/Fp2)", markerfacecolor="#CBD5E1", markeredgecolor="#475569", markersize=8),
    ]
    ax1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=7.3, frameon=True)
    ax1.set_xlim(-1.12, 1.12)
    ax1.set_ylim(-1.12, 1.18)
    ax1.axis("off")
    ax1.set_title(r"(A) 19-Channel Topology & 17-Channel Set ($C_{17}$)", weight="bold", pad=8)

    # Panel B: Recording-Year Confounding Wave (2011-2018, N=266)
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(len(yr_df))
    b1 = ax2.bar(x, yr_df["n_mdd"], width=0.62, color="#64748B", edgecolor="black", lw=0.7, label="Unipolar MDD (n = 199)")
    b2 = ax2.bar(x, yr_df["n_bd"], bottom=yr_df["n_mdd"], width=0.62, color="#E11D48", edgecolor="black", lw=0.7, label="Bipolar Disorder (n = 67)")
    for i, r in yr_df.iterrows():
        tot = r["n_mdd"] + r["n_bd"]
        ax2.text(i, tot + 1.2, f"{r['bd_pct']:.0f}%\nBD", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#9F1239")
    ax2.set_xticks(x)
    ax2.set_xticklabels(yr_df["year_int"].astype(int))
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Participant Count (N = 266)")
    ax2.set_xlabel("Recording Year (BRMH Acquisition Timestamp)")
    ax2.set_title("(B) Non-Stationary BD Prevalence by Year\n" + r"($\chi^2 = 27.65, df = 7, p = 2.54 \times 10^{-4}$)", weight="bold")
    ax2.grid(True, axis="y", ls="--", alpha=0.3)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax2.annotate(
        "2011–2012: 5.6%–8.3% BD\n(also 0 HC in cohort)",
        xy=(0.5, 49.0), xytext=(0.70, 64.5), ha="center", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec="#D97706", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9),
    )

    # Panel C: Unified C_17 Key ANCOVA Forest Plot
    ax3 = fig.add_subplot(gs[2])
    y_pos = np.arange(len(kdf))[::-1]
    offsets = [0.22, 0.0, -0.22]
    m_specs = [
        ("unadj", "Model 0: Unadjusted", "#94A3B8", "o"),
        ("demog", "Model 1: Age, Sex, Edu, IQ", "#0EA5E9", "s"),
        ("global", "Model 2: + LTO Global Power / Coherence", "#E11D48", "D"),
    ]
    for (tag, lbl, col, mk), off in zip(m_specs, offsets):
        vals = kdf[f"d_{tag}"].values
        errs = 1.96 * kdf[f"se_{tag}"].values
        ax3.errorbar(vals, y_pos + off, xerr=errs, fmt=mk, color=col, ecolor=col, elinewidth=1.4,
                     capsize=3, markersize=5.2, label=lbl)
    for idx_r, row in kdf.iterrows():
        y0 = y_pos[idx_r]
        q1s = "<0.001" if row["q_demog"] < 0.001 else f"{row['q_demog']:.3f}"
        q2s = "<0.001" if row["q_global"] < 0.001 else f"{row['q_global']:.3f}"
        ax3.text(0.95, y0, f"q1={q1s}; q2={q2s}", va="center", ha="left", fontsize=7.6, color="#1E293B")

    ax3.axvline(0, color="black", ls="--", lw=1.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(kdf["Label"], fontsize=8.4)
    ax3.set_xlim(-1.12, 1.62)
    ax3.set_xlabel(r"Standardized Effect Size (Cohen's $d = 2t/\sqrt{\mathrm{df}}$ ± 95% CI)")
    ax3.set_title("(C) Selected EEG Effects: Unadjusted to LTO Global-Adjusted\n(BH FDR q across 6 contrasts; †exploratory, includes Fp1/Fp2)", weight="bold")
    ax3.grid(True, axis="x", ls="--", alpha=0.3)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.45, -0.25), ncol=2, fontsize=7.5, frameon=True)

    fig.subplots_adjust(bottom=0.21, top=0.86, left=0.04, right=0.98)
    fig.savefig(FIG_DIR / "Figure_1_Cohort_And_Year_Confounding.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_1_Cohort_And_Year_Confounding.pdf", bbox_inches="tight")
    plt.close()
    print("  ✓ Figure 1 saved.")


def plot_figure_2():
    print("Rendering Figure 2: Confounding, Nested-CV & 1:1 Matched Subsample...")
    bench = pd.read_csv(FROZEN_DIR / "benchmark_table_complete.csv")
    wdf = pd.read_csv(FROZEN_DIR / "within_estimator_contrasts.csv")
    perm = pd.read_csv(FROZEN_DIR / "permutation_tests_benchmark.csv")
    pg_df = pd.read_csv(FROZEN_DIR / "matched_pair_grouped_ci.csv")

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))

    # Panel A: Strictly Within-Estimator Contrasts
    ax = axes[0, 0]
    w_only = wdf[wdf["Family"] == "Within-Estimator EEG"].copy().reset_index(drop=True)
    short_lbl = [
        "Fixed Ridge (8-D vs 1,140-D)",
        "Fixed RF (8-D vs 1,140-D)",
        "Fixed GBDT (8-D vs 1,140-D)",
        "Fixed RBF-SVM (8-D vs 1,140-D)",
        "Nested L1/L2 (8-D vs Sparse)",
        "Nested Linear (8-D vs PCA-k)",
        "Nested RF (8-D vs SelectKBest)",
        "Nested SVM (8-D vs SelectKBest)",
    ]
    yp = np.arange(len(w_only))[::-1]
    for i, r in w_only.iterrows():
        col = "#E11D48" if r["q_BH_8"] < 0.05 else "#475569"
        ax.errorbar(
            r["Delta_AUC"], yp[i],
            xerr=[[r["Delta_AUC"] - r["CI_Low"]], [r["CI_High"] - r["Delta_AUC"]]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.5,
        )
        sig_tag = "*" if r["q_BH_8"] < 0.05 else ""
        ax.text(r["CI_High"] + 0.006, yp[i], f"q={r['q_BH_8']:.3f}{sig_tag} (H:{r['p_Holm_8']:.3f})",
                va="center", ha="left", fontsize=8.0, color=col, weight="bold" if sig_tag else "normal")
    ax.axvline(0, color="black", ls="--", lw=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(short_lbl, fontsize=8.8)
    ax.set_xlim(-0.06, 0.355)
    ax.set_xlabel(r"Within-Estimator $\Delta$AUC (8-D minus 1,140-D) & 95% Boot CI")
    ax.set_title("(A) Strictly Within-Estimator Representation Contrasts\n(Red: boot BH q < 0.05 across 8 tests; H = boot Holm p; NB Holm p ≥ 0.172)", weight="bold")
    ax.grid(True, axis="x", ls="--", alpha=0.3)

    # Panel B: Recording-Year Confounding & Metadata Incremental Utility
    ax = axes[0, 1]
    meta_rows = [
        ("Age + Sex Ridge", "Age + Sex", "Ridge", "#94A3B8"),
        ("Age + Sex RF (p_perm=0.014)", "Age + Sex", "RF", "#0EA5E9"),
        ("Recording Year RF (p_perm=0.001)", "Recording Year", "RF", "#F59E0B"),
        ("Age + Sex + Year RF (p_perm=0.001)", "Age + Sex + Year", "RF", "#D97706"),
        ("Age + Sex + 8-D EEG RF", "Age + Sex + 8-D", "RF", "#8B5CF6"),
        ("Age + Sex + Year + 8-D EEG RF", "Age + Sex + Year + 8-D", "RF", "#E11D48"),
    ]
    ym = np.arange(len(meta_rows))[::-1]
    for i, (lbl, sp, mod, col) in enumerate(meta_rows):
        r = bench[(bench.Feature_Space == sp) & (bench.Model == mod)].iloc[0]
        ax.errorbar(
            r["Mean_AUC"], ym[i],
            xerr=[[r["Mean_AUC"] - r["CI95_Low"]], [r["CI95_High"] - r["Mean_AUC"]]],
            fmt="D", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.5,
        )
        ax.text(r["CI95_High"] + 0.006, ym[i], f"{r['Mean_AUC']:.3f} [{r['CI95_Low']:.3f}, {r['CI95_High']:.3f}]",
                va="center", ha="left", fontsize=8.1, weight="bold" if "Year" in lbl else "normal")
    ax.axvline(0.5, color="black", ls="--", lw=1.0)
    ax.set_yticks(ym)
    ax.set_yticklabels([m[0] for m in meta_rows], fontsize=8.8)
    ax.set_xlim(0.41, 0.89)
    ax.set_xlabel("5-Repeat OOF ROC-AUC (± 95% Participant-Bootstrap CI)")
    ax.set_title("(B) Acquisition Year Matches or Exceeds EEG Without Incremental Gain\n"
                 + r"(+8-D beyond Age+Sex+Year: $\Delta$AUC = $-$0.012, $p_{\mathrm{boot}}$ = 0.813, $p_{\mathrm{NB}}$ = 0.692)", weight="bold")
    ax.grid(True, axis="x", ls="--", alpha=0.3)

    # Panel C: Nested-CV (5x5 Outer x 3-Fold Inner) Benchmarks
    ax = axes[1, 0]
    nest_rows = [
        ("8-D Nested RF", "8-D Non-Frontopolar", "Nested RF", "#E11D48"),
        ("8-D Nested RBF-SVM", "8-D Non-Frontopolar", "Nested RBF-SVM", "#F59E0B"),
        ("8-D Nested L1/L2 LogReg", "8-D Non-Frontopolar", "Nested L1/L2 LogReg", "#10B981"),
        ("1,140-D SelectKBest Ridge", "1,140-D Full Space", "Nested SelectKBest Ridge", "#3B82F6"),
        ("1,140-D PCA-k Ridge", "1,140-D Full Space", "Nested PCA-k Ridge", "#6366F1"),
        ("1,140-D SelectKBest SVM", "1,140-D Full Space", "Nested SelectKBest SVM", "#64748B"),
        ("1,140-D SelectKBest RF", "1,140-D Full Space", "Nested SelectKBest RF", "#475569"),
        ("1,140-D Sparse L1/L2", "1,140-D Full Space", "Nested Sparse L1/L2", "#94A3B8"),
    ]
    yn = np.arange(len(nest_rows))[::-1]
    for i, (lbl, sp, mod, col) in enumerate(nest_rows):
        r = bench[(bench.Feature_Space == sp) & (bench.Model == mod)].iloc[0]
        ax.errorbar(
            r["Mean_AUC"], yn[i],
            xerr=[[r["Mean_AUC"] - r["CI95_Low"]], [r["CI95_High"] - r["Mean_AUC"]]],
            fmt="s", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.2,
        )
        ax.text(r["CI95_High"] + 0.006, yn[i], f"{r['Mean_AUC']:.3f} [{r['CI95_Low']:.3f}, {r['CI95_High']:.3f}]",
                va="center", ha="left", fontsize=8.0)
    ax.axvline(0.5, color="black", ls="--", lw=1.0)
    ax.axvline(0.680, color="#D97706", ls=":", lw=1.4, label="Age+Sex+Year RF (0.680)")
    ax.set_yticks(yn)
    ax.set_yticklabels([n[0] for n in nest_rows], fontsize=8.8)
    ax.set_xlim(0.41, 0.80)
    ax.set_xlabel("Nested-CV OOF ROC-AUC (95% Participant-Bootstrap CI)")
    ax.set_title("(C) 5×5 Outer × 3-Fold Inner Nested-CV Benchmark\n(All EEG-only pipelines plateau at 0.505–0.613)", weight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax.grid(True, axis="x", ls="--", alpha=0.3)

    # Panel D: Primary Pair-Grouped 1:1 Age/Sex/Year Matched Subsample (N = 134)
    ax = axes[1, 1]
    m_show = pg_df[pg_df["Feature_Space"] != "Matched Age+Sex+Year (Balance Check)"].copy().reset_index(drop=True)
    labels_m = [f"{r['Feature_Space'].replace('Matched ', '').replace(' Non-Frontopolar', '').replace(' Full Space', '')} {r['Model']}"
                for _, r in m_show.iterrows()]
    y_m = np.arange(len(m_show))[::-1]
    for i, r in m_show.iterrows():
        col = "#E11D48" if "8-D" in r["Feature_Space"] else "#475569"
        ax.errorbar(
            r["PairGrouped_Mean_AUC"], y_m[i],
            xerr=[[r["PairGrouped_Mean_AUC"] - r["PairBoot_CI95_Low"]], [r["PairBoot_CI95_High"] - r["PairGrouped_Mean_AUC"]]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.2,
        )
        ax.text(r["PairBoot_CI95_High"] + 0.006, y_m[i],
                f"{r['PairGrouped_Mean_AUC']:.3f} [{r['PairBoot_CI95_Low']:.3f}, {r['PairBoot_CI95_High']:.3f}]",
                va="center", ha="left", fontsize=8.0)
    ax.axvline(0.5, color="black", ls="--", lw=1.0)
    ax.set_yticks(y_m)
    ax.set_yticklabels(labels_m, fontsize=8.8)
    ax.set_xlim(0.38, 0.84)
    ax.set_ylim(-1.35, len(m_show) - 0.35)
    ax.set_xlabel("Pair-Grouped 1:1 Matched ROC-AUC (N = 134, 95% Pair-Boot CI)")
    ax.set_title("(D) 1:1 Age-, Sex-, and Year-Matched Subsample (N = 134)\n(Pair-grouped CV: 8-D AUC = 0.489–0.602; all 8 models 0.452–0.602)", weight="bold")
    ax.text(0.39, -1.18, "Covariate balance (67 BD vs 67 MDD): Age |SMD|=0.014, Sex |SMD|=0.000, Year |SMD|=0.003 (all p >= 0.93)",
            va="bottom", ha="left", fontsize=7.4, bbox=dict(boxstyle="round,pad=0.32", fc="#F1F5F9", ec="#64748B", lw=0.8))
    ax.grid(True, axis="x", ls="--", alpha=0.3)

    plt.tight_layout(pad=2.0)
    fig.savefig(FIG_DIR / "Figure_2_Confounding_Nested_And_Matched_Benchmarks.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_2_Confounding_Nested_And_Matched_Benchmarks.pdf", bbox_inches="tight")
    plt.close()
    print("  ✓ Figure 2 saved.")


def plot_figure_3():
    print("Rendering Figure 3: ROC, PR, Probability Calibration & Decision Curve Analysis...")
    raw = np.load(FROZEN_DIR / "benchmark_draws_full.npz")
    y = raw["y"]
    bench = pd.read_csv(FROZEN_DIR / "benchmark_table_complete.csv")
    dca = pd.read_csv(FROZEN_DIR / "decision_curve_net_benefit.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))

    curve_specs = [
        ("Age+Sex+Year RF", raw["oof_asy_rf"], "#D97706", "-", 2.2, "Age + Sex + Year", "RF"),
        ("Age+Sex+Year+8-D RF", raw["oof_asy8_rf"], "#7C3AED", "--", 2.0, "Age + Sex + Year + 8-D", "RF"),
        ("8-D RF", raw["oof_8d_rf"], "#E11D48", "-", 2.2, "8-D Non-Frontopolar", "RF"),
        ("8-D RBF-SVM", raw["oof_8d_svm"], "#0EA5E9", "-", 1.8, "8-D Non-Frontopolar", "RBF-SVM"),
        ("1,140-D Nested SelectKBest RF", raw["oof_n_kb_rf"], "#10B981", "-.", 1.6, "1,140-D Full Space", "Nested SelectKBest RF"),
        ("1,140-D RBF-SVM", raw["oof_1140_svm"], "#64748B", ":", 1.6, "1,140-D Full Space", "RBF-SVM"),
    ]

    # (A) ROC
    ax = axes[0, 0]
    for lbl, p, col, ls, lw, sp, md in curve_specs:
        fpr, tpr, _ = roc_curve(y, p)
        row = bench[(bench.Feature_Space == sp) & (bench.Model == md)].iloc[0]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} (AUC={row['Mean_AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("(A) Out-of-Fold ROC Curves (N = 266; 67 BD, 199 MDD)", weight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    # (B) PR
    ax = axes[0, 1]
    for lbl, p, col, ls, lw, sp, md in curve_specs:
        pr, rc, _ = precision_recall_curve(y, p)
        row = bench[(bench.Feature_Space == sp) & (bench.Model == md)].iloc[0]
        ax.plot(rc, pr, color=col, ls=ls, lw=lw, label=f"{lbl} (PR-AUC={row['PR_AUC']:.3f})")
    ax.axhline(y.mean(), color="gray", ls="--", lw=1.0, label=f"BD Prevalence ({y.mean():.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("(B) Precision–Recall Curves Relative to 25.2% Prevalence", weight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # (C) 5-Bin Reliability Diagram (Calibration)
    ax = axes[1, 0]
    cal_models = [
        ("Age+Sex+Year RF", raw["oof_asy_rf"], "#D97706", "Age + Sex + Year", "RF"),
        ("Age+Sex+Year+8-D RF", raw["oof_asy8_rf"], "#7C3AED", "Age + Sex + Year + 8-D", "RF"),
        ("8-D RF", raw["oof_8d_rf"], "#E11D48", "8-D Non-Frontopolar", "RF"),
        ("8-D RBF-SVM", raw["oof_8d_svm"], "#0EA5E9", "8-D Non-Frontopolar", "RBF-SVM"),
        ("1,140-D SelectKBest RF", raw["oof_n_kb_rf"], "#10B981", "1,140-D Full Space", "Nested SelectKBest RF"),
    ]
    bins = np.linspace(0, 1, 6)
    for lbl, p, col, sp, md in cal_models:
        row = bench[(bench.Feature_Space == sp) & (bench.Model == md)].iloc[0]
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
            if m.sum() >= 3:
                xs.append(p[m].mean())
                ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", lw=1.8, color=col,
                label=f"{lbl} (slope={row['Cal_Slope']:.2f}, ECE={row['ECE']:.3f})")
    ax.plot([0, 0.8], [0, 0.8], "--", color="black", lw=1.0, label="Perfect Calibration")
    ax.axhline(y.mean(), color="#94A3B8", ls=":", lw=1.0)
    ax.set_xlim(0.0, 0.72)
    ax.set_ylim(0.0, 0.72)
    ax.set_xlabel("Mean Predicted BD Probability (5 Equal-Width Bins)")
    ax.set_ylabel("Observed BD Proportion")
    ax.set_title("(C) Probability Calibration & Expected Calibration Error", weight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=7.9)

    # (D) Decision Curve Analysis (DCA)
    ax = axes[1, 1]
    t = dca["Threshold"]
    ax.plot(t, dca["Treat_All"], color="#94A3B8", ls="--", lw=1.3, label="Refer All for BD")
    ax.plot(t, dca["Treat_None"], color="black", ls="-", lw=1.2, label="Refer None")
    ax.plot(t, dca["AgeSex_RF"], color="#0EA5E9", ls="-.", lw=1.6, label="Age + Sex RF")
    ax.plot(t, dca["AgeSexYear_RF"], color="#D97706", ls="-", lw=2.3, label="Age + Sex + Year RF")
    ax.plot(t, dca["AgeSexYear8D_RF"], color="#7C3AED", ls="--", lw=2.0, label="Age + Sex + Year + 8-D RF")
    ax.plot(t, dca["8D_RF"], color="#E11D48", ls="-", lw=1.8, label="8-D EEG RF Alone")
    ax.set_xlim(0.10, 0.50)
    ax.set_ylim(-0.04, 0.19)
    ax.set_xlabel(r"Decision Threshold Probability ($p_t$)")
    ax.set_ylabel("Clinical Net Benefit")
    ax.set_title("(D) Decision Curve Analysis & Fixed-Specificity Sensitivity\n" + r"(No primary net-benefit gain across $p_t = 0.10\text{–}0.45$; $p_t = 0.50$ NB $\leq 0.011$)", weight="bold")
    ax.text(0.28, 0.125, "Sens @ 80% / 90% Spec:\n• 8-D RF: 39.7% / 27.5%\n• Year+Age+Sex RF: 43.9% / 24.5%\n• +8-D RF: 43.9% / 25.7%",
            fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec="#D97706", lw=0.8))
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    plt.tight_layout(pad=2.0)
    fig.savefig(FIG_DIR / "Figure_3_Clinical_Operating_Calibration_DCA.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_3_Clinical_Operating_Calibration_DCA.pdf", bbox_inches="tight")
    plt.close()
    print("  ✓ Figure 3 saved.")


def plot_figure_4(cdf_coh):
    print("Rendering Figure 4: Montage Sensitivity, Broadband Coupling & Transdiagnostic Coherence...")
    f_df = pd.read_csv(FROZEN_DIR / "frontopolar_cross_frequency_pooled_d.csv")

    fig = plt.figure(figsize=(18.2, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.35], wspace=0.52)

    # Panel A: Cross-frequency broadband attenuation
    ax1 = fig.add_subplot(gs[0])
    bands = ["Delta (1-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-12 Hz)", "Beta (12-25 Hz)", "High Beta (25-30 Hz)", "Gamma (30-40 Hz)"]
    short_bands = ["Delta", "Theta", "Alpha", "Beta", "High\nBeta", "Gamma"]
    d_fp1_fz = [f_df[(f_df["edge"] == "a.FP1.e.Fz") & (f_df["band"] == b)]["cohens_d_pooled"].values[0] for b in bands]
    d_fp1_fp2 = [f_df[(f_df["edge"] == "a.FP1.b.FP2") & (f_df["band"] == b)]["cohens_d_pooled"].values[0] for b in bands]
    x_idx = np.arange(len(short_bands))
    ax1.plot(x_idx, d_fp1_fz, marker="o", lw=2.2, color="#E11D48", label="Fp1–Fz (Frontopolar–Midline)")
    ax1.plot(x_idx, d_fp1_fp2, marker="s", lw=2.0, ls="--", color="#F59E0B", label="Fp1–Fp2 (≈3 cm Forehead Pair)")
    ax1.axhline(0, color="black", ls=":", lw=1.0)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(short_bands, fontsize=8.4)
    ax1.set_ylim(-0.85, 0.08)
    ax1.set_ylabel("Cohen's d (MDD − HC, BRMH N = 294)")
    ax1.set_title("(A) Broadband Frequency-Dependent Attenuation\n(1–40 Hz; broadband effect-size gradient)", weight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)

    # Panel B: External deduplicated Mumtaz EC check (N = 56: 29 MDD, 27 HC) vs BRMH (N = 294)
    ax2 = fig.add_subplot(gs[1])
    mum_df = pd.read_csv(FROZEN_DIR / "mumtaz_portability_audit.csv")
    m_le = mum_df[(mum_df["ref"] == "LE") & (mum_df["band"] == "delta") & (mum_df["edge"] == "Fp1-Fz")].iloc[0]
    m_car = mum_df[(mum_df["ref"] == "CAR") & (mum_df["band"] == "delta") & (mum_df["edge"] == "Fp1-Fz")].iloc[0]
    n_mum = int(m_le["n_mdd"] + m_le["n_hc"])
    datasets = ["BRMH (N = 294)\nLinked Mastoids", f"Mumtaz EC (N = {n_mum})\nLinked Earlobe (LE)", f"Mumtaz EC (N = {n_mum})\nCommon Average (CAR)"]
    d_vals = [-0.728, float(m_le["d_MDD_minus_HC"]), float(m_car["d_MDD_minus_HC"])]
    p_vals = [r"$p=2.1\times10^{-7}$", f"p = {m_le['p']:.4f}", f"p = {m_car['p']:.3f}"]
    bar_cols = ["#0D9488", "#E11D48", "#64748B"]
    yp = np.arange(len(datasets))
    ax2.barh(yp, d_vals, color=bar_cols, height=0.52, edgecolor="black", lw=0.9)
    ax2.axvline(0, color="black", ls="--", lw=1.0)
    for i, (d, p) in enumerate(zip(d_vals, p_vals)):
        xp = max(d, 0) + 0.06
        ax2.text(xp, i, f"d = {d:+.3f}\n({p})", va="center", ha="left", fontsize=8.0, weight="bold", color="#0F172A")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(datasets, fontsize=8.5)
    ax2.set_xlim(-0.98, 2.05)
    ax2.set_xlabel("Cohen's d (MDD − HC), Delta Fp1–Fz")
    ax2.set_title("(B) Cross-Site & Reference-Dependent Coherence Shifts\n" + r"(Identical Mumtaz EC epochs N = 56: LE vs CAR; Ref$\times$Diag $p = 3.65\times10^{-5}$)", weight="bold")
    ax2.grid(True, axis="x", ls="--", alpha=0.3)

    # Panel C: Transdiagnostic non-specificity across all 11 DSM disorders vs HC
    ax3 = fig.add_subplot(gs[2])
    csort = cdf_coh.sort_values("d_global_coh").copy().reset_index(drop=True)
    csort["Short"] = csort["Disorder_vs_HC"].str.replace("Obsessive compulsitve disorder", "OCD") \
        .str.replace("Posttraumatic stress disorder", "PTSD") \
        .str.replace("Behavioral addiction disorder", "Behavioral Add.") \
        .str.replace("Alcohol use disorder", "Alcohol Use Dis.") \
        .str.replace("Social anxiety disorder", "Social Anxiety") \
        .str.replace("Depressive disorder", "Unipolar MDD") \
        .str.replace("Bipolar disorder", "Bipolar Dis.") \
        .str.replace("Acute stress disorder", "Acute Stress") \
        .str.replace("Adjustment disorder", "Adjustment Dis.") \
        .str.replace("Panic disorder", "Panic Dis.") + " (n=" + csort["N_case"].astype(str) + ")"

    yc = np.arange(len(csort))
    for i, r in csort.iterrows():
        col = "#E11D48" if r["q_global_coh"] < 0.05 else "#94A3B8"
        ax3.errorbar(r["d_global_coh"], i, xerr=1.96 * r["se_global_coh"], fmt="o", color=col, ecolor=col,
                     elinewidth=1.5, capsize=3, markersize=5.5)
    ax3.axvline(0, color="black", ls="--", lw=1.0)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(csort["Short"], fontsize=8.3)
    ax3.set_xlim(-1.02, 0.22)
    ax3.set_xlabel("Global-Coherence-Adjusted Cohen's d (± 95% CI)")
    ax3.set_title("(C) Frontopolar–Midline Coherence Effects Across 11 Disorders\n(10/11 show FDR q < 0.05 adjusted reduction vs HC)", weight="bold")
    ax3.grid(True, axis="x", ls="--", alpha=0.3)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.14)
    fig.savefig(FIG_DIR / "Figure_4_Montage_Sensitivity_And_Broadband_Coupling.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_4_Montage_Sensitivity_And_Broadband_Coupling.pdf", bbox_inches="tight")
    plt.close()
    print("  ✓ Figure 4 saved.")


def plot_supplementary_figures():
    print("Rendering Supplementary Figures S1 & S2...")
    # Figure S1: 171-edge ranking, 50/50 split-half shrinkage, and 24-test TOST Power & Equivalence
    e_df = pd.read_csv(AUDIT_DIR / "delta_171_edge_full_ranking.csv")
    s_df = pd.read_csv(AUDIT_DIR / "delta_split_half_shrinkage.csv")
    t_df = pd.read_csv(FROZEN_DIR / "comprehensive_tost_equivalence_table.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    ax1 = axes[0]
    ax1.plot(e_df["rank"], e_df["d_full"], color="#0F172A", lw=1.8)
    fp_pts = e_df[e_df["has_fp"]]
    ax1.scatter(fp_pts["rank"], fp_pts["d_full"], color="#E11D48", s=24, alpha=0.85, label="Edges Involving Fp1 or Fp2")
    ax1.axhline(0, color="gray", ls="--", lw=1.0)
    top1 = e_df.iloc[0]
    ax1.annotate(f"#1: Fp1–Fz\nd = {top1['d_full']:.3f}", xy=(1, top1["d_full"]), xytext=(36, -0.68),
                 fontsize=8.2, weight="bold", color="#E11D48", arrowprops=dict(arrowstyle="->", color="#E11D48"))
    ax1.set_xlabel("Edge Rank Across 171 Delta Coherence Pairs")
    ax1.set_ylabel("Cohen's d (MDD − HC, N = 294)")
    ax1.set_title("(A) Whole-Scalp 171-Edge Exploratory Ranking", weight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax1.grid(True, ls="--", alpha=0.3)

    ax2 = axes[1]
    ax2.scatter(s_df["d_discovery"], s_df["d_replication"], color="#475569", alpha=0.55, s=22)
    lims = [min(s_df["d_discovery"].min(), s_df["d_replication"].min()) - 0.08, 0.25]
    ax2.plot(lims, lims, "--", color="gray", label="Identity Line")
    r_fp = s_df[s_df["edge"] == "a.FP1.e.Fz"].iloc[0]
    ax2.scatter(r_fp["d_discovery"], r_fp["d_replication"], color="#E11D48", s=90, zorder=5, label="Fp1–Fz Candidate")
    ax2.annotate(f"Fp1–Fz:\nDisc {r_fp['d_discovery']:.3f}\nRepl {r_fp['d_replication']:.3f}",
                 xy=(r_fp["d_discovery"], r_fp["d_replication"]), xytext=(-0.48, -0.78),
                 fontsize=8.2, weight="bold", color="#E11D48", arrowprops=dict(arrowstyle="->", color="#E11D48"))
    ax2.set_xlabel("Discovery Partition d (n = 146)")
    ax2.set_ylabel("Replication Partition d (n = 148)")
    ax2.set_title("(B) 50/50 Split-Half Internal Check", weight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(True, ls="--", alpha=0.3)

    # Panel C: 24-test TOST matrix with BH q and analytical power
    ax3 = axes[2]
    t30 = t_df[t_df["Equivalence_Margin_SD"] == "±0.30"].copy().reset_index(drop=True)
    t20 = t_df[t_df["Equivalence_Margin_SD"] == "±0.20"].copy().reset_index(drop=True)
    q_all = multipletests(t_df["p_TOST"], method="fdr_bh")[1]
    t_df["q_TOST"] = q_all
    q30 = t_df[t_df["Equivalence_Margin_SD"] == "±0.30"]["q_TOST"].values
    q20 = t_df[t_df["Equivalence_Margin_SD"] == "±0.20"]["q_TOST"].values
    yt = np.arange(len(t30))[::-1]
    ax3.axvspan(-0.30, 0.30, color="#10B981", alpha=0.10, label="±0.30 SD Margin")
    ax3.axvspan(-0.20, 0.20, color="#0EA5E9", alpha=0.12, label="±0.20 SD Margin")
    ax3.axvline(0, color="black", ls="--", lw=1.0)
    for i, r in t30.iterrows():
        col = "#D97706" if r["p_TOST"] < 0.05 else "#475569"
        ax3.plot([r["CI_90_Low"], r["CI_90_High"]], [yt[i], yt[i]], color=col, lw=2.3)
        ax3.scatter(r["Cohen_d"], yt[i], color=col, s=36, zorder=5)
        ax3.text(0.46, yt[i], f"p30={r['p_TOST']:.3f}, q={q30[i]:.3f}", va="center", ha="left", fontsize=7.2, color=col)
    lbls = [f"{r['Comparison'].replace(' vs. Unipolar MDD','').replace(' Disorder','')}: {r['Biophysical_Marker'].replace('Macroscopic ','').replace(' Power','')}"
            for _, r in t30.iterrows()]
    ax3.set_yticks(yt)
    ax3.set_yticklabels(lbls, fontsize=7.6)
    ax3.set_xlim(-0.56, 0.92)
    ax3.set_ylim(-1.6, len(t30) - 0.35)
    ax3.set_xlabel("90% TOST Confidence Interval (Cohen's d)")
    ax3.set_title("(C) 24-Test TOST Equivalence Audit (q_min = 0.320 NS)\n(±0.30 SD power = 17.5%–60.9%; ±0.20 SD = 0%–1.9%)", weight="bold")
    ax3.legend(loc="lower left", frameon=True, fontsize=7.5)
    ax3.grid(True, axis="x", ls="--", alpha=0.3)

    plt.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "Figure_S1_Exploratory_171Edge_SplitHalf_And_TOST_Power.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_S1_Exploratory_171Edge_SplitHalf_And_TOST_Power.pdf", bbox_inches="tight")
    plt.close()

    # Figure S2: All 11 individual DSM subgroups vs HC for Central Beta & Spectral Tilt 17-ch (true LTO)
    df_lto = pd.read_csv(FROZEN_DIR / "ancova_lto_and_year_sensitivity.csv")
    df_sub = df_lto[df_lto["Window"] == "All_945"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.4))
    for ax, mk, lbl_m2, title_m in [
        (axes[0], "Central_Beta", "+ LTO Global Power (Model 2)", "(A) Central Beta Power Across All 11 DSM Disorders vs HC\n(LTO Global-Power adjustment attenuates BD, MDD & SCZ below q = 0.05)"),
        (axes[1], "Spectral_Tilt_17ch", "+ Global Power (Model 2)", "(B) 17-Channel Spectral Tilt Across All 11 DSM Disorders vs HC\n(No contrast survives 11-disorder FDR q < 0.05)")
    ]:
        sub = df_sub[df_sub["Marker"] == mk].sort_values("d_M1_Demog", ascending=False).copy().reset_index(drop=True)
        ys = np.arange(len(sub))[::-1]
        q_col_x = 0.65 if mk == "Central_Beta" else 0.24
        for i, r in sub.iterrows():
            ax.scatter(r["d_M1_Demog"], ys[i] + 0.14, color="#0EA5E9", marker="s", s=55, label="Demog-Adj (Model 1)" if i == 0 else "")
            ax.scatter(r["d_M2_LTO"], ys[i] - 0.14, color="#E11D48", marker="D", s=55, label=lbl_m2 if i == 0 else "")
            ax.plot([r["d_M1_Demog"], r["d_M2_LTO"]], [ys[i] + 0.14, ys[i] - 0.14], color="#94A3B8", lw=1.2)
            ax.text(q_col_x, ys[i],
                    f"q1={r['q11_M1_Demog']:.3f} -> q2={r['q11_M2_LTO']:.3f}", va="center", ha="left", fontsize=7.8, color="#1E293B")
        ax.axvline(0, color="black", ls="--", lw=1.0)
        dnames = [
            f"{r['Disorder'].replace('Obsessive-Compulsive Disorder', 'OCD').replace('Obsessive compulsitve disorder', 'OCD')} (n={int(r['N_Case'])})"
            for _, r in sub.iterrows()
        ]
        ax.set_yticks(ys)
        ax.set_yticklabels(dnames, fontsize=8.4)
        ax.set_xlim(-0.22 if mk == "Central_Beta" else -0.45, 1.18 if mk == "Central_Beta" else 0.72)
        ax.set_xlabel(r"Covariate-Adjusted Cohen's $d = 2t/\sqrt{\mathrm{df}}$ (Disorder − HC)")
        ax.set_title(title_m, weight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.4)
        ax.grid(True, axis="x", ls="--", alpha=0.3)

    plt.tight_layout(pad=1.8)
    fig.savefig(FIG_DIR / "Figure_S2_All_11_Disorders_GlobalPower_Beta_Audit.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure_S2_All_11_Disorders_GlobalPower_Beta_Audit.pdf", bbox_inches="tight")
    plt.close()
    print("  ✓ Supplementary Figures S1 & S2 saved.")


def main():
    kdf, cdf_coh = compute_and_save_supplementary_ancovas()
    plot_figure_1(kdf)
    plot_figure_2()
    plot_figure_3()
    plot_figure_4(cdf_coh)
    plot_supplementary_figures()
    print("🎉 All 4 main + 2 supplementary figures rendered successfully!")


if __name__ == "__main__":
    main()
