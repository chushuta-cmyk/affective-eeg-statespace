#!/usr/bin/env python3
"""
scripts/12_export_operating_metrics.py
----------------------------------------
1. Computes extended classification metrics (Sensitivity, Specificity, PPV, NPV,
   Balanced Accuracy, Brier Score) from the frozen out-of-fold probability draws
   in reports/frozen_benchmark_results/benchmark_raw_draws.npz.
2. Computes consistent sample-size pooled-SD Cohen's d for the cross-frequency
   frontopolar attenuation profile so Delta Fp1-Fz matches d = -0.728 everywhere.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    brier_score_loss, precision_recall_curve, auc
)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "data" / "raw" / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
FROZEN_DIR = BASE_DIR / "reports" / "frozen_benchmark_results"


def export_extended_benchmark():
    raw = np.load(FROZEN_DIR / "benchmark_raw_draws.npz", allow_pickle=True)
    bench = pd.read_csv(FROZEN_DIR / "matched_model_benchmark_table_2.csv")
    y = raw["y"]
    keys = list(raw["keys"])

    ext_rows = []
    for k in keys:
        space, model = k.split("::")
        P = raw[f"oof::{k}"]  # shape (5, 266)
        sens, spec, ppv, npv, bacc, brier, aucs, praucs = [], [], [], [], [], [], [], []
        for p in P:
            pred = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            sens.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            spec.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            ppv.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
            npv.append(tn / (tn + fn) if (tn + fn) > 0 else 0.0)
            bacc.append(balanced_accuracy_score(y, pred))
            brier.append(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
            aucs.append(roc_auc_score(y, p))
            pr, rc, _ = precision_recall_curve(y, p)
            praucs.append(auc(rc, pr))

        match = bench[(bench["Feature_Space"] == space) & (bench["Model"] == model)].iloc[0]
        ext_rows.append({
            "Feature_Space": space,
            "Model": model,
            "Dimensionality": int(match["Dimensionality"]),
            "Mean_AUC": float(match["Mean_AUC"]),
            "Std_AUC": float(match["Std_AUC_across_seeds"]),
            "Min_AUC": float(match["Min_AUC"]),
            "Max_AUC": float(match["Max_AUC"]),
            "CI95_Low": float(match["CI95_Low_participant_bootstrap"]),
            "CI95_High": float(match["CI95_High_participant_bootstrap"]),
            "PR_AUC": float(np.mean(praucs)),
            "Sensitivity_pct": float(np.mean(sens) * 100.0),
            "Specificity_pct": float(np.mean(spec) * 100.0),
            "Balanced_Acc_pct": float(np.mean(bacc) * 100.0),
            "PPV_pct": float(np.mean(ppv) * 100.0),
            "NPV_pct": float(np.mean(npv) * 100.0),
            "Brier_Score": float(np.mean(brier)),
        })

    # Append Random 9-Features Baseline row
    rand_row = bench[bench["Feature_Space"] == "Random 9-Features Baseline"].iloc[0]
    ext_rows.append({
        "Feature_Space": rand_row["Feature_Space"],
        "Model": rand_row["Model"],
        "Dimensionality": int(rand_row["Dimensionality"]),
        "Mean_AUC": float(rand_row["Mean_AUC"]),
        "Std_AUC": float(rand_row["Std_AUC_across_seeds"]),
        "Min_AUC": float(rand_row["Min_AUC"]),
        "Max_AUC": float(rand_row["Max_AUC"]),
        "CI95_Low": np.nan,
        "CI95_High": np.nan,
        "PR_AUC": np.nan,
        "Sensitivity_pct": np.nan,
        "Specificity_pct": np.nan,
        "Balanced_Acc_pct": np.nan,
        "PPV_pct": np.nan,
        "NPV_pct": np.nan,
        "Brier_Score": np.nan,
    })

    out_df = pd.DataFrame(ext_rows)
    out_csv = FROZEN_DIR / "matched_model_benchmark_table_legacy.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"✓ Saved extended Table 1 metrics to {out_csv}")
    print(out_df[["Feature_Space", "Model", "Mean_AUC", "Sensitivity_pct", "Specificity_pct", "PPV_pct", "NPV_pct", "Brier_Score"]].to_string(index=False))


def export_pooled_cross_frequency():
    df = pd.read_csv(RAW_CSV)
    mdd = df[df["specific.disorder"] == "Depressive disorder"]
    hc = df[df["specific.disorder"] == "Healthy control"]

    bands = [
        ("Delta (1-4 Hz)", "COH.A.delta"),
        ("Theta (4-8 Hz)", "COH.B.theta"),
        ("Alpha (8-12 Hz)", "COH.C.alpha"),
        ("Beta (12-25 Hz)", "COH.D.beta"),
        ("High Beta (25-30 Hz)", "COH.E.highbeta"),
        ("Gamma (30-40 Hz)", "COH.F.gamma"),
    ]
    target_edges = ["a.FP1.e.Fz", "b.FP2.e.Fz", "a.FP1.b.FP2", "m.T5.n.P3"]
    rows = []
    for b_name, pref in bands:
        cols = [c for c in df.columns if c.startswith(pref + ".")]
        d_map = {}
        for c in cols:
            edge = ".".join(c.split(".")[3:])
            x, y = mdd[c].values, hc[c].values
            sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
            d_map[edge] = (x.mean() - y.mean()) / sp
        ranked = sorted(d_map.items(), key=lambda kv: kv[1])
        rank_map = {e: idx + 1 for idx, (e, _) in enumerate(ranked)}
        for te in target_edges:
            rows.append({
                "band": b_name,
                "edge": te,
                "cohens_d_pooled": d_map[te],
                "rank_out_of_171": rank_map[te],
                "mean_mdd": mdd[f"{pref}.{te}"].mean(),
                "mean_hc": hc[f"{pref}.{te}"].mean(),
            })
    out_df = pd.DataFrame(rows)
    out_csv = FROZEN_DIR / "frontopolar_cross_frequency_pooled_d.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\n✓ Saved pooled-SD cross-frequency profile to {out_csv}")
    print(out_df[out_df["edge"] == "a.FP1.e.Fz"].to_string(index=False))


if __name__ == "__main__":
    export_extended_benchmark()
    export_pooled_cross_frequency()
