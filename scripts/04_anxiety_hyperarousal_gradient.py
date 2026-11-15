#!/usr/bin/env python3
"""
scripts/04_anxiety_hyperarousal_gradient.py
-------------------------------------------
Analyzes the cortical hyperarousal gradient in Anxiety vs. Healthy Controls
and Anxiety vs. Unipolar MDD, and evaluates continuous STAI anxiety tracking.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_anxiety_vs_controls(df):
    print("\n🔬 1. Benchmarking Anxiety Disorders (n=107) vs. Healthy Controls (n=95)...")
    
    anx_hc = df[df["specific.disorder"].isin(["Panic disorder", "Social anxiety disorder", "Healthy control"])].copy()
    anx_hc["target"] = (anx_hc["specific.disorder"] != "Healthy control").astype(int)
    
    y = anx_hc["target"].values
    
    feature_sets = {
        "Biophysical State-Space (9-D)": [
            "Frontal_Theta", "Central_Beta", "High_Beta", "Posterior_Alpha",
            "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
            "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"
        ],
        "Frontopolar-Midline Coherence Alone (1-D)": ["Frontopolar_Midline_Coherence"],
        "All Power + Coherence (1,140-D)": [c for c in df.columns if c.startswith("AB.") or c.startswith("COH.")]
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    
    for fset_name, fcols in feature_sets.items():
        X = anx_hc[fcols].values
        
        models = {
            "Tuned Ridge": RidgeClassifierCV(alphas=np.logspace(-3, 4, 15)),
            "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
            "GBDT": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        }
        
        for mname, model in models.items():
            oof_probs = np.zeros(len(y))
            for train_idx, test_idx in skf.split(X, y):
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X[train_idx])
                X_test = scaler.transform(X[test_idx])
                
                model.fit(X_train, y[train_idx])
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_test)[:, 1]
                elif hasattr(model, "decision_function"):
                    dfunc = model.decision_function(X_test)
                    probs = 1 / (1 + np.exp(-dfunc))
                else:
                    probs = model.predict(X_test)
                oof_probs[test_idx] = probs
                
            auc = roc_auc_score(y, oof_probs)
            bacc = balanced_accuracy_score(y, (oof_probs >= 0.5).astype(int))
            results.append({"Comparison": "Anxiety_vs_HC", "Feature_Set": fset_name, "Model": mname, "AUC": auc, "BAcc": bacc})
            print(f"  [{fset_name[:25]:25s}] {mname:20s}: AUC = {auc:.3f}, BAcc = {bacc:.3f}")
            
    return pd.DataFrame(results)

def evaluate_anxiety_vs_mdd(df):
    print("\n🔬 2. Benchmarking Anxiety Disorders (n=107) vs. Unipolar MDD (n=199)...")
    
    anx_mdd = df[df["specific.disorder"].isin(["Panic disorder", "Social anxiety disorder", "Depressive disorder"])].copy()
    anx_mdd["target"] = (anx_mdd["specific.disorder"] != "Depressive disorder").astype(int) # 1 = Anxiety, 0 = MDD
    
    y = anx_mdd["target"].values
    
    feature_sets = {
        "Biophysical State-Space (9-D)": [
            "Frontal_Theta", "Central_Beta", "High_Beta", "Posterior_Alpha",
            "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
            "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"
        ]
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    
    for fset_name, fcols in feature_sets.items():
        X = anx_mdd[fcols].values
        
        models = {
            "Tuned Ridge": RidgeClassifierCV(alphas=np.logspace(-3, 4, 15)),
            "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            "GBDT": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        }
        
        for mname, model in models.items():
            oof_probs = np.zeros(len(y))
            for train_idx, test_idx in skf.split(X, y):
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X[train_idx])
                X_test = scaler.transform(X[test_idx])
                
                model.fit(X_train, y[train_idx])
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_test)[:, 1]
                else:
                    dfunc = model.decision_function(X_test)
                    probs = 1 / (1 + np.exp(-dfunc))
                oof_probs[test_idx] = probs
                
            auc = roc_auc_score(y, oof_probs)
            bacc = balanced_accuracy_score(y, (oof_probs >= 0.5).astype(int))
            results.append({"Comparison": "Anxiety_vs_MDD", "Feature_Set": fset_name, "Model": mname, "AUC": auc, "BAcc": bacc})
            print(f"  [{fset_name[:25]:25s}] {mname:20s}: AUC = {auc:.3f}, BAcc = {bacc:.3f}")
            
    return pd.DataFrame(results)

def main():
    print("=" * 70)
    print("🚀 Step 4: Anxiety Hyperarousal Gradient & Differential Decoding")
    print("=" * 70)
    df = pd.read_csv(PROCESSED_DIR / "brmh_biophysical_statespace.csv")
    res1 = evaluate_anxiety_vs_controls(df)
    res2 = evaluate_anxiety_vs_mdd(df)
    
    full_res = pd.concat([res1, res2], ignore_index=True)
    out_csv = REPORTS_DIR / "anxiety_decoding_benchmark.csv"
    full_res.to_csv(out_csv, index=False)
    print(f"\n✓ Anxiety benchmark results saved to: {out_csv}")
    print("\n🎉 Step 4 complete! Anxiety models evaluated.")

if __name__ == "__main__":
    main()
