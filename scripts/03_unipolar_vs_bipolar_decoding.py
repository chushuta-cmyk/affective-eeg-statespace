#!/usr/bin/env python3
"""
scripts/03_unipolar_vs_bipolar_decoding.py
-----------------------------------------
Evaluates machine learning classifiers for the critical clinical differential
diagnosis problem: Bipolar Disorder (n=67) vs. Unipolar MDD (n=199).
Strict 5-fold Stratified Cross-Validation with fold-nested standardization.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def load_mdd_vs_bd_data():
    df = pd.read_csv(PROCESSED_DIR / "brmh_biophysical_statespace.csv")
    
    # Filter to MDD and BD
    mdd_bd = df[df["specific.disorder"].isin(["Depressive disorder", "Bipolar disorder"])].copy()
    
    # Binary label: 1 = Bipolar Disorder, 0 = Unipolar Depressive Disorder
    mdd_bd["target"] = (mdd_bd["specific.disorder"] == "Bipolar disorder").astype(int)
    
    print(f"Loaded cohort for MDD vs. BD:")
    print(f"  Unipolar MDD (0): {sum(mdd_bd['target'] == 0)}")
    print(f"  Bipolar Disorder (1): {sum(mdd_bd['target'] == 1)}")
    print(f"  Total: {len(mdd_bd)}")
    
    return mdd_bd

def evaluate_models(df):
    print("\n🔬 Running 5-Fold Stratified Cross-Validation Benchmark...")
    
    # Feature subsets
    all_features = [c for c in df.columns if c.startswith("AB.") or c.startswith("COH.")]
    coh_features = [c for c in df.columns if c.startswith("COH.")]
    ab_features = [c for c in df.columns if c.startswith("AB.")]
    composite_features = [
        "Frontal_Theta", "Central_Beta", "High_Beta", "Posterior_Alpha",
        "FAA_F4_F3", "FAA_F8_F7", "Spectral_Tilt_LF_HF",
        "Fronto_Temporal_Slow_Coherence", "Frontopolar_Midline_Coherence"
    ]
    
    feature_sets = {
        "All Features (1,140-D Power + Coherence)": all_features,
        "Network Coherence Only (1,026-D FC)": coh_features,
        "Spectral Power Only (114-D Power)": ab_features,
        "Biophysical State-Space (9-D Canonical)": composite_features
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y = df["target"].values
    
    results = []
    
    for fset_name, fcols in feature_sets.items():
        print(f"\nEvaluating Feature Set: {fset_name} (dim={len(fcols)})...")
        X = df[fcols].values
        
        models = {
            "Tuned Ridge Classifier": RidgeClassifierCV(alphas=np.logspace(-3, 4, 15)),
            "Logistic Regression (L2)": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            "Linear SVM": SVC(kernel="linear", probability=True, C=0.1, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
            "Gradient Boosting (GBDT)": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        }
        
        for model_name, model in models.items():
            oof_preds = np.zeros(len(y))
            oof_probs = np.zeros(len(y))
            
            for train_idx, test_idx in skf.split(X, y):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                model.fit(X_train_scaled, y_train)
                
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_test_scaled)[:, 1]
                elif hasattr(model, "decision_function"):
                    dfunc = model.decision_function(X_test_scaled)
                    probs = 1 / (1 + np.exp(-dfunc))
                else:
                    probs = model.predict(X_test_scaled)
                    
                oof_probs[test_idx] = probs
                oof_preds[test_idx] = (probs >= 0.5).astype(int)
                
            auc = roc_auc_score(y, oof_probs)
            bacc = balanced_accuracy_score(y, oof_preds)
            acc = accuracy_score(y, oof_preds)
            
            # Bootstrap 95% CI for AUC
            boot_aucs = []
            rng = np.random.default_rng(42)
            for _ in range(1000):
                boot_idx = rng.choice(len(y), size=len(y), replace=True)
                if len(np.unique(y[boot_idx])) > 1:
                    boot_aucs.append(roc_auc_score(y[boot_idx], oof_probs[boot_idx]))
            ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
            
            results.append({
                "Feature_Set": fset_name,
                "Model": model_name,
                "ROC_AUC": auc,
                "AUC_CI_Lower": ci_low,
                "AUC_CI_Upper": ci_high,
                "Balanced_Accuracy": bacc,
                "Raw_Accuracy": acc
            })
            
            print(f"  {model_name:28s}: ROC-AUC = {auc:.3f} [{ci_low:.3f}, {ci_high:.3f}], BAcc = {bacc:.3f}")
            
    res_df = pd.DataFrame(results)
    out_csv = REPORTS_DIR / "unipolar_vs_bipolar_benchmark.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n✓ Complete benchmark saved to: {out_csv}")
    
    return res_df

def main():
    print("=" * 70)
    print("🚀 Step 3: Benchmarking Unipolar MDD vs. Bipolar Disorder Classification")
    print("=" * 70)
    df = load_mdd_vs_bd_data()
    evaluate_models(df)
    print("\n🎉 Step 3 complete! MDD vs. BD models evaluated under strict CV.")

if __name__ == "__main__":
    main()
