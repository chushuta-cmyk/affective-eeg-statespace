#!/usr/bin/env python3
"""
scripts/02d_consistent_benchmark_rerun.py
-----------------------------------------
Single-source-of-truth re-run of the MDD-vs-BD benchmark.

Primary statistic everywhere = MEAN OF PER-SEED OUT-OF-FOLD AUCs
(5 seeds x stratified 5-fold; AUC computed per seed on the 266 pooled OOF predictions).

 * Table 1 mean/SD/range           -> this statistic
 * Participant-clustered bootstrap -> participants resampled (N=2000); statistic recomputed per
                                      resample as the mean of the 5 per-seed AUCs. Point estimate of
                                      every difference = difference of Table 1 means.
 * Label permutation (N=1000)      -> same statistic, same pipeline, shuffled labels. Observed value is
                                      COMPUTED (not typed in).
 * Matched demographic baselines   -> Ridge and RF each evaluated on Age+Sex, 8-D EEG, Age+Sex+8-D EEG.
All raw draws are saved so figures plot real distributions.
"""
import importlib.util, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, precision_recall_curve, auc

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("audit02c", HERE / "02c_comprehensive_audit_and_benchmarking.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
OUT = audit.OUT_DIR
SEEDS = [42, 100, 2023, 7, 999]
N_BOOT, N_PERM = 2000, 1000


def make_clf(m, s):
    if m == 'ridge': return LogisticRegression(penalty='l2', C=0.1, solver='liblinear', random_state=s)
    if m == 'rf':    return RandomForestClassifier(n_estimators=100, max_depth=4, random_state=s)
    if m == 'gbdt':  return GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=s)
    if m == 'svm':   return SVC(kernel='rbf', C=1.0, probability=True, random_state=s)
    if m == 'enet':  return SGDClassifier(loss='log_loss', penalty='elasticnet', l1_ratio=0.5, alpha=0.01, random_state=s)


def oof_one_seed(X, y, m, s, pca_n=0):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr]); a, b = sc.transform(X[tr]), sc.transform(X[te])
        if pca_n:
            p = PCA(n_components=pca_n, random_state=s).fit(a); a, b = p.transform(a), p.transform(b)
        clf = make_clf(m, s).fit(a, y[tr])
        oof[te] = clf.predict_proba(b)[:, 1] if hasattr(clf, 'predict_proba') else 1 / (1 + np.exp(-clf.decision_function(b)))
    return oof


def oof_matrix(X, y, m, pca_n=0):
    return np.stack([oof_one_seed(X, y, m, s, pca_n) for s in SEEDS])           # (5, N)


def mean_auc(P, y, idx=None):
    if idx is None: return float(np.mean([roc_auc_score(y, p) for p in P]))
    return float(np.mean([roc_auc_score(y[idx], p[idx]) for p in P]))


def main():
    df = pd.read_csv(audit.RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])
    df = audit.extract_features(df)
    d = df[df['specific.disorder'].isin(['Depressive disorder', 'Bipolar disorder'])].copy()
    y = (d['specific.disorder'] == 'Bipolar disorder').astype(int).values
    f8 = ['Frontal_Theta_NoFp', 'Central_Beta', 'High_Beta', 'Posterior_Alpha', 'FAA_F4_F3', 'FAA_F8_F7',
          'Spectral_Tilt_17ch', 'Fronto_Temporal_Slow_Coherence']
    f9 = ['Frontal_Theta_9D', 'Central_Beta', 'High_Beta', 'Posterior_Alpha', 'FAA_F4_F3', 'FAA_F8_F7',
          'Spectral_Tilt_19ch', 'Fronto_Temporal_Slow_Coherence', 'Frontopolar_Midline_Coherence']
    fall = [c for c in d.columns if c.startswith('AB.') or c.startswith('COH.')]
    assert len(fall) == 1140
    X8, X9, XA = d[f8].values, d[f9].values, d[fall].values
    d['is_female'] = (d['sex'] == 'F').astype(int)
    XD = d[['age', 'is_female']].values
    XDE = np.hstack([XD, X8])

    est = [('ridge', 'Ridge Classifier (L2)'), ('rf', 'Random Forest (100 Trees)'),
           ('gbdt', 'Gradient Boosting (GBDT)'), ('svm', 'RBF Support Vector Machine')]
    spaces = [('8-D Leave-Fp-Out Pure', X8, 0), ('9-D Canonical Biophysical', X9, 0),
              ('Unsupervised PCA-9', XA, 9), ('1,140-D Full Feature Space', XA, 0)]
    P = {}
    for m, mn in est:
        for fn, X, pn in spaces:
            print('running', fn, mn, flush=True)
            P[(fn, mn)] = oof_matrix(X, y, m, pn)
    print('running ElasticNet 1140', flush=True)
    P[('1,140-D Full Feature Space', 'ElasticNet (L1+L2 Regularized)')] = oof_matrix(XA, y, 'enet')
    for nm, X in [('Demographics Alone (Age + Sex)', XD), ('Demographics + 8-D EEG', XDE)]:
        for m, mn in [('ridge', 'Ridge Classifier (L2)'), ('rf', 'Random Forest (100 Trees)')]:
            print('running', nm, mn, flush=True)
            P[(nm, mn)] = oof_matrix(X, y, m)

    # ---- participant-clustered bootstrap of the per-seed-mean AUC for every model -------------
    keys = list(P.keys())
    rng = np.random.default_rng(42)
    boot = np.zeros((N_BOOT, len(keys)))
    for b in range(N_BOOT):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(y): break
        for k, key in enumerate(keys):
            boot[b, k] = mean_auc(P[key], y, idx)
    kidx = {k: i for i, k in enumerate(keys)}

    # ---- Table 1 --------------------------------------------------------------------------------
    rows = []
    for key in keys:
        Pm = P[key]; aucs = [roc_auc_score(y, p) for p in Pm]
        bacc = np.mean([balanced_accuracy_score(y, (p >= .5).astype(int)) for p in Pm]) * 100
        prauc = np.mean([auc(*precision_recall_curve(y, p)[1::-1]) for p in Pm])
        lo, hi = np.percentile(boot[:, kidx[key]], [2.5, 97.5])
        dim = 10 if key[0].startswith('Demographics +') else 8 if key[0].startswith('8-D') else 9 if ('9-D' in key[0] or 'PCA' in key[0]) else 2 if key[0].startswith('Demographics Alone') else 10 if 'Demographics +' in key[0] else 1140
        rows.append({'Feature_Space': key[0], 'Model': key[1], 'Dimensionality': dim,
                     'Mean_AUC': np.mean(aucs), 'Std_AUC_across_seeds': np.std(aucs), 'Min_AUC': np.min(aucs),
                     'Max_AUC': np.max(aucs), 'CI95_Low_participant_bootstrap': lo, 'CI95_High_participant_bootstrap': hi,
                     'Balanced_Acc': bacc, 'PR_AUC': prauc})
    # random-9 baseline (20 draws; SD/range are across draws, not seeds)
    rr = np.random.default_rng(42); ra = []
    for _ in range(20):
        cols = rr.choice(1140, 9, replace=False)
        ra.append(mean_auc(oof_matrix(XA[:, cols], y, 'ridge'), y))
    rows.append({'Feature_Space': 'Random 9-Features Baseline', 'Model': 'Ridge Classifier (L2, 20 draws)', 'Dimensionality': 9,
                 'Mean_AUC': np.mean(ra), 'Std_AUC_across_seeds': np.std(ra), 'Min_AUC': np.min(ra), 'Max_AUC': np.max(ra),
                 'CI95_Low_participant_bootstrap': np.nan, 'CI95_High_participant_bootstrap': np.nan, 'Balanced_Acc': np.nan, 'PR_AUC': np.nan})
    pd.DataFrame(rows).to_csv(OUT / 'matched_model_benchmark_table_2.csv', index=False)

    # ---- paired participant-clustered bootstrap contrasts ---------------------------------------
    E1, E2 = 'Random Forest (100 Trees)', 'Ridge Classifier (L2)'
    contr = [('8-D RF minus 1,140-D ElasticNet', ('8-D Leave-Fp-Out Pure', E1), ('1,140-D Full Feature Space', 'ElasticNet (L1+L2 Regularized)'))]
    for m, mn in est:
        contr.append((f'Matched {mn.split(" (")[0]}: 8-D minus 1,140-D', ('8-D Leave-Fp-Out Pure', mn), ('1,140-D Full Feature Space', mn)))
    contr += [('8-D RF minus PCA-9 Ridge', ('8-D Leave-Fp-Out Pure', E1), ('Unsupervised PCA-9', E2)),
              ('Matched RF: 8-D minus PCA-9', ('8-D Leave-Fp-Out Pure', E1), ('Unsupervised PCA-9', E1)),
              ('RF: Age+Sex+8-D minus Age+Sex', ('Demographics + 8-D EEG', E1), ('Demographics Alone (Age + Sex)', E1)),
              ('RF: 8-D minus Age+Sex', ('8-D Leave-Fp-Out Pure', E1), ('Demographics Alone (Age + Sex)', E1)),
              ('RF: Age+Sex+8-D minus 8-D', ('Demographics + 8-D EEG', E1), ('8-D Leave-Fp-Out Pure', E1)),
              ('Ridge: Age+Sex+8-D minus Age+Sex', ('Demographics + 8-D EEG', E2), ('Demographics Alone (Age + Sex)', E2)),
              ('Ridge: 8-D minus Age+Sex', ('8-D Leave-Fp-Out Pure', E2), ('Demographics Alone (Age + Sex)', E2))]
    cr = []
    for name, a, b in contr:
        dd = boot[:, kidx[a]] - boot[:, kidx[b]]
        pt = mean_auc(P[a], y) - mean_auc(P[b], y)
        p = min(1.0, 2 * min((np.sum(dd <= 0) + 1) / (N_BOOT + 1), (np.sum(dd >= 0) + 1) / (N_BOOT + 1)))
        cr.append({'Comparison': name, 'Delta_AUC': pt, 'CI_95_Low': np.percentile(dd, 2.5), 'CI_95_High': np.percentile(dd, 97.5), 'Paired_p': p})
    cdf = pd.DataFrame(cr); cdf.to_csv(OUT / 'participant_clustered_bootstrap_tests.csv', index=False)
    print(cdf.to_string(index=False))

    # ---- label permutation, same statistic and pipeline ------------------------------------------
    def perm_stat(seed_i, m, X):
        r = np.random.default_rng(10_000 + seed_i); yp = r.permutation(y)
        return np.mean([roc_auc_score(yp, oof_one_seed(X, yp, m, s)) for s in SEEDS])
    perm_rows, null_store = [], {}
    for lab, m, key in [('8-D Pure RF', 'rf', ('8-D Leave-Fp-Out Pure', E1)), ('8-D Pure Ridge', 'ridge', ('8-D Leave-Fp-Out Pure', E2)),
                        ('8-D Pure RBF-SVM', 'svm', ('8-D Leave-Fp-Out Pure', 'RBF Support Vector Machine'))]:
        print('permutation', lab, flush=True)
        null = np.array(Parallel(n_jobs=-1)(delayed(perm_stat)(i, m, X8) for i in range(N_PERM)))
        obs = mean_auc(P[key], y); null_store[lab] = null
        perm_rows.append({'Model': lab, 'Observed_AUC': obs, 'Null_Mean': null.mean(), 'Null_SD': null.std(),
                          'Null_95th': np.percentile(null, 95), 'p_perm': (np.sum(null >= obs) + 1) / (N_PERM + 1)})
    pd.DataFrame(perm_rows).to_csv(OUT / 'diagnostic_permutation_tests.csv', index=False)
    print(pd.DataFrame(perm_rows).to_string(index=False))

    # ---- raw draws for figures -------------------------------------------------------------------
    np.savez_compressed(OUT / 'benchmark_raw_draws.npz', y=y, keys=np.array([f'{a}::{b}' for a, b in keys]), boot=boot,
                        **{f'oof::{a}::{b}': P[(a, b)] for a, b in keys},
                        **{f'null::{k}': v for k, v in null_store.items()})
    print('done')


if __name__ == '__main__':
    main()
