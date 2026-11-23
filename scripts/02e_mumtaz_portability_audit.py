#!/usr/bin/env python3
"""
scripts/02e_mumtaz_portability_audit.py
---------------------------------------
Recomputes, directly from the raw Mumtaz EDF files in data/raw/mumtaz_mdd/,
SHA-256 deduplication status and the delta/theta/alpha/beta/gamma magnitude-squared
coherence of Fp1-Fz (and neighbours) under the original linked-earlobe (LE) reference
and after re-referencing to common average (CAR).
Outputs primary deduplicated (N = 56: 29 MDD, 27 HC) effect sizes (MDD - HC),
Welch p-values, and the rank of Fp1-Fz among all 171 edges, alongside nominal
all-file (N = 58: 30 MDD, 28 HC) sensitivity columns.

Coherence: 2-s Hann epochs, 75% overlap, epochs with peak-to-peak > 200 uV on any
of the 19 channels rejected, cross-spectra averaged over retained epochs.
"""
import glob, hashlib, os, itertools
import numpy as np, pandas as pd
import mne
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "reports", "frozen_benchmark_results")
CH19 = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 12), 'beta': (12, 25), 'gamma': (30, 40)}
PAIRS = list(itertools.combinations(range(19), 2))


def epochs_fft(x, fs, win=2.0, overlap=0.75, thr=200e-6):
    n = int(win * fs); step = int(n * (1 - overlap))
    starts = range(0, x.shape[1] - n + 1, step)
    ep = np.stack([x[:, s:s + n] for s in starts])            # (E, C, n)
    keep = (np.ptp(ep, axis=2).max(axis=1) < thr)
    ep = ep[keep]
    ep = ep - ep.mean(axis=2, keepdims=True)
    X = np.fft.rfft(ep * np.hanning(n), axis=2)
    f = np.fft.rfftfreq(n, 1 / fs)
    return X, f, int(keep.sum()), len(keep)


def coh_all_pairs(X, f):
    Sxx = (np.abs(X) ** 2).mean(axis=0)                        # (C, F)
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        vals = []
        for i, j in PAIRS:
            Sxy = (X[:, i, m] * np.conj(X[:, j, m])).mean(axis=0)
            vals.append((np.abs(Sxy) ** 2 / (Sxx[i, m] * Sxx[j, m])).mean())
        out[b] = np.array(vals)
    return out


def main():
    edfs = sorted(glob.glob(os.path.join(BASE, 'data/raw/mumtaz_mdd/*.edf')))
    hashes = {}
    dup_files = set()
    dup_pairs = []
    for fp in edfs:
        h = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
        fn = os.path.basename(fp)
        if h in hashes:
            dup_files.add(fn)
            dup_pairs.append((fn, hashes[h], h[:16]))
        else:
            hashes[h] = fn
    print(f"Found {len(edfs)} EDF files; SHA-256 duplicates excluded from primary analysis: {dup_pairs}")

    rows = []
    for fp in edfs:
        name = os.path.basename(fp)
        is_dup = name in dup_files
        grp = 'HC' if name.startswith('H_') else 'MDD'
        raw = mne.io.read_raw_edf(fp, preload=True, verbose='ERROR')
        pick = [next(c for c in raw.ch_names if c.split()[1].split('-')[0] == ch) for ch in CH19]
        x = raw.get_data(picks=pick); fs = raw.info['sfreq']
        for ref in ('LE', 'CAR'):
            xr = x - x.mean(axis=0, keepdims=True) if ref == 'CAR' else x
            X, f, kept, tot = epochs_fft(xr, fs)
            coh = coh_all_pairs(X, f)
            for b in BANDS:
                for k, (i, j) in enumerate(PAIRS):
                    rows.append((name, grp, is_dup, ref, b, f"{CH19[i]}-{CH19[j]}", coh[b][k], kept, tot))
        print('processed', name, '(DUP)' if is_dup else '')
    df = pd.DataFrame(rows, columns=['file', 'group', 'is_duplicate_sha256', 'ref', 'band', 'edge', 'coh', 'kept_epochs', 'total_epochs'])
    df.to_csv(os.path.join(OUT, 'mumtaz_edge_coherence_long.csv'), index=False)

    df_dedup = df[~df['is_duplicate_sha256']].copy()

    def _summarize(sub_df):
        out_map = {}
        for (ref, band), g in sub_df.groupby(['ref', 'band']):
            tab = []
            for edge, ge in g.groupby('edge'):
                a = ge[ge.group == 'MDD'].coh.values; h = ge[ge.group == 'HC'].coh.values
                sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(h) - 1) * h.var(ddof=1)) / (len(a) + len(h) - 2))
                d = (a.mean() - h.mean()) / sp
                t, p = stats.ttest_ind(a, h, equal_var=False)
                tab.append((edge, d, p, len(a), len(h)))
            t = pd.DataFrame(tab, columns=['edge', 'd', 'p', 'n_mdd', 'n_hc']).sort_values('p').reset_index(drop=True)
            t['rank_by_p'] = t.index + 1
            for e in ('Fp1-Fz', 'Fp2-Fz', 'Fp1-Fp2', 'Fp1-F3'):
                r = t[t.edge == e].iloc[0]
                out_map[(ref, band, e)] = r
        return out_map

    dedup_map = _summarize(df_dedup)
    nom_map = _summarize(df)
    res = []
    for (ref, band, e), r in sorted(dedup_map.items()):
        rn = nom_map[(ref, band, e)]
        res.append({
            'ref': ref, 'band': band, 'edge': e,
            'n_mdd': int(r.n_mdd), 'n_hc': int(r.n_hc),
            'd_MDD_minus_HC': float(r.d), 'p': float(r.p), 'rank_of_171_by_p': int(r.rank_by_p),
            'd_nominal58': float(rn.d), 'p_nominal58': float(rn.p), 'rank_nominal58': int(rn.rank_by_p),
        })
    rdf = pd.DataFrame(res)
    rdf.to_csv(os.path.join(OUT, 'mumtaz_portability_audit.csv'), index=False)
    print(rdf[rdf.edge.isin(['Fp1-Fz'])].to_string(index=False))
    print(rdf[(rdf.band == 'delta')].to_string(index=False))
    q = df_dedup.drop_duplicates('file')[['group', 'kept_epochs', 'total_epochs']]
    print("Deduplicated epoch totals:")
    print(q.groupby('group').sum())


if __name__ == '__main__':
    main()
