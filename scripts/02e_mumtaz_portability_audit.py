#!/usr/bin/env python3
"""
scripts/02e_mumtaz_portability_audit.py
---------------------------------------
Recomputes, directly from the raw Mumtaz EDF files (30 MDD, 28 HC, eyes-closed),
the delta-band magnitude-squared coherence of Fp1-Fz (and neighbours) under the
original linked-earlobe (LE) reference and after re-referencing to common average
(CAR). Outputs effect sizes (MDD - HC), Welch p-values, and the rank of Fp1-Fz
among all 171 edges. This replaces previously hard-coded values.

Coherence: 2-s Hann epochs, 75% overlap, epochs with peak-to-peak > 200 uV on any
of the 19 channels rejected, cross-spectra averaged over retained epochs.
"""
import glob, os, itertools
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
    rows = []
    for fp in sorted(glob.glob(os.path.join(BASE, 'data/raw/mumtaz_mdd/*.edf'))):
        name = os.path.basename(fp)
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
                    rows.append((name, grp, ref, b, f"{CH19[i]}-{CH19[j]}", coh[b][k], kept, tot))
        print('processed', name)
    df = pd.DataFrame(rows, columns=['file', 'group', 'ref', 'band', 'edge', 'coh', 'kept_epochs', 'total_epochs'])
    df.to_csv(os.path.join(OUT, 'mumtaz_edge_coherence_long.csv'), index=False)

    res = []
    for (ref, band), g in df.groupby(['ref', 'band']):
        tab = []
        for edge, ge in g.groupby('edge'):
            a = ge[ge.group == 'MDD'].coh.values; h = ge[ge.group == 'HC'].coh.values
            sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(h) - 1) * h.var(ddof=1)) / (len(a) + len(h) - 2))
            d = (a.mean() - h.mean()) / sp
            t, p = stats.ttest_ind(a, h, equal_var=False)
            tab.append((edge, d, p))
        t = pd.DataFrame(tab, columns=['edge', 'd', 'p']).sort_values('p').reset_index(drop=True)
        t['rank_by_p'] = t.index + 1
        for e in ('Fp1-Fz', 'Fp2-Fz', 'Fp1-Fp2', 'Fp1-F3'):
            r = t[t.edge == e].iloc[0]
            res.append({'ref': ref, 'band': band, 'edge': e, 'd_MDD_minus_HC': r.d, 'p': r.p, 'rank_of_171_by_p': int(r.rank_by_p)})
    rdf = pd.DataFrame(res)
    rdf.to_csv(os.path.join(OUT, 'mumtaz_portability_audit.csv'), index=False)
    print(rdf[rdf.edge.isin(['Fp1-Fz'])].to_string(index=False))
    print(rdf[(rdf.band == 'delta')].to_string(index=False))
    q = df.drop_duplicates('file')[['group', 'kept_epochs', 'total_epochs']]
    print(q.groupby('group').sum())


if __name__ == '__main__':
    main()
