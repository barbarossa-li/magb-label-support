"""Validation-selected mixture weight for the MAGB-LS score.

For each test split, the mixing weight alpha between the local and ball
components is chosen by 3-fold cross-validation on the training partition only
(no test information). The fixed alpha=0.5 baseline is reported alongside.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from redesigned_score import redesigned_score

HERE = Path(__file__).resolve().parent
DATASETS = [
    ('Thyroid', 'thyroid.mat'), ('Satimage-2', 'satimage-2.mat'),
    ('Arrhythmia', 'arrhythmia.mat'), ('Letter', 'letter.mat'),
    ('Mammography', 'mammography.mat'), ('Musk', 'musk.mat'),
    ('Optdigits', 'optdigits.mat'), ('Pendigits', 'pendigits.mat'),
    ('Pima', 'pima.mat'), ('Speech', 'speech.mat'),
    ('Vertebral', 'vertebral.mat'), ('Vowels', 'vowels.mat'),
    ('Wine', 'wine.mat'),
]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]

def prep(X, y, tr, te):
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    a, b = imp.fit_transform(X[tr]), imp.transform(X[te])
    sc = MinMaxScaler()
    a, b = sc.fit_transform(a), sc.transform(b)
    return a, np.clip(b, 0, 1)

ROWS = []
for name, file in DATASETS:
    data = loadmat(HERE.parent / 'odds_raw' / file)
    X = np.nan_to_num(np.asarray(data['X'], float), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(data['y'], int).ravel()
    splitter = StratifiedShuffleSplit(n_splits=3, test_size=.3, random_state=20260928)
    for seed, (tr, te) in enumerate(splitter.split(X, y)):
        if len(tr) > 1500:
            tr, _ = train_test_split(tr, train_size=1500, stratify=y[tr], random_state=1000 + seed)
        a, b = prep(X, y, tr, te)
        ytr, yte = y[tr], y[te]

        # Inner 3-fold CV on the training partition to select alpha.
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260928)
        ap_by_alpha = {al: [] for al in ALPHAS}
        for fit_ix, val_ix in cv.split(a, ytr):
            s, loc, bal = redesigned_score(a[fit_ix], a[val_ix], ytr[fit_ix],
                                           return_components=True, minority_split=True)
            for al in ALPHAS:
                ap_by_alpha[al].append(average_precision_score(ytr[val_ix], (1 - al) * loc + al * bal))
        best = max(ALPHAS, key=lambda al: float(np.mean(ap_by_alpha[al])))

        score, loc, bal = redesigned_score(a, b, ytr, return_components=True, minority_split=True)
        fixed = average_precision_score(yte, score)
        adaptive_s = (1 - best) * loc + best * bal
        adaptive = average_precision_score(yte, adaptive_s)
        ROWS.append(dict(dataset=name, seed=seed, alpha_selected=best,
                         cv_ap_fixed=round(float(np.mean(ap_by_alpha[0.5])), 4),
                         ap_fixed=round(fixed, 4), ap_adaptive=round(adaptive, 4),
                         auc_adaptive=round(roc_auc_score(yte, adaptive_s), 4)))
    print(name, 'done', flush=True)

with open(HERE / 'odds_adaptive_weight_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=ROWS[0]); w.writeheader(); w.writerows(ROWS)

import pandas as pd
df = pd.DataFrame(ROWS)
print(df.groupby('dataset').agg(alpha=('alpha_selected', 'mean'),
                                fixed=('ap_fixed', 'mean'),
                                adaptive=('ap_adaptive', 'mean')).round(3).to_string(), flush=True)
print('overall: fixed', round(df.ap_fixed.mean(), 4), 'adaptive', round(df.ap_adaptive.mean(), 4), flush=True)
