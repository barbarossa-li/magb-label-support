"""Shrunk 5-fold-CV mixture weight on the 13 ODDS sources.

Compares: fixed 0.5/0.5, local-only, oracle alpha (upper bound, diagnostic only),
and the shrunk-CV alpha. Diagnostic purpose: can an honest train-only rule
approach the oracle on the sources where the ball component fails?
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import average_precision_score
from redesigned_score import redesigned_score

HERE = Path(__file__).resolve().parent
DATASETS = [('Thyroid', 'thyroid.mat'), ('Satimage-2', 'satimage-2.mat'),
            ('Arrhythmia', 'arrhythmia.mat'), ('Letter', 'letter.mat'),
            ('Mammography', 'mammography.mat'), ('Musk', 'musk.mat'),
            ('Optdigits', 'optdigits.mat'), ('Pendigits', 'pendigits.mat'),
            ('Pima', 'pima.mat'), ('Speech', 'speech.mat'),
            ('Vertebral', 'vertebral.mat'), ('Vowels', 'vowels.mat'), ('Wine', 'wine.mat')]
ALPHAS = [0.0, .25, .5, .75, 1.0]

rows = []
for name, file in DATASETS:
    data = loadmat(HERE.parent / 'odds_raw' / file)
    X = np.nan_to_num(np.asarray(data['X'], float), nan=0, posinf=0, neginf=0)
    y = np.asarray(data['y'], int).ravel()
    for seed, (tr, te) in enumerate(StratifiedShuffleSplit(n_splits=3, test_size=.3,
                                                           random_state=20260928).split(X, y)):
        if len(tr) > 1500:
            tr, _ = train_test_split(tr, train_size=1500, stratify=y[tr], random_state=1000 + seed)
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        a, b = imp.fit_transform(X[tr]), imp.transform(X[te])
        sc = MinMaxScaler()
        a, b = sc.fit_transform(a), np.clip(sc.transform(b), 0, 1)
        ytr, yte = y[tr], y[te]

        _, loc, ball = redesigned_score(a, b, ytr, return_components=True, minority_split=True)
        aps = {al: average_precision_score(yte, (1 - al) * loc + al * ball) for al in ALPHAS}
        oracle = max(aps.values())
        fixed = aps[.5]
        local = aps[0.]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260928)
        pooled = {al: [] for al in ALPHAS}
        for fix_ix, val_ix in cv.split(a, ytr):
            _, lf, bf = redesigned_score(a[fix_ix], a[val_ix], ytr[fix_ix],
                                         return_components=True, minority_split=True)
            for al in pooled:
                pooled[al].append(average_precision_score(ytr[val_ix], (1 - al) * lf + al * bf))
        best_raw = max(pooled, key=lambda al: float(np.mean(pooled[al])))
        alpha_star = .5 + .5 * (best_raw - .5)
        shrunk = average_precision_score(yte, (1 - alpha_star) * loc + alpha_star * ball)
        rows.append(dict(dataset=name, seed=seed, alpha_raw=best_raw, alpha_star=alpha_star,
                         local=local, fixed=fixed, shrunk_cv=shrunk, oracle=oracle))
    print(name, 'done', flush=True)

df = pd.DataFrame(rows)
agg = df.groupby('dataset').agg(alpha=('alpha_star', 'mean'), local=('local', 'mean'),
                                fixed=('fixed', 'mean'), shrunk=('shrunk_cv', 'mean'),
                                oracle=('oracle', 'mean')).round(4)
print(agg.to_string())
print('\noverall means: local %.4f  fixed %.4f  shrunk-CV %.4f  oracle %.4f'
      % (df.local.mean(), df.fixed.mean(), df.shrunk_cv.mean(), df.oracle.mean()))
df.to_csv(HERE / 'shrunk_cv_odds.csv', index=False)
