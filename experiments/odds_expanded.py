"""Expanded untouched-source evaluation of the minority-aware stopping rule.

Same protocol as odds_holdout.py (3 stratified splits, random_state=20260928,
training cap 1500, median imputation + min-max scaling fitted on train), applied
to eleven additional ODDS sources that were not used during method development.
Supervised and unsupervised comparators reuse the settings of
posthoc_boosting_baselines.py. Fit/score wall time is recorded per method.
"""
from pathlib import Path
import csv, time
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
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

def supervised_models(seed):
    return {
        'kNN-15': KNeighborsClassifier(n_neighbors=15, weights='distance'),
        'Logistic (balanced)': LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, solver='lbfgs'),
        'Forest': RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        'HistGB (balanced)': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=0),
    }

ROWS = []
for name, file in DATASETS:
    data = loadmat(HERE.parent / 'odds_raw' / file)
    X = np.asarray(data['X'], float)
    y = np.asarray(data['y'], int).ravel()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    splitter = StratifiedShuffleSplit(n_splits=3, test_size=.3, random_state=20260928)
    for seed, (tr, te) in enumerate(splitter.split(X, y)):
        # Training cap fixed before inspecting any dataset's results.
        if len(tr) > 1500:
            tr, _ = train_test_split(tr, train_size=1500, stratify=y[tr], random_state=1000 + seed)
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        a, b = imp.fit_transform(X[tr]), imp.transform(X[te])
        sc = MinMaxScaler()
        a, b = sc.fit_transform(a), sc.transform(b)
        b = np.clip(b, 0, 1)
        ytr, yte = y[tr], y[te]

        def record(method, s, t):
            ROWS.append(dict(dataset=name, seed=seed, train_n=len(tr), test_n=len(yte),
                             test_positive=int(yte.sum()), prevalence=float(yte.mean()),
                             method=method, auc=roc_auc_score(yte, s),
                             ap=average_precision_score(yte, s), seconds=round(t, 3)))

        for stop, flag in [('GB-original', False), ('MAGB-LS', True)]:
            t0 = time.perf_counter()
            score, local, ball = redesigned_score(a, b, ytr, return_components=True, minority_split=flag)
            t1 = time.perf_counter()
            record(f'{stop}', score, t1 - t0)
            if flag:
                record('MAGB-LS (local only)', local, 0.0)
                record('MAGB-LS (ball only)', ball, 0.0)

        for mname, clf in supervised_models(seed).items():
            t0 = time.perf_counter()
            clf.fit(a, ytr)
            s = clf.predict_proba(b)[:, 1]
            record(mname, s, time.perf_counter() - t0)

        t0 = time.perf_counter()
        lof = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(a)
        record('LOF', -lof.score_samples(b), time.perf_counter() - t0)
        t0 = time.perf_counter()
        iso = IsolationForest(random_state=0).fit(a)
        record('Isolation Forest', -iso.score_samples(b), time.perf_counter() - t0)
    print(name, 'done', flush=True)

with open(HERE / 'odds_expanded_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=ROWS[0]); w.writeheader(); w.writerows(ROWS)

import pandas as pd
df = pd.DataFrame(ROWS)
print(df.pivot_table(index='dataset', columns='method', values='ap', aggfunc='mean').round(3).to_string(), flush=True)
