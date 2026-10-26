"""Post hoc supervision-matched RF, logistic, kNN and HistGB comparisons.
Uses matched source splits and training-fitted preprocessing; no test-driven tuning.
APS forest uses the training draw seed; ODDS forest uses the split index.
"""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--task",choices=["APS","ODDS","all"],default="all")
args=parser.parse_args()

def make_models():
    models = {
        'kNN-15': KNeighborsClassifier(n_neighbors=15, weights='distance'),
        'Logistic (balanced)': LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, solver='lbfgs'),
        'Forest': RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=0, n_jobs=-1),
        'HistGB (balanced)': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=0),
    }
    return models

def fit_score(name, clf, x, y, xt, pos_weight=None):
    if name.startswith('XGBoost'):
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, learning_rate=0.1, eval_metric='logloss',
                            tree_method='hist', scale_pos_weight=pos_weight,
                            random_state=0, n_jobs=-1, verbosity=0)
    clf.fit(x, y)
    return clf.predict_proba(xt)[:, 1]

rows = []

# ---- APS official test partition (same as posthoc_supervised_baselines.py) ----
with zipfile.ZipFile(HERE.parent / 'aps421.zip') as z:
    train = pd.read_csv(z.open('aps_failure_training_set.csv'), skiprows=20, na_values='na', low_memory=False)
    test = pd.read_csv(z.open('aps_failure_test_set.csv'), skiprows=20, na_values='na', low_memory=False)
y = (train.pop('class') == 'pos').to_numpy(dtype=int)
yt = (test.pop('class') == 'pos').to_numpy(dtype=int)
assert len(train) == 60000 and len(test) == 16000 and y.sum() == 1000 and yt.sum() == 375

models = make_models()
for size in ((1500, 3000, 5000) if args.task in ("APS","all") else ()):
    for seed in (110, 211, 312):
        selected, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=seed)
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        x = imp.fit_transform(train.iloc[selected]); xt = imp.transform(test)
        sc = MinMaxScaler(clip=True); x = sc.fit_transform(x); xt = sc.transform(xt)
        x = np.nan_to_num(x, nan=0, posinf=0, neginf=0)
        xt = np.nan_to_num(xt, nan=0, posinf=0, neginf=0)
        pw = float((y[selected] == 0).sum() / max((y[selected] == 1).sum(), 1))
        for name, clf in models.items():
            if name == 'Forest': clf.set_params(random_state=seed)
            s = fit_score(name, clf, x, y[selected], xt, pos_weight=pw)
            rows.append(dict(task='APS', train_n=size, seed=seed, model=name,
                             auc=roc_auc_score(yt, s), ap=average_precision_score(yt, s),
                             precision_at_375=float(yt[np.argsort(-s)[:375]].mean())))
        pd.DataFrame(rows).to_csv(HERE / ('posthoc_boosting_baselines_'+args.task+'.csv'), index=False)
        print('APS done', size, seed, flush=True)

# ---- ODDS Thyroid / Satimage-2 (same as odds_holdout.py) ----
for name_, file in ([('Thyroid', 'thyroid.mat'), ('Satimage-2', 'satimage2.mat')] if args.task in ('ODDS','all') else []):
    data = loadmat(HERE.parent / 'odds_raw' / file)
    X = np.asarray(data['X'], float)
    yd = np.asarray(data['y'], int).ravel()
    splitter = StratifiedShuffleSplit(n_splits=3, test_size=.3, random_state=20260928)
    for seed, (tr, te) in enumerate(splitter.split(X, yd)):
        if len(tr) > 1500:
            tr, _ = train_test_split(tr, train_size=1500, stratify=yd[tr], random_state=1000 + seed)
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        a, b = imp.fit_transform(X[tr]), imp.transform(X[te])
        sc = MinMaxScaler()
        a, b = sc.fit_transform(a), sc.transform(b)
        pw = float((yd[tr] == 0).sum() / max((yd[tr] == 1).sum(), 1))
        for name, clf in models.items():
            if name == 'Forest': clf.set_params(random_state=seed)
            s = fit_score(name, clf, a, yd[tr], b, pos_weight=pw)
            rows.append(dict(task=name_, train_n=len(tr), seed=seed, model=name,
                             auc=roc_auc_score(yd[te], s), ap=average_precision_score(yd[te], s),
                             precision_at_375=np.nan))
        print(name_, seed, 'done', flush=True)

df = pd.DataFrame(rows)
df.to_csv(HERE / ('posthoc_boosting_baselines_'+args.task+'.csv'), index=False)
print(df.groupby(['task', 'train_n', 'model'])[['auc', 'ap']].agg(['mean', 'std']).round(4).to_string(), flush=True)
