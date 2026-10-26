"""Candidate scoring improvements, developed on the four UCI dev sources only.

Variants (all prespecified, no test-set contact):
  A rank-average: mean of rank-normalized local and ball components
  B per-instance confidence weighting: ball weight tracks kernel concentration
  C top-5 ball trimming: keep only the 5 largest kernel weights per test point
  D shrunk 5-fold-CV mixture weight, shrunk halfway toward 0.5
Baseline: fixed 0.5/0.5 value mixture (current MAGB-LS).
Protocol: identical to minority_split_dev.py (5 splits, seed 20260928).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import average_precision_score
from redesigned_score import redesigned_score

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'uci_raw'
TASKS = {'Cardio': (193, 'NSP', lambda x: x == 3, ['CLASS']),
         'HCV': (571, 'Category', lambda x: x.astype(str).str.startswith(('1=', '2=', '3=')), ['ID']),
         'Glass': (42, 'Type_of_glass', lambda x: x == 7, ['Id_number']),
         'Ionosphere': (52, 'Class', lambda x: x == 'b', [])}

def ranks(v):
    """Average-case rank normalization to [0,1]."""
    order = np.argsort(v, kind='stable')
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    return (r - 1) / max(len(v) - 1, 1)

def components(a, b, ytr):
    return redesigned_score(a, b, ytr, return_components=True, minority_split=True)

def ball_confidence(a, b, ytr):
    """Return local, ball, and per-test-point ball confidence in [0,1].

    Confidence = normalized effective support of the kernel weights
    (1 / sum p_i^2, scaled by the number of balls), refined by proximity:
    a test point whose kernel mass concentrates on few nearby balls earns
    high ball confidence; a diffuse far-away point earns low confidence.
    """
    from scipy.spatial.distance import cdist
    n, m = a.shape
    score = redesigned_score(a, b, ytr, return_components=True, minority_split=True,
                             return_diagnostics=False)
    # Re-derive kernel weights (same recipe as redesigned_score internals)
    dist_train = cdist(a, a, metric='cityblock') / m
    dc = max(np.quantile(dist_train[np.triu_indices(n, 1)], .015), 1e-9)
    rho = np.exp(-np.square(dist_train / dc)).sum(1)
    stack = [np.arange(n)]
    balls = []
    while stack:
        ix = stack.pop()
        counts = np.bincount(ytr[ix], minlength=2)
        if (counts.max() / len(ix) >= .9 and counts.min() <= 5) or len(ix) < 10:
            balls.append(ix)
            continue
        c = ix[np.argmax(rho[ix])]
        dd = dist_train[ix, c]
        left, right = ix[dd <= dd.mean()], ix[dd > dd.mean()]
        if min(len(left), len(right)) < 5:
            balls.append(ix)
        else:
            stack.extend((left, right))
    centers = np.array([ix[np.argmax(rho[ix])] for ix in balls])
    base = np.array([(ytr[ix].sum() + 1) / (len(ix) + 2) for ix in balls])
    floor = max(float(np.median((cdist(a, a) / np.sqrt(m)).min(1))), 1e-8)
    radius = np.array([max(float(np.sqrt(np.mean(np.square(cdist(a[ix], a[c][None], metric='euclidean') / np.sqrt(m))))), floor)
                       for ix, c in zip(balls, centers)])
    db = cdist(b, a[centers]) / np.sqrt(m)
    kernel = np.exp(-.5 * np.square(db / radius[None, :]))
    den = np.maximum(kernel.sum(1), 1e-12)
    p = kernel / den[:, None]
    eff = 1 / np.maximum(np.square(p).sum(1), 1e-12)          # effective #balls
    conf = 1 - np.log1p(eff - 1) / np.log1p(len(balls) - 1)   # 1=concentrated, 0=diffuse
    return score[1], score[2], np.clip(conf, 0, 1)

rows = []
for name, (did, target, positive, drop) in TASKS.items():
    d = pd.read_csv(RAW / f'{did}.csv')
    y = np.asarray(positive(d[target]), dtype=int)
    X = d.drop(columns=[target] + drop)
    if name == 'HCV':
        X['Sex'] = X['Sex'].map({'m': 1, 'f': 0, 'M': 1, 'F': 0})
    X = X.apply(pd.to_numeric, errors='coerce')
    for seed, (tr, te) in enumerate(StratifiedShuffleSplit(n_splits=5, test_size=.3,
                                                           random_state=20260928).split(X, y)):
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        a, b = imp.fit_transform(X.iloc[tr]), imp.transform(X.iloc[te])
        sc = MinMaxScaler()
        a, b = sc.fit_transform(a), sc.transform(b)
        ytr, yte = y[tr], y[te]

        _, loc, ball = components(a, b, ytr)
        variants = {
            'baseline 0.5/0.5': .5 * loc + .5 * ball,
            'A rank-average': .5 * ranks(loc) + .5 * ranks(ball),
        }
        s5, l5, b5 = redesigned_score(a, b, ytr, return_components=True,
                                      minority_split=True, top_balls=5)
        variants['C top-5 balls'] = s5

        loc2, ball2, conf = ball_confidence(a, b, ytr)
        variants['B confidence'] = (1 - conf) * loc2 + conf * ball2

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260928)
        pooled = {al: [] for al in [.0, .25, .5, .75, 1.0]}
        for fit_ix, val_ix in cv.split(a, ytr):
            _, lf, bf = components(a[fit_ix], a[val_ix], ytr[fit_ix])
            for al in pooled:
                pooled[al].append(average_precision_score(ytr[val_ix], (1 - al) * lf + al * bf))
        best_raw = max(pooled, key=lambda al: float(np.mean(pooled[al])))
        alpha_star = .5 + .5 * (best_raw - .5)
        variants['D shrunk-CV'] = (1 - alpha_star) * loc + alpha_star * ball

        for vname, s in variants.items():
            rows.append(dict(dataset=name, seed=seed, variant=vname,
                             ap=average_precision_score(yte, s)))
    print(name, 'done', flush=True)

df = pd.DataFrame(rows)
print(df.pivot_table(index='dataset', columns='variant', values='ap', aggfunc='mean').round(4).to_string())
print('\nmean over datasets:')
print(df.groupby('variant').ap.mean().round(4).sort_values(ascending=False).to_string())
df.to_csv(ROOT / 'score_variants_dev.csv', index=False)
