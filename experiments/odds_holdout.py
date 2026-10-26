"""Prespecified untouched-source evaluation of the minority-aware stopping rule."""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
ROWS=[]
for name,file in [('Thyroid','thyroid.mat'),('Satimage-2','satimage2.mat')]:
    data=loadmat(HERE.parent/'odds_raw'/file)
    X=np.asarray(data['X'],float)
    y=np.asarray(data['y'],int).ravel()
    splitter=StratifiedShuffleSplit(n_splits=3,test_size=.3,random_state=20260928)
    for seed,(tr,te) in enumerate(splitter.split(X,y)):
        # Training cap was fixed before inspecting either dataset's results.
        if len(tr)>1500:
            tr,_=train_test_split(tr,train_size=1500,stratify=y[tr],random_state=1000+seed)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        a,b=imp.fit_transform(X[tr]),imp.transform(X[te])
        scale=MinMaxScaler()
        a,b=scale.fit_transform(a),scale.transform(b)
        for stop,flag in [('Original',False),('Minority-aware',True)]:
            score,local,ball=redesigned_score(a,b,y[tr],return_components=True,minority_split=flag)
            for comp,s in [('Combined',score),('Local only',local),('Ball only',ball)]:
                ROWS.append(dict(dataset=name,seed=seed,train_n=len(tr),train_positive=int(y[tr].sum()),test_n=len(te),test_positive=int(y[te].sum()),stop=stop,component=comp,auc=roc_auc_score(y[te],s),ap=average_precision_score(y[te],s)))
        print(name,seed,'done',flush=True)
with open(HERE/'odds_holdout_results.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=ROWS[0]);writer.writeheader();writer.writerows(ROWS)
for dataset in ('Thyroid','Satimage-2'):
    for stop in ('Original','Minority-aware'):
        print(dataset,stop,[(c,round(np.mean([r['ap'] for r in ROWS if r['dataset']==dataset and r['stop']==stop and r['component']==c]),3)) for c in ('Combined','Local only','Ball only')],flush=True)
