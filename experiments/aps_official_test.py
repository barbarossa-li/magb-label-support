"""Official APS test set; sample only official training data, never test data."""
import csv
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    train=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
    test=pd.read_csv(z.open('aps_failure_test_set.csv'),skiprows=20,na_values='na',low_memory=False)
assert train.columns.equals(test.columns) and train.columns[0]=='class'
y=(train.pop('class')=='pos').to_numpy(dtype=int)
yt=(test.pop('class')=='pos').to_numpy(dtype=int)
assert len(train)==60000 and len(test)==16000 and y.sum()==1000
print('raw',train.shape,test.shape,'positives',y.sum(),yt.sum(),flush=True)
rows=[]; curves=[]
for seed in (110,211,312):
    selected,_=train_test_split(np.arange(len(y)),train_size=1500,stratify=y,random_state=seed)
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    a=imp.fit_transform(train.iloc[selected]);b=imp.transform(test)
    scale=MinMaxScaler(clip=True);a=scale.fit_transform(a);b=scale.transform(b)
    a=np.nan_to_num(a,nan=0,posinf=0,neginf=0);b=np.nan_to_num(b,nan=0,posinf=0,neginf=0)
    print('seed',seed,'train positives',y[selected].sum(),flush=True)
    for stop,flag in [('Original',False),('Minority-aware',True)]:
        score,local,ball=redesigned_score(a,b,y[selected],return_components=True,minority_split=flag)
        for component,pred in [('Combined',score),('Local only',local),('Ball only',ball)]:
            rows.append(dict(seed=seed,model=stop+' '+component,train_n=len(selected),train_positive=int(y[selected].sum()),test_n=len(yt),test_positive=int(yt.sum()),auc=roc_auc_score(yt,pred),ap=average_precision_score(yt,pred),precision_at_375=float(yt[np.argsort(-pred)[:int(yt.sum())]].mean())))
            if seed==110:curves.append((stop+' '+component,pred))
    for name,clf in [('kNN-15',KNeighborsClassifier(n_neighbors=15,weights='distance')),('Random forest',RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=seed,n_jobs=-1))]:
        clf.fit(a,y[selected]);pred=clf.predict_proba(b)[:,1]
        rows.append(dict(seed=seed,model=name,train_n=len(selected),train_positive=int(y[selected].sum()),test_n=len(yt),test_positive=int(yt.sum()),auc=roc_auc_score(yt,pred),ap=average_precision_score(yt,pred),precision_at_375=float(yt[np.argsort(-pred)[:int(yt.sum())]].mean())))
        if seed==110:curves.append((name,pred))
    print('done',seed,flush=True)
with open(HERE/'aps_official_test_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
for name in dict.fromkeys(r['model'] for r in rows):
    subset=[r for r in rows if r['model']==name]
    print(name,[(metric,round(float(np.mean([r[metric] for r in subset])),3)) for metric in ('auc','ap','precision_at_375')],flush=True)
np.savez_compressed(HERE/'aps_first_seed_scores.npz',y=yt,**{name.replace(' ','_').replace('-','_'):pred for name,pred in curves})
