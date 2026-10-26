"""Prespecified APS training-size study; official test partition untouched."""
from pathlib import Path
import zipfile,csv
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    tr=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
    te=pd.read_csv(z.open('aps_failure_test_set.csv'),skiprows=20,na_values='na',low_memory=False)
y=(tr.pop('class')=='pos').to_numpy(dtype=int)
yt=(te.pop('class')=='pos').to_numpy(dtype=int)
assert len(tr)==60000 and y.sum()==1000 and len(te)==16000 and yt.sum()==375
rows=[]
for size in (3000,5000):
    for seed in (110,211,312):
        ix,_=train_test_split(np.arange(len(y)),train_size=size,stratify=y,random_state=seed)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        a,b=imp.fit_transform(tr.iloc[ix]),imp.transform(te)
        sc=MinMaxScaler(clip=True);a,b=sc.fit_transform(a),sc.transform(b)
        a=np.nan_to_num(a,nan=0,posinf=0,neginf=0)
        b=np.nan_to_num(b,nan=0,posinf=0,neginf=0)
        for label,model in [('Original',False),('Minority-aware',True)]:
            combined,local,ball=redesigned_score(a,b,y[ix],minority_split=model,return_components=True)
            for part,s in [('Combined',combined),('Ball only',ball)]:
                rows.append(dict(train_n=size,train_positive=int(y[ix].sum()),seed=seed,model=label+' '+part,auc=roc_auc_score(yt,s),ap=average_precision_score(yt,s),precision_at_375=float(yt[np.argsort(-s)[:375]].mean())))
        clf=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=seed,n_jobs=-1)
        clf.fit(a,y[ix]);s=clf.predict_proba(b)[:,1]
        rows.append(dict(train_n=size,train_positive=int(y[ix].sum()),seed=seed,model='Random forest',auc=roc_auc_score(yt,s),ap=average_precision_score(yt,s),precision_at_375=float(yt[np.argsort(-s)[:375]].mean())))
        print('done',size,seed,[(r['model'],round(r['ap'],3)) for r in rows if r['train_n']==size and r['seed']==seed],flush=True)
with open(HERE/'aps_training_size_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for (size,model),d in pd.DataFrame(rows).groupby(['train_n','model']):
    print(size,model,'AUC',round(d.auc.mean(),3),'AP',round(d.ap.mean(),3),'P375',round(d.precision_at_375.mean(),3),flush=True)
