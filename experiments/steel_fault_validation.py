"""Independent held-out steel-fault-type task, Pastry versus other faults."""
from pathlib import Path
import zipfile
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'steel198.zip') as z:
    names=z.read('Faults27x7_var').decode().splitlines()
    data=pd.read_csv(z.open('Faults.NNA'),sep='\t',header=None)
assert data.shape==(1941,34) and len(names)==34
data.columns=names
y=data.Pastry.to_numpy(dtype=int)
assert data[names[27:]].sum(axis=1).eq(1).all()
x=data[names[:27]].to_numpy(float)
print('all',x.shape,'Pastry',y.sum(),flush=True)
rows=[]
splitter=StratifiedShuffleSplit(n_splits=5,test_size=.3,random_state=20260928)
for seed,(tr,te) in enumerate(splitter.split(x,y)):
    scale=MinMaxScaler(clip=True);a,b=scale.fit_transform(x[tr]),scale.transform(x[te])
    for name,flag,top in [('Original stop',False,None),('Minority-aware, global',True,None),('Minority-aware, top 3',True,3)]:
        combined,local,ball=redesigned_score(a,b,y[tr],minority_split=flag,top_balls=top,return_components=True)
        for component,pred in [('Combined',combined),('Ball only',ball)]:
            rows.append(dict(seed=seed,model=name,component=component,train_n=len(tr),train_positive=int(y[tr].sum()),test_n=len(te),test_positive=int(y[te].sum()),auc=roc_auc_score(y[te],pred),ap=average_precision_score(y[te],pred)))
    forest=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=seed,n_jobs=-1)
    forest.fit(a,y[tr]);p=forest.predict_proba(b)[:,1]
    rows.append(dict(seed=seed,model='Random forest',component='Combined',train_n=len(tr),train_positive=int(y[tr].sum()),test_n=len(te),test_positive=int(y[te].sum()),auc=roc_auc_score(y[te],p),ap=average_precision_score(y[te],p)))
    print('done seed',seed,flush=True)
out=pd.DataFrame(rows);out.to_csv(HERE/'steel_fault_results.csv',index=False)
print(out.groupby(['model','component'])[['ap','auc']].agg(['mean','std']).round(3).to_string(),flush=True)
