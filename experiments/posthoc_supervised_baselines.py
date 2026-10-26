"""Post hoc supervision-matched APS baselines on the previously reused official test set."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    train=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
    test=pd.read_csv(z.open('aps_failure_test_set.csv'),skiprows=20,na_values='na',low_memory=False)
y=(train.pop('class')=='pos').to_numpy(dtype=int)
yt=(test.pop('class')=='pos').to_numpy(dtype=int)
assert len(train)==60000 and len(test)==16000 and y.sum()==1000 and yt.sum()==375
rows=[]
for size in (1500,3000,5000):
    for seed in (110,211,312):
        selected,_=train_test_split(np.arange(len(y)),train_size=size,stratify=y,random_state=seed)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        x=imp.fit_transform(train.iloc[selected]); xt=imp.transform(test)
        sc=MinMaxScaler(clip=True);x=sc.fit_transform(x);xt=sc.transform(xt)
        x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
        xt=np.nan_to_num(xt,nan=0,posinf=0,neginf=0)
        for name,clf in [('Logistic (balanced)',LogisticRegression(C=1.0,class_weight='balanced',max_iter=2000,solver='lbfgs')),
                         ('kNN-15',KNeighborsClassifier(n_neighbors=15,weights='distance'))]:
            clf.fit(x,y[selected]);s=clf.predict_proba(xt)[:,1]
            rows.append(dict(train_n=size,seed=seed,model=name,auc=roc_auc_score(yt,s),ap=average_precision_score(yt,s),precision_at_375=float(yt[np.argsort(-s)[:375]].mean())))
        print('done',size,seed,flush=True)
df=pd.DataFrame(rows);df.to_csv(HERE/'posthoc_supervised_baselines.csv',index=False)
print(df.groupby(['train_n','model'])[['auc','ap','precision_at_375']].agg(['mean','std']).round(4).to_string(),flush=True)
