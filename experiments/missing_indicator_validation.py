"""Fixed missingness-indicator candidate on APS, SECOM and unseen cervical biopsy labels."""
from pathlib import Path
import zipfile
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent

def prep(raw_tr,raw_te,indicators):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    x,z=imp.fit_transform(raw_tr),imp.transform(raw_te)
    sc=MinMaxScaler(clip=True);x,z=sc.fit_transform(x),sc.transform(z)
    if indicators:
        columns=np.mean(~np.isfinite(raw_tr),axis=0)>=.05
        x=np.column_stack([x,(~np.isfinite(raw_tr[:,columns])).astype(float)])
        z=np.column_stack([z,(~np.isfinite(raw_te[:,columns])).astype(float)])
    return np.nan_to_num(x,nan=0,posinf=0,neginf=0),np.nan_to_num(z,nan=0,posinf=0,neginf=0),int(x.shape[1]-raw_tr.shape[1])

def task(name,raw,y,splits):
    rows=[]
    for seed,(tr,te) in enumerate(splits):
        for variant,flag in [('Median only',False),('Median + missing flags',True)]:
            x,z,nflags=prep(raw[tr],raw[te],flag)
            combined,local,ball=redesigned_score(x,z,y[tr],minority_split=True,return_components=True)
            for component,s in [('Combined',combined),('Ball only',ball)]:
                rows.append(dict(dataset=name,seed=seed,variant=variant,model='GB '+component,train_n=len(tr),test_n=len(te),train_positive=int(y[tr].sum()),test_positive=int(y[te].sum()),flags=nflags,auc=roc_auc_score(y[te],s),ap=average_precision_score(y[te],s)))
            forest=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=110+seed,n_jobs=-1)
            forest.fit(x,y[tr]);s=forest.predict_proba(z)[:,1]
            rows.append(dict(dataset=name,seed=seed,variant=variant,model='Random forest',train_n=len(tr),test_n=len(te),train_positive=int(y[tr].sum()),test_positive=int(y[te].sum()),flags=nflags,auc=roc_auc_score(y[te],s),ap=average_precision_score(y[te],s)))
        print(name,'done',seed,flush=True)
    return rows

all_rows=[]
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    d=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
    t=pd.read_csv(z.open('aps_failure_test_set.csv'),skiprows=20,na_values='na',low_memory=False)
ya=(d.pop('class')=='pos').to_numpy(int);yt=(t.pop('class')=='pos').to_numpy(int)
raw=d.to_numpy(float);test=t.to_numpy(float)
ix,_=train_test_split(np.arange(len(ya)),train_size=1500,stratify=ya,random_state=110)
joined=np.vstack((raw[ix],test)); yy=np.r_[ya[ix],yt]; split=[(np.arange(len(ix)),np.arange(len(ix),len(yy)))]
all_rows+=task('APS exploratory',joined,yy,split)
with zipfile.ZipFile(HERE.parent/'secom179.zip') as z:
    raw=pd.read_csv(z.open('secom.data'),sep=r'\s+',header=None).to_numpy(float)
    lab=pd.read_csv(z.open('secom_labels.data'),sep=' ',quotechar='"',header=None,names=['class','timestamp'])
time=pd.to_datetime(lab.timestamp,format='%d/%m/%Y %H:%M:%S')
idx=np.argsort(time.to_numpy(),kind='stable');cut=int(.7*len(idx))
all_rows+=task('SECOM exploratory',raw,(lab['class'].to_numpy()==1).astype(int),[(idx[:cut],idx[cut:])])
with zipfile.ZipFile(HERE.parent/'cervical383.zip') as z:
    data=pd.read_csv(z.open('risk_factors_cervical_cancer.csv'),na_values='?')
# Drop all concurrent screening outcomes, and diagnostic history columns to avoid label leakage.
exclude=['Hinselmann','Schiller','Citology','Biopsy','Dx:Cancer','Dx:CIN','Dx:HPV','Dx']
yc=data.Biopsy.to_numpy(int)
raw=data.drop(columns=exclude).apply(pd.to_numeric,errors='coerce').to_numpy(float)
assert len(yc)==858 and yc.sum()==55 and raw.shape[1]==28
splits=StratifiedShuffleSplit(n_splits=5,test_size=.3,random_state=20260928).split(raw,yc)
all_rows+=task('Cervical biopsy held out',raw,yc,splits)
out=pd.DataFrame(all_rows);out.to_csv(HERE/'missing_indicator_results.csv',index=False)
print(out.groupby(['dataset','variant','model'])[['ap','auc','flags']].agg(['mean','std']).round(3).to_string(),flush=True)
