"""Training-partition-only feature and distance diagnostics for industrial tasks."""
from pathlib import Path
import zipfile
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split,StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
tasks=[]
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    d=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
y=(d.pop('class')=='pos').to_numpy(int)
idx,_=train_test_split(np.arange(len(y)),train_size=1500,stratify=y,random_state=110)
tasks.append(('APS',d.iloc[idx].to_numpy(float),y[idx]))
with zipfile.ZipFile(HERE.parent/'secom179.zip') as z:
    x=pd.read_csv(z.open('secom.data'),sep=r'\s+',header=None).to_numpy(float)
    lab=pd.read_csv(z.open('secom_labels.data'),sep=' ',quotechar='"',header=None,names=['class','timestamp'])
t=pd.to_datetime(lab.timestamp,format='%d/%m/%Y %H:%M:%S')
idx=np.argsort(t.to_numpy(),kind='stable')[:int(.7*len(t))]
tasks.append(('SECOM',x[idx],(lab['class'].to_numpy()[idx]==1).astype(int)))
with zipfile.ZipFile(HERE.parent/'steel198.zip') as z:
    d=pd.read_csv(z.open('Faults.NNA'),sep='\t',header=None)
x=d.iloc[:,:27].to_numpy(float);y=d.iloc[:,27].to_numpy(int)
idx,_=next(StratifiedShuffleSplit(n_splits=5,test_size=.3,random_state=20260928).split(x,y))
tasks.append(('Steel',x[idx],y[idx]))

rows=[];rng=np.random.default_rng(1909)
for name,raw,y in tasks:
    missing=~np.isfinite(raw)
    missing_per_case=missing.mean(1)
    missing_auc=roc_auc_score(y,missing_per_case) if np.std(missing_per_case)>0 else .5
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    x=MinMaxScaler(clip=True).fit_transform(imp.fit_transform(raw))
    x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
    sd=np.std(x,axis=0)
    variance=np.var(x,axis=0)
    nz=np.count_nonzero(variance)
    weight20=float(np.sort(variance)[-min(20,len(variance)):].sum()/max(variance.sum(),1e-15))
    sample=rng.integers(0,len(y),size=(50000,2))
    dist=np.linalg.norm(x[sample[:,0]]-x[sample[:,1]],axis=1)/np.sqrt(x.shape[1])
    dist=dist[dist>0]
    positives=x[y==1];negatives=x[y==0]
    pp=cdist(positives,positives)/np.sqrt(x.shape[1]);pp=pp[np.triu_indices(len(positives),1)]
    pn=cdist(positives,negatives)/np.sqrt(x.shape[1])
    nearest_positive=np.partition(cdist(positives,x)/np.sqrt(x.shape[1]),1,axis=1)[:,1]
    rows.append(dict(dataset=name,train_n=len(y),positive_n=int(y.sum()),features=x.shape[1],
                     missing_cell_fraction=float(missing.mean()),features_missing_gt_half=int((missing.mean(0)>.5).sum()),
                     missing_fraction_positive=float(missing_per_case[y==1].mean()),missing_fraction_negative=float(missing_per_case[y==0].mean()),
                     missing_only_train_auc=float(missing_auc),constant_features=int((sd<1e-12).sum()),
                     near_constant_features=int((sd<.01).sum()),variance_top20_share=weight20,
                     pair_distance_p05=float(np.quantile(dist,.05)),pair_distance_p50=float(np.quantile(dist,.5)),pair_distance_p95=float(np.quantile(dist,.95)),
                     positive_positive_median=float(np.median(pp)),positive_negative_median=float(np.median(pn)),
                     positive_distance_ratio=float(np.median(pp)/np.median(pn)),median_positive_nearest=float(np.median(nearest_positive))))
out=pd.DataFrame(rows);out.to_csv(HERE/'industrial_distance_audit.csv',index=False)
print(out.round(3).to_string(index=False),flush=True)
