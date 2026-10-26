"""Source-held-out temporal SECOM validation of frozen top-three ball kernel."""
from pathlib import Path
import zipfile,csv
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'secom179.zip') as z:
    x=pd.read_csv(z.open('secom.data'),sep=r'\s+',header=None,na_values='NaN').to_numpy(float)
    lab=pd.read_csv(z.open('secom_labels.data'),sep=' ',header=None,quotechar='"',names=['class','timestamp'])
assert len(lab)==len(x)==1567 and x.shape[1]==590
assert lab['class'].value_counts().to_dict()=={-1:1463,1:104}
time=pd.to_datetime(lab.timestamp,format='%d/%m/%Y %H:%M:%S')
order=np.argsort(time.to_numpy(),kind='stable')
split=int(.7*len(order))
tr,te=order[:split],order[split:]
y=(lab['class'].to_numpy()==1).astype(int)
imp=SimpleImputer(strategy='median',keep_empty_features=True)
a,b=imp.fit_transform(x[tr]),imp.transform(x[te])
sc=MinMaxScaler(clip=True);a,b=sc.fit_transform(a),sc.transform(b)
a=np.nan_to_num(a,nan=0,posinf=0,neginf=0);b=np.nan_to_num(b,nan=0,posinf=0,neginf=0)
print('temporal split',len(tr),len(te),'positives',int(y[tr].sum()),int(y[te].sum()),flush=True)
rows=[];scores=[]
for name,flag,top in [('Original stop',False,None),('Minority-aware, global',True,None),('Minority-aware, top 3',True,3)]:
    score,local,ball,diag=redesigned_score(a,b,y[tr],minority_split=flag,top_balls=top,return_diagnostics=True)
    for component,pred in [('Combined',score),('Ball only',ball)]:
        rows.append(dict(model=name,component=component,train_n=len(tr),train_positive=int(y[tr].sum()),test_n=len(te),test_positive=int(y[te].sum()),auc=roc_auc_score(y[te],pred),ap=average_precision_score(y[te],pred),p_at_26=float(y[te][np.argsort(-pred)[:int(y[te].sum())]].mean()),balls=diag['ball_count'],effective_balls=diag['effective_balls_median']))
        scores.append((name+' '+component,pred))
    print(name,diag['ball_count'],round(diag['effective_balls_median'],2),flush=True)
for name,clf in [('kNN-15',KNeighborsClassifier(n_neighbors=15,weights='distance')),('Random forest',RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=110,n_jobs=-1))]:
    clf.fit(a,y[tr]);pred=clf.predict_proba(b)[:,1]
    rows.append(dict(model=name,component='Combined',train_n=len(tr),train_positive=int(y[tr].sum()),test_n=len(te),test_positive=int(y[te].sum()),auc=roc_auc_score(y[te],pred),ap=average_precision_score(y[te],pred),p_at_26=float(y[te][np.argsort(-pred)[:int(y[te].sum())]].mean()),balls='',effective_balls=''))
    scores.append((name,pred))
with open(HERE/'secom_temporal_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
np.savez_compressed(HERE/'secom_temporal_scores.npz',y=y[te],**{name.replace(' ','_').replace(',','').replace('-','_'):pred for name,pred in scores})
for r in rows:print(r['model'],r['component'],'AUC',round(r['auc'],3),'AP',round(r['ap'],3),'P26',round(r['p_at_26'],3),flush=True)
