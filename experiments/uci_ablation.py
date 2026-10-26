"""Matched ablation of the frozen combined score on the same UCI splits."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score,average_precision_score
from redesigned_score import redesigned_score
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'uci_raw' if (ROOT/'uci_raw').exists() else ROOT.parent/'uci_raw'
TASKS={
 'Cardio':(193,'NSP',lambda x:x==3,['CLASS']),
 'HCV':(571,'Category',lambda x:x.astype(str).str.startswith(('1=','2=','3=')),['ID']),
 'Glass':(42,'Type_of_glass',lambda x:x==7,['Id_number']),
 'Ionosphere':(52,'Class',lambda x:x=='b',[])
}
rows=[]
for name,(id,target,label,drop) in TASKS.items():
 d=pd.read_csv(RAW/f'{id}.csv');y=np.asarray(label(d[target]),dtype=int);X=d.drop(columns=[target]+drop)
 if name=='HCV':X['Sex']=X['Sex'].map({'m':1,'f':0,'M':1,'F':0})
 X=X.apply(pd.to_numeric,errors='coerce')
 for seed,(tr,te) in enumerate(StratifiedShuffleSplit(n_splits=5,test_size=.3,random_state=20260928).split(X,y)):
  imp=SimpleImputer(strategy='median',keep_empty_features=True)
  a,b=imp.fit_transform(X.iloc[tr]),imp.transform(X.iloc[te])
  scaler=MinMaxScaler();a,b=scaler.fit_transform(a),scaler.transform(b)
  combined,local,ball=redesigned_score(a,b,y[tr],return_components=True)
  assert np.allclose(combined,.5*(local+ball))
  for method,v in [('Combined',combined),('Local only',local),('Ball only',ball)]:
   rows.append(dict(dataset=name,seed=seed,method=method,auc=roc_auc_score(y[te],v),ap=average_precision_score(y[te],v)))
 print(name,'completed',flush=True)
with open(ROOT/'uci_ablation_results.csv','w',newline='') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for name in TASKS:
 print(name,[(method,round(np.mean([r['ap'] for r in rows if r['dataset']==name and r['method']==method]),3)) for method in ['Combined','Local only','Ball only']])
