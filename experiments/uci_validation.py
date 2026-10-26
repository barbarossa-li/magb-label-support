"""UCI evaluation with label mapping fixed before score inspection."""
import csv,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.neighbors import KNeighborsClassifier,LocalOutlierFactor
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from redesigned_score import redesigned_score
ROOT=Path(__file__).resolve().parent
RAW=(ROOT/'uci_raw') if (ROOT/'uci_raw').exists() else ROOT.parent/'uci_raw'
TASKS={
 'Cardio':(193,'NSP',lambda x:x==3,['CLASS']),
 'HCV':(571,'Category',lambda x:x.astype(str).str.startswith(('1=','2=','3=')),['ID']),
 'Glass':(42,'Type_of_glass',lambda x:x==7,['Id_number']),
 'Ionosphere':(52,'Class',lambda x:x=='b',[])
}
METHODS=['New GB','Random forest','Logistic','kNN-label','LOF','Isolation Forest']
records=[];curves={};manifest=[]
for name,(id,target,make_positive,excluded) in TASKS.items():
 raw=RAW/f'{id}.csv'; df=pd.read_csv(raw)
 y=np.asarray(make_positive(df[target]),dtype=int)
 X=df.drop(columns=[target]+excluded)
 if name=='HCV':X['Sex']=X['Sex'].map({'m':1,'f':0,'M':1,'F':0})
 X=X.apply(pd.to_numeric,errors='coerce')
 assert len(X)==len(y) and y.sum()>10 and (1-y).sum()>10
 manifest.append(dict(dataset=name,id=id,n=len(y),positive=int(y.sum()),features=X.shape[1],missing_cells=int(X.isna().sum().sum()),sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
 splitter=StratifiedShuffleSplit(n_splits=5,test_size=.3,random_state=20260928)
 for seed,(tr,te) in enumerate(splitter.split(X,y)):
  fit=SimpleImputer(strategy='median',keep_empty_features=True)
  xtr=fit.fit_transform(X.iloc[tr]); xte=fit.transform(X.iloc[te])
  scale=MinMaxScaler();xtr=scale.fit_transform(xtr);xte=scale.transform(xte)
  yy=y[tr];zz=y[te]
  start=time.perf_counter(); gb=redesigned_score(xtr,xte,yy);duration=time.perf_counter()-start
  rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(xtr,yy).predict_proba(xte)[:,1]
  logistic=LogisticRegression(max_iter=1000,random_state=seed).fit(xtr,yy).predict_proba(xte)[:,1]
  knn=KNeighborsClassifier(n_neighbors=15,weights='distance').fit(xtr,yy).predict_proba(xte)[:,1]
  lof=-LocalOutlierFactor(n_neighbors=20,novelty=True).fit(xtr).score_samples(xte)
  iso=-IsolationForest(n_estimators=100,random_state=seed).fit(xtr).score_samples(xte)
  for method,s in zip(METHODS,[gb,rf,logistic,knn,lof,iso]):
   k=int(zz.sum());order=np.argsort(-s,kind='stable')
   records.append(dict(dataset=name,seed=seed,method=method,n_train=len(tr),n_test=len(te),positive_test=k,prevalence=float(zz.mean()),auc=roc_auc_score(zz,s),ap=average_precision_score(zz,s),p_at_k=float(zz[order[:k]].mean()),gb_seconds=duration if method=='New GB' else ''))
   curves[name,seed,method]=(zz,s)
 print(name,'completed',flush=True)
with open(ROOT/'uci_manifest.csv','w',newline='') as f:
 w=csv.DictWriter(f,manifest[0]);w.writeheader();w.writerows(manifest)
with open(ROOT/'uci_results.csv','w',newline='') as f:
 w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
fig,axs=plt.subplots(1,4,figsize=(12.5,3.5))
colors=['#215a83','#6b4ca0','#6b8e23','#a16622','#b44b3f','#508b9b']
for ax,name in zip(axs,TASKS):
 for j,method in enumerate(METHODS):
  vals=[r['ap'] for r in records if r['dataset']==name and r['method']==method]
  ax.scatter(np.full(5,j)+np.linspace(-.11,.11,5),vals,s=13,color=colors[j]);ax.plot(j,np.mean(vals),'_',ms=14,mew=2.3,color=colors[j])
 ax.axhline(next(r['prevalence'] for r in records if r['dataset']==name),ls=':',color='gray',lw=.8)
 ax.set_xticks(range(6),['GB','Forest','Logit','kNN','LOF','IF'],rotation=45,ha='right');ax.set_ylim(0,1.03);ax.set_title(name);ax.set_ylabel('Held out AP')
fig.tight_layout();fig.savefig(ROOT/'fig_uci_ap.pdf',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,4,figsize=(12.5,3.0))
for ax,name in zip(axs,TASKS):
 for method,color in zip(METHODS[:4],colors[:4]):
  vals=[]
  for seed in range(5):
   yy,v=curves[name,seed,method];x,t,_=roc_curve(yy,v)
   grid=np.linspace(0,1,101);vals.append(np.interp(grid,x,t))
  ax.plot(grid,np.mean(vals,axis=0),label=method,color=color)
 ax.plot([0,1],[0,1],':',color='gray',lw=.7);ax.set_xlim(0,1);ax.set_ylim(0,1.03);ax.set_title(name);ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate')
fig.legend(axs[0].lines[:4],METHODS[:4],loc='lower center',ncol=4,bbox_to_anchor=(.5,-.04),frameon=False)
fig.tight_layout(rect=(0,.15,1,1));fig.savefig(ROOT/'fig_uci_roc.pdf',bbox_inches='tight');plt.close(fig)
for name in TASKS:
 print(name,[(m,round(np.mean([r['auc'] for r in records if r['dataset']==name and r['method']==m]),3),round(np.mean([r['ap'] for r in records if r['dataset']==name and r['method']==m]),3)) for m in METHODS])
