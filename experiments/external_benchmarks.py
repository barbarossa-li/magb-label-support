"""Locked settings; new datasets not used in exploratory scale diagnosis."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score,average_precision_score
from heldout_experiments import gb_score
ROOT=Path(__file__).resolve().parent
METHODS=['GB-original','GB-scaled','Logistic regression','Random forest','LOF','Isolation Forest']

def dataset(task,seed):
    rng=np.random.default_rng(seed)
    if task.startswith('Digits'):
        digit=load_digits();X=digit.data.astype(float);y=(digit.target==int(task[-1])).astype(int)
    else:
        # A small, dense anomalous group adjacent to one of two normal modes.
        n1=rng.normal(0,.8,size=(600,10));n2=rng.normal(0,.8,size=(600,10))
        n1[:,:2]-=1.5;n2[:,:2]+=1.5
        anomalous=rng.normal(0,.25,size=(100,10));anomalous[:,:2]+=1.5
        X=np.vstack((n1,n2,anomalous));y=np.r_[np.zeros(1200,dtype=int),np.ones(100,dtype=int)]
    pos=rng.choice(np.flatnonzero(y),35,replace=False)
    neg=rng.choice(np.flatnonzero(y==0),100,replace=False)
    tr=np.r_[pos[:25],neg[:75]];te=np.r_[pos[25:],neg[75:]]
    rng.shuffle(tr);rng.shuffle(te)
    lo=X[tr].min(0);den=X[tr].max(0)-lo;den[den==0]=1
    return (X[tr]-lo)/den,(X[te]-lo)/den,y[tr],y[te]

rows=[]
for task in ['Digits 0','Digits 1','Synthetic local']:
    for seed in range(5):
        X,Y,y,z=dataset(task,seed)
        original,_=gb_score(X,Y,y,lam=.05,theta=.9,delta=.015)
        scaled,_=gb_score(X,Y,y,lam=.05,theta=.9,delta=.015,local_tau=.05)
        lr=LogisticRegression(max_iter=1000,random_state=seed).fit(X,y).predict_proba(Y)[:,1]
        rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(X,y).predict_proba(Y)[:,1]
        lof=-LocalOutlierFactor(n_neighbors=20,novelty=True).fit(X).score_samples(Y)
        iso=-IsolationForest(n_estimators=100,random_state=seed).fit(X).score_samples(Y)
        for method,v in zip(METHODS,[original,scaled,lr,rf,lof,iso]):
            rows.append(dict(task=task,seed=seed,method=method,auc=roc_auc_score(z,v),ap=average_precision_score(z,v),p_at_10=z[np.argsort(-v,kind='stable')[:10]].mean(),score_sd=np.std(v)))
    print(task,'done',flush=True)
with open(ROOT/'external_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,3,figsize=(10.5,3.4))
colors=['#204a87','#a16622','#6b8e23','#6b4ca0','#b44b3f','#508b9b']
for ax,task in zip(axs,['Digits 0','Digits 1','Synthetic local']):
    for j,method in enumerate(METHODS):
        values=[r['ap'] for r in rows if r['task']==task and r['method']==method]
        ax.scatter(np.full(5,j)+np.linspace(-.12,.12,5),values,color=colors[j],s=13)
        ax.plot(j,np.mean(values),'_',ms=15,mew=2.5,color=colors[j])
    ax.set_xticks(range(6),['Original','Scaled','Logistic','Forest','LOF','Isolation'],rotation=45,ha='right')
    ax.axhline(10/35,ls=':',lw=.7,color='gray');ax.set_ylim(0,1.03)
    ax.set_title(task);ax.set_ylabel('Held out average precision')
fig.tight_layout();fig.savefig(ROOT/'fig_external.pdf',bbox_inches='tight');plt.close(fig)
for task in ['Digits 0','Digits 1','Synthetic local']:
 print(task,[(m,round(np.mean([r['auc'] for r in rows if r['task']==task and r['method']==m]),3),round(np.mean([r['ap'] for r in rows if r['task']==task and r['method']==m]),3)) for m in METHODS])
