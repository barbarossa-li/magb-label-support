"""Run exactly once after fixing redesigned_score.py; no test-set tuning."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits,make_circles,make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from heldout_experiments import gb_score
from redesigned_score import redesigned_score
ROOT=Path(__file__).resolve().parent
TASKS=['Digits 2','Digits 3','Circles','Moons']
METHODS=['Redesigned GB','Original GB','Scaled GB','Logistic','Forest','LOF','Isolation']
def data(task,seed):
    rng=np.random.default_rng(seed+10200)
    if task.startswith('Digits'):
        d=load_digits();X=d.data.astype(float);y=(d.target==int(task[-1])).astype(int)
    elif task=='Circles':
        X,y=make_circles(n_samples=1400,noise=.10,factor=.42,random_state=seed+10200)
        # First two coordinates are nonlinear rings, six others are weak nuisance features.
        X=np.c_[X,rng.normal(0,.13,(len(X),6))]
    else:
        X,y=make_moons(n_samples=1400,noise=.17,random_state=seed+10200)
        X=np.c_[X,rng.normal(0,.13,(len(X),6))]
    pos=rng.choice(np.flatnonzero(y),35,replace=False)
    neg=rng.choice(np.flatnonzero(y==0),100,replace=False)
    tr=np.r_[pos[:25],neg[:75]];te=np.r_[pos[25:],neg[75:]]
    rng.shuffle(tr);rng.shuffle(te)
    lo=X[tr].min(0);span=X[tr].max(0)-lo;span[span==0]=1
    return (X[tr]-lo)/span,(X[te]-lo)/span,y[tr],y[te]
rows=[];scores={}
for task in TASKS:
    for seed in range(5):
        X,Y,y,z=data(task,seed)
        candidate=redesigned_score(X,Y,y)
        original,_=gb_score(X,Y,y)
        scaled,_=gb_score(X,Y,y,local_tau=.05)
        logit=LogisticRegression(max_iter=1000,random_state=seed).fit(X,y).predict_proba(Y)[:,1]
        forest=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(X,y).predict_proba(Y)[:,1]
        lof=-LocalOutlierFactor(n_neighbors=20,novelty=True).fit(X).score_samples(Y)
        iso=-IsolationForest(n_estimators=100,random_state=seed).fit(X).score_samples(Y)
        for method,v in zip(METHODS,[candidate,original,scaled,logit,forest,lof,iso]):
            scores[task,seed,method]=(z,v)
            rows.append(dict(task=task,seed=seed,method=method,auc=roc_auc_score(z,v),ap=average_precision_score(z,v),p_at_10=z[np.argsort(-v,kind='stable')[:10]].mean()))
    print(task,'complete',flush=True)
with open(ROOT/'locked_validation_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,4,figsize=(12,3.3));colors=['#215a83','#b44b3f','#a16622','#6b8e23','#6b4ca0','#508b9b','#777777']
for ax,task in zip(axes,TASKS):
    for j,method in enumerate(METHODS):
        values=[r['ap'] for r in rows if r['task']==task and r['method']==method]
        ax.scatter(np.full(5,j)+np.linspace(-.12,.12,5),values,color=colors[j],s=12)
        ax.plot(j,np.mean(values),'_',ms=14,mew=2,color=colors[j])
    ax.axhline(10/35,ls=':',color='gray',lw=.6)
    ax.set_xticks(range(len(METHODS)),['New GB','Original','Scaled','Logit','Forest','LOF','IF'],rotation=55,ha='right')
    ax.set_ylim(0,1.03);ax.set_title(task);ax.set_ylabel('Held out AP')
fig.tight_layout();fig.savefig(ROOT/'fig_locked_validation.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,4,figsize=(12,2.8))
for ax,task in zip(axes,TASKS):
    for method,color in [('Redesigned GB',colors[0]),('Scaled GB',colors[2]),('Forest',colors[4])]:
        curves=[]
        for seed in range(5):
            z,v=scores[task,seed,method]
            x,t,_=roc_curve(z,v);grid=np.linspace(0,1,101)
            curves.append(np.interp(grid,x,t))
        ax.plot(grid,np.mean(curves,axis=0),color=color,label=method)
    ax.plot([0,1],[0,1],':',color='gray',lw=.7)
    ax.set_xlim(0,1);ax.set_ylim(0,1.03);ax.set_title(task);ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate')
fig.legend(axes[0].lines[:3],['Redesigned GB','Scaled GB','Forest'],loc='lower center',ncol=3,bbox_to_anchor=(.5,-.03),frameon=False)
fig.tight_layout(rect=(0,.16,1,1));fig.savefig(ROOT/'fig_locked_roc.pdf',bbox_inches='tight');plt.close(fig)
for task in TASKS:
 print(task,[(m,round(np.mean([r['auc'] for r in rows if r['task']==task and r['method']==m]),3),round(np.mean([r['ap'] for r in rows if r['task']==task and r['method']==m]),3)) for m in METHODS])
