"""Predeclared exploratory dimension-aware variant and matched-label benchmarks."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from heldout_experiments import DATA,prepare,gb_score
ROOT=Path(__file__).resolve().parent
NAMES=['GB-original','GB-scaled','Logistic regression','Random forest']
rows=[]
for name,(loader,rare) in DATA.items():
    for seed in range(5):
        X,Y,y,z=prepare(loader,rare,seed)
        base,balls=gb_score(X,Y,y)
        scaled,_=gb_score(X,Y,y,local_tau=.05)
        lr=LogisticRegression(max_iter=1000,random_state=seed).fit(X,y).predict_proba(Y)[:,1]
        rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(X,y).predict_proba(Y)[:,1]
        for method,v in zip(NAMES,[base,scaled,lr,rf]):
            rows.append(dict(dataset=name,seed=seed,method=method,auc=roc_auc_score(z,v),ap=average_precision_score(z,v),p_at_10=z[np.argsort(-v,kind='stable')[:10]].mean(),score_sd=float(np.std(v)),balls=balls))
    print(name,'complete',flush=True)
with open(ROOT/'diagnostic_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,3,figsize=(10.5,3.1));colors=['#204a87','#a16622','#6b8e23','#6b4ca0']
for ax,name in zip(axes,DATA):
    for j,method in enumerate(NAMES):
        values=[r['ap'] for r in rows if r['dataset']==name and r['method']==method]
        ax.scatter(np.full(5,j)+np.linspace(-.09,.09,5),values,s=15,color=colors[j],alpha=.8)
        ax.plot(j,np.mean(values),'_',ms=18,mew=3,color=colors[j])
    ax.axhline(10/35,ls=':',color='gray',lw=.8)
    ax.set_xticks(range(4),['Original','Scaled','Logistic','Forest'],rotation=35,ha='right')
    ax.set_ylim(0,1);ax.set_ylabel('Held out average precision');ax.set_title(name)
fig.tight_layout();fig.savefig(ROOT/'fig_diagnostic.pdf',bbox_inches='tight');plt.close(fig)
for name in DATA:
 print(name,[(m,round(np.mean([r['auc'] for r in rows if r['dataset']==name and r['method']==m]),3),round(np.mean([r['ap'] for r in rows if r['dataset']==name and r['method']==m]),3),round(np.mean([r['score_sd'] for r in rows if r['dataset']==name and r['method']==m]),5)) for m in NAMES])
