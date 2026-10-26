"""Held-out label-assisted GB rough ranking and unsupervised novelty baselines."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

ROOT=Path(__file__).resolve().parent
DATA={'Iris':(load_iris,1),'Wine':(load_wine,2),'Breast cancer':(load_breast_cancer,0)}
METHODS=['GB-rough','GB-no-drop','LOF','Isolation Forest','kNN-10']
COLORS=['#204a87','#6b8e23','#b44b3f','#6b4ca0','#a16622']

def prepare(loader,rare,seed):
    data=loader(); y=(data.target==rare).astype(int); rng=np.random.default_rng(seed)
    pos=rng.choice(np.flatnonzero(y),35,replace=False)
    neg=rng.choice(np.flatnonzero(y==0),100,replace=False)
    tr=np.r_[pos[:25],neg[:75]]; te=np.r_[pos[25:],neg[75:]]
    rng.shuffle(tr); rng.shuffle(te)
    raw_tr=data.data[tr]; raw_te=data.data[te]
    lo=raw_tr.min(0); span=raw_tr.max(0)-lo; span[span==0]=1
    return (raw_tr-lo)/span,(raw_te-lo)/span,y[tr],y[te]

def ball_centers(X,y,theta=.9,delta=.015,minsize=5):
    n,m=X.shape; dist=np.abs(X[:,None,:]-X[None,:,:]).sum(2)/m
    dc=max(np.quantile(dist[np.triu_indices(n,1)],delta),1e-9)
    rho=np.exp(-np.square(dist/dc)).sum(1)
    pending=[np.arange(n)]; out=[]
    while pending:
        ix=pending.pop(); purity=np.bincount(y[ix],minlength=2).max()/len(ix)
        if purity>=theta or len(ix)<2*minsize: out.append(ix); continue
        center=ix[np.argmax(rho[ix])]; ds=dist[ix,center]; rad=ds.mean()
        a,b=ix[ds<=rad],ix[ds>rad]
        if min(len(a),len(b))<minsize:out.append(ix)
        else:pending.extend((a,b))
    centers=np.array([ix[np.argmax(rho[ix])] for ix in out])
    return centers,len(out)

def gb_score(X,Y,y,theta=.9,lam=.05,delta=.015,ablation=False,local_tau=None):
    n,m=X.shape; nt=len(Y); centers,nballs=ball_centers(X,y,theta,delta)
    # Center neighborhoods and target granules are restricted to the fit set.
    center_diff=np.abs(X[centers,None,:]-X[None,:,:])
    target_diff=np.abs(Y[:,None,:]-X[None,:,:])
    total=np.zeros(nt)
    def acc(g,subset):
        ds=center_diff[:,:,subset].sum(2)/m if subset else np.zeros((len(centers),n))
        nbr=(ds<=lam).astype(np.int32)
        count=nbr@g.T.astype(np.int32)
        low=(count==nbr.sum(1)[:,None]).sum(0)
        up=(count>0).sum(0)
        return np.divide(low,up,out=np.zeros(nt),where=up>0)
    for a in range(m):
        g=target_diff[:,:,a]<=(lam*m if local_tau is None else local_tau)
        size=g.sum(1)+1 # one test object added to its training granule
        weight=1-np.cbrt(size/(n+1))
        complement=[j for j in range(m) if j!=a]
        alpha=acc(g,complement)
        if ablation: degree=1-size*alpha/(n+1)
        else:
            leave=sum((acc(g,[k for k in complement if k!=b])+1)/2 for b in complement)
            degree=1-size/(n+1)*(alpha+leave)/(len(complement)+1)
        total+=weight*degree/m
    return total,nballs

def main():
    records=[]; curves={}; sensitivity=[]
    for dataset,(loader,rare) in DATA.items():
        for seed in range(5):
            X,Y,y,z=prepare(loader,rare,seed)
            g,balls=gb_score(X,Y,y)
            a,_=gb_score(X,Y,y,ablation=True)
            lof=LocalOutlierFactor(n_neighbors=20,novelty=True).fit(X)
            iso=IsolationForest(n_estimators=100,random_state=seed).fit(X)
            k=np.partition(cdist(Y,X),9,axis=1)[:,9]
            scores={'GB-rough':g,'GB-no-drop':a,'LOF':-lof.score_samples(Y),'Isolation Forest':-iso.score_samples(Y),'kNN-10':k}
            for method,v in scores.items():
                order=np.argsort(-v,kind='stable')
                records.append(dict(dataset=dataset,seed=seed,method=method,auc=roc_auc_score(z,v),ap=average_precision_score(z,v),p_at_10=z[order[:10]].mean(),balls=balls))
                curves[dataset,seed,method]=(z.copy(),v.copy())
            for lam in (.02,.05,.10):
                for theta in (.8,.9):
                    ss,_=gb_score(X,Y,y,theta=theta,lam=lam)
                    sensitivity.append(dict(dataset=dataset,seed=seed,lam=lam,theta=theta,ap=average_precision_score(z,ss)))
        print(dataset,'completed',flush=True)
    with open(ROOT/'heldout_results.csv','w',newline='') as f:
        w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
    with open(ROOT/'sensitivity.csv','w',newline='') as f:
        w=csv.DictWriter(f,sensitivity[0]);w.writeheader();w.writerows(sensitivity)
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    for typ in ['roc','pr','topk']:
        fig,axs=plt.subplots(1,3,figsize=(10.5,3.2))
        for ax,dataset in zip(axs,DATA):
            for method,color in zip(METHODS,COLORS):
                series=[]
                for seed in range(5):
                    z,v=curves[dataset,seed,method]
                    if typ=='roc':
                        x,yv,_=roc_curve(z,v);grid=np.linspace(0,1,101);series.append(np.interp(grid,x,yv))
                    elif typ=='pr':
                        prec,rec,_=precision_recall_curve(z,v);grid=np.linspace(0,1,101);series.append(np.interp(grid,rec[::-1],prec[::-1]))
                    else:
                        grid=np.arange(1,len(z)+1);series.append(np.cumsum(z[np.argsort(-v,kind='stable')])/z.sum())
                ax.plot(grid,np.mean(series,axis=0),label=method,color=color,lw=1.5)
            if typ=='roc':ax.plot([0,1],[0,1],':',color='gray',lw=.7)
            if typ=='pr':ax.axhline(10/35,ls=':',color='gray',lw=.7)
            ax.set_title(dataset)
            ax.set_xlabel({'roc':'False positive rate','pr':'Recall','topk':'Top k reviewed'}[typ])
            ax.set_ylabel({'roc':'True positive rate','pr':'Precision','topk':'Anomaly coverage'}[typ])
            if typ!='topk':ax.set_xlim(0,1);ax.set_ylim(0,1.03)
            else:ax.set_ylim(0,1.03)
        fig.legend(METHODS,loc='lower center',ncol=5,bbox_to_anchor=(.5,-.06),frameon=False)
        fig.tight_layout(rect=(0,.07,1,1));fig.savefig(ROOT/f'fig_{typ}.pdf',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.1))
    for ax,dataset in zip(axs,DATA):
        for theta,color in [(.8,COLORS[0]),(.9,COLORS[3])]:
            means=[np.mean([r['ap'] for r in sensitivity if r['dataset']==dataset and r['theta']==theta and r['lam']==lam]) for lam in (.02,.05,.1)]
            ax.plot([.02,.05,.1],means,'o-',label=rf'$\theta={theta}$',color=color)
        ax.set_title(dataset);ax.set_xlabel(r'Neighborhood threshold $\lambda$');ax.set_ylabel('Average precision');ax.set_ylim(0,1)
    fig.legend(axs[0].lines[:2], [r'$\theta=0.8$',r'$\theta=0.9$'],loc='lower center',ncol=2,bbox_to_anchor=(.5,-.06),frameon=False)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(ROOT/'fig_sensitivity.pdf',bbox_inches='tight');plt.close(fig)
    for dataset in DATA:
        print(dataset,[(m,round(np.mean([r['auc'] for r in records if r['dataset']==dataset and r['method']==m]),3),round(np.mean([r['ap'] for r in records if r['dataset']==dataset and r['method']==m]),3)) for m in METHODS])
if __name__=='__main__':main()
