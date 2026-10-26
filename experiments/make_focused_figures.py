from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,average_precision_score
p=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6})
od=pd.read_csv(p/'odds_holdout_results.csv')
fig,ax=plt.subplots(figsize=(3.3,2.35))
for i,source in enumerate(['Thyroid','Satimage-2']):
 for j,stop in enumerate(['Original','Minority-aware']):
  v=od[(od.dataset==source)&(od.stop==stop)&(od.component=='Combined')].ap.to_numpy()
  xpos=i*2+j*.65
  ax.scatter(np.repeat(xpos,len(v)),v,s=14,c=['#a7b1bf','#187e82'][j],zorder=3)
  ax.plot([xpos-.16,xpos+.16],[v.mean()]*2,c='#27323b',lw=1.6)
ax.set_xticks([.325,2.325],['Thyroid','Satimage-2']);ax.set(ylabel='Held-out AP',ylim=(.69,1.01));ax.grid(axis='y',alpha=.2)
for color,label in [('#a7b1bf','Original'),('#187e82','Revised')]:ax.scatter([],[],color=color,label=label)
ax.legend(frameon=False,loc='lower right');fig.tight_layout();fig.savefig(p/'focused_odds_ap.pdf');plt.close(fig)
data=np.load(p/'aps_first_seed_scores.npz');y=data['y']
fig,ax=plt.subplots(figsize=(3.35,2.55))
for key,label,color in [('Original_Combined','Original','#9da7b3'),('Minority_aware_Combined','Revised','#147f84'),('Random_forest','Forest','#bf6c27')]:
 v=data[key];precision,recall,_=precision_recall_curve(y,v)
 ax.plot(recall,precision,label=f'{label} ({average_precision_score(y,v):.2f})',color=color,lw=1.45)
ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2);ax.legend(frameon=False,loc='upper right');fig.tight_layout();fig.savefig(p/'focused_aps_pr.pdf');plt.close(fig)
a=pd.read_csv(p/'aps_official_test_results.csv');a['train_n']=1500;b=pd.read_csv(p/'aps_training_size_results.csv');d=pd.concat([a,b])
fig,ax=plt.subplots(figsize=(3.4,2.55))
for name,label,color,marker in [('Original Combined','Original','#9da7b3','s'),('Minority-aware Combined','Revised','#147f84','o'),('Random forest','Forest','#bf6c27','^')]:
 v=d[d.model==name].groupby('train_n').ap.agg(['mean','std'])
 ax.errorbar(v.index,v['mean'],yerr=v['std'],label=label,color=color,marker=marker,lw=1.4,capsize=2,ms=4)
ax.set(xlabel='Training examples',ylabel='Official-test AP',xticks=[1500,3000,5000],ylim=(.53,.89));ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,loc='upper left');fig.tight_layout();fig.savefig(p/'focused_aps_size.pdf');plt.close(fig)
