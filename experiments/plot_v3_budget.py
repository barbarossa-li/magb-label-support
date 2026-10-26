from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
new=pd.read_csv(HERE/'posthoc_boosting_baselines_APS.csv')
f=pd.read_csv(HERE/'aps_official_test_results.csv');g=pd.read_csv(HERE/'aps_training_size_results.csv')
old=pd.concat([f,g],ignore_index=True)
fig,ax=plt.subplots(figsize=(6.5,3.7),layout='constrained')
for model,label,marker in [('Original Combined','Original mix','o'),('Minority-aware Combined','Revised mix','s'),('Random forest','Random forest','^')]:
 d=old[old.model==model].groupby('train_n').ap.agg(['mean','std'])
 ax.errorbar(d.index,d['mean'],yerr=d['std'],marker=marker,capsize=3,label=label,lw=1.4)
for model,label,marker in [('Logistic (balanced)','Balanced logistic','D'),('HistGB (balanced)','Balanced HistGB','v')]:
 d=new[new.model==model].groupby('train_n').ap.agg(['mean','std'])
 ax.errorbar(d.index,d['mean'],yerr=d['std'],marker=marker,capsize=3,label=label,lw=1.4)
ax.set(xlabel='Labeled APS training records',ylabel='Official test average precision (AP)',xticks=[1500,3000,5000],ylim=(.55,.9))
ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2,loc='upper left')
fig.savefig(HERE.parent/'source/focused_aps_size.pdf')
