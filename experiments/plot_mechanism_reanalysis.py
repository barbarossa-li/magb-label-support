"""Create exact plots from saved per-draw AP differences and timing measurements."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
x=pd.read_csv(HERE/'paired_mechanism_reanalysis.csv')
a=x[x.source=='APS']
fig,ax=plt.subplots(figsize=(6.7,3.7))
colors={'delta_stop_ap':'#2364aa','delta_forest_ap':'#a23b34'}
labels={'delta_stop_ap':'Revised minus original','delta_forest_ap':'Revised minus random forest'}
for key in colors:
    for n,g in a.groupby('train_n'):
        ax.scatter([n]*len(g),g[key],s=24,color=colors[key],alpha=.35,zorder=2)
    mean=a.groupby('train_n')[key].mean()
    ax.plot(mean.index,mean.values,marker='o',lw=2.1,color=colors[key],label=labels[key],zorder=3)
ax.axhline(0,color='#666666',lw=.8)
ax.set_xticks([1500,3000,5000]);ax.set_xlabel('Labeled APS training records')
ax.set_ylabel('Paired average-precision difference')
ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(HERE/'paired_aps_ap_difference.pdf');plt.close(fig)

r=pd.read_csv(HERE/'aps_runtime_profile.csv')
fig,ax=plt.subplots(figsize=(6.7,3.7))
for seed,g in r.groupby('seed'):
    ax.scatter(g.train_n,g.wall_seconds,label=f'Draw {seed}',s=30)
mean=r.groupby('train_n').wall_seconds.mean()
ax.plot(mean.index,mean.values,color='#202b3d',lw=1.8,marker='o',label='Mean of two draws')
ax.set_xticks([250,500,1000]);ax.set_xlabel('Labeled APS training records')
ax.set_ylabel('End-to-end model score runtime (seconds)')
ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(HERE/'aps_small_budget_runtime.pdf');plt.close(fig)
