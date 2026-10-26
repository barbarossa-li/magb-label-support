from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'aps_ball_diagnosis.csv')
x=x[x.stop=='Minority-aware'].groupby('train_n')[['ball_count','effective_balls_median','ball_ap']].mean()
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6})
fig,ax=plt.subplots(figsize=(3.4,2.55))
ax.plot(x.index,x.ball_count,'o-',color='#287a88',lw=1.5,ms=4,label='Fitted balls')
ax.plot(x.index,x.effective_balls_median,'s-',color='#83abb7',lw=1.5,ms=4,label='Effective support')
ax.set(xlabel='Training examples',ylabel='Ball count',xticks=[1500,3000,5000],ylim=(0,31));ax.grid(axis='y',alpha=.2)
ax2=ax.twinx();ax2.plot(x.index,x.ball_ap,'^-',color='#c27428',lw=1.5,ms=4,label='Ball AP');ax2.set(ylabel='Ball-only AP',ylim=(.48,.65));h,l=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels();ax.legend(h+h2,l+l2,frameon=False,loc='upper left');fig.tight_layout();fig.savefig(p/'focused_ball_mechanism.pdf')
