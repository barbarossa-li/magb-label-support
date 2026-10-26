from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt,numpy as np
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_aps_four_authors.tex').read_text()
d=pd.read_csv(p/'aps_ball_diagnosis.csv')
lines=[]
for n in (1500,3000,5000):
 v=d[(d.train_n==n)&(d.stop=='Minority-aware')]
 lines.append(f'{n:,} & {v.ball_count.mean():.1f} & {v.balls_with_positive.mean():.1f} & {v.effective_balls_median.mean():.1f} & {v.max_kernel_weight_median.mean():.3f} & {v.ball_ap.mean():.3f} \\\\')
section=r'''
\subsection{Diagnosing the granular-ball contribution}
We audited the fixed ball construction on the same APS training draws, without modifying the score or fitting an additional parameter. Under the original $\theta=0.9$ condition, every draw at each size stops at a single root ball because the training negative fraction is approximately 0.983. Its ball-only AP is approximately the official-test prevalence, 0.023. The minority-aware condition yields more balls, but the fixed Gaussian kernel does not select a small local subset of them. For normalized kernel weights $w_G(z)=K_G(z)/\sum_HK_H(z)$, define the effective number of influential balls as
\begin{equation}
 N_{\rm eff}(z)=\left(\sum_Gw_G(z)^2\right)^{-1}.
\end{equation}
A single dominant ball produces $N_{\rm eff}=1$; equal weights on $B$ balls produce $N_{\rm eff}=B$. For each training draw we computed the median over its entire official test set, then averaged those medians over the three draws. Thus the measures describe a mechanism and are not fresh predictive validation.
\begin{table*}[t]\caption{Granular-ball mechanism on APS, mean over three training draws. Positive balls contain at least one positive training example; kernel statistics are medians across official test objects within each draw.}\label{tab:ballmechanism}
\centering\small\begin{tabular}{rccccc}\toprule
Train size & Balls & Positive balls & Effective balls & Largest weight & Ball-only AP\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.78\textwidth]{aps_ball_mechanism.pdf}
\caption{Minority-aware granules and effective kernel support (left axis) versus ball-only AP (right axis). Points summarize the same three training draws at each size.}\label{fig:ballmechanism}\end{figure*}
The revised rule increases the average number of balls from 10.0 to 27.3 as training grows from 1,500 to 5,000, but median effective kernel support also expands from 8.9 to 23.5 balls. Median largest-ball weight declines from 0.163 to 0.071, while ball-only AP falls from 0.595 to 0.552. The near-global kernel averaging is consistent with dilution of local label evidence; these co-occurring measures do not establish a causal mechanism. Any kernel truncation or bandwidth modification would constitute a new model and require another source held out from its design.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('Increasing the training budget to 5,000 examples narrows the modified-versus-original AP gain while increasing the random forest advantage.','Increasing the training budget to 5,000 examples narrows the modified-versus-original AP gain while increasing the random forest advantage. An audit shows the ball kernel distributes weight over most fitted balls as the training set grows; whether localizing the kernel improves independent operational outcomes is unresolved.')
s=s.replace('The AP advantage of the revised stopping rule therefore decreases as the supervised baseline advantage increases. More independent operational sources remain necessary before a general performance claim.','The AP advantage of the revised stopping rule therefore decreases as the supervised baseline advantage increases. The particle count rises from 10.0 to 27.3, while median effective kernel support rises from 8.9 to 23.5 and ball-only AP declines. More independent operational sources remain necessary before a general performance claim.')
s=s.replace('The particle count rises','The granular-ball count rises')
s=s.replace('while a matched random forest remains stronger across three APS training budgets. The study documents','while a matched random forest remains stronger across three APS training budgets. A mechanism audit reveals increasingly diffuse kernel weights. The study documents')
(p/'jifs_paper_aps_diagnosis.tex').write_text(s)
means=d[d.stop=='Minority-aware'].groupby('train_n')[['ball_count','effective_balls_median','ball_ap']].mean()
fig,ax=plt.subplots(figsize=(7.5,3.7));ax.plot(means.index,means.ball_count,'o-',label='Terminal balls',color='#156779',lw=2);ax.plot(means.index,means.effective_balls_median,'s-',label='Effective kernel support',color='#5698aa',lw=2)
ax.set(xlabel='Training examples',ylabel='Number of balls',xticks=[1500,3000,5000],ylim=(0,31));ax.grid(axis='y',alpha=.25)
ax2=ax.twinx();ax2.plot(means.index,means.ball_ap,'^-',label='Ball-only AP',color='#bd662a',lw=2);ax2.set(ylabel='Ball-only AP',ylim=(.45,.65))
h,l=ax.get_legend_handles_labels();hh,ll=ax2.get_legend_handles_labels();ax.legend(h+hh,l+ll,frameon=False,loc='upper left',fontsize=8)
fig.tight_layout();fig.savefig(p/'aps_ball_mechanism.pdf')
