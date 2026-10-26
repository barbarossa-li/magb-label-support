from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,average_precision_score
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_minority_odds.tex').read_text()
d=pd.read_csv(p/'aps_official_test_results.csv')
models=['Original Combined','Minority-aware Combined','Minority-aware Ball only','kNN-15','Random forest']
lines=[]
for model in models:
 v=d[d.model==model]
 lines.append(f'{model} & {v.auc.mean():.3f} ({v.auc.std():.3f}) & {v.ap.mean():.3f} ({v.ap.std():.3f}) & {v.precision_at_375.mean():.3f} ({v.precision_at_375.std():.3f}) \\\\')
section=r'''
\subsection{Official operational-failure holdout: Scania APS}
The APS Failure at Scania Trucks data provide an original industrial outcome: a positive truck has a failure in one designated APS component, whereas a negative truck has a failure in another component \cite{uci_aps}. Thus this is component-specific failure ranking among failed trucks, not screening healthy trucks for any failure. The official 60,000-record training partition contains 1,000 positives; the untouched official 16,000-record test partition contains 375 positives. There are 170 anonymized predictors plus the class field and many entries coded \texttt{na}. The previously fixed ball threshold $\theta=0.9$, minority count $b=5$, $k=15$ and mixture weight $1/2$ were applied without selecting settings on APS test outcomes.

Because training distance computation is quadratic, we used exactly 1,500 stratified examples (25 positives) from the official training partition with independently specified training seeds 110, 211 and 312. Each trained model was evaluated on \emph{all} 16,000 official test records. Training-only median imputation and min--max scaling (clipped to the training range) were used, without feature selection or tuning. The original and modified ball stopping rules, distance-weighted labeled $k$NN with 15 neighbors, and a random forest of 100 trees with minimum leaf size two all used the identical 1,500 training examples for each seed. Test labels were used only to calculate ROC AUC, average precision (AP), and precision among the top 375 scores (P@375); random AP is around $375/16000=0.0234$. Differences across the three training samples are descriptive, since all models share the same test partition.
\begin{table*}[t]
\caption{APS official 16,000-object test partition. Mean (sample standard deviation) over three independently drawn, stratified 1,500-object training samples. All comparators have identical labeled training budgets except that the ball-only component uses fitted balls from the same labels.}\label{tab:aps}
\centering\small\begin{tabular}{lccc}\toprule
Score & ROC AUC & AP & P@375\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}
\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.78\textwidth]{aps_pr_official.pdf}
\caption{Precision--recall curves on the official APS test partition for the first, prespecified training sample (seed 110). Tabular results summarize all three training samples.}\label{fig:apspr}\end{figure*}
The original ball component is essentially constant because 1,475 of 1,500 training examples belong to the negative class and already satisfy $\theta=0.9$. The minority-aware rule changes ball-only AP from 0.023 to 0.595 and the combined AP from 0.595 to 0.646; ROC AUC rises from 0.908 to 0.984. However, its P@375 is 0.607, below the original combination's 0.622, and random forest reaches the higher AP 0.725 and P@375 0.668. The evidence therefore supports the mechanism correction and improved AP in this single operational outcome, but does not support superiority over a supervision-matched tree model. The 25 positive training cases per repetition and one shared test partition restrict generalization.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('Operational anomaly annotations and additional statistical comparisons remain necessary.','The APS operational outcome is now included, but its three 25-positive training samples and single shared test partition cannot establish a general advantage. Additional operational sources and statistical comparisons remain necessary.')
s=s.replace('Their labels originate from classification problems. Independently annotated operational anomaly datasets and comparisons with matched supervised baselines remain necessary before a general performance claim.','Their labels originate from classification problems. On the separately held-out operational APS component-failure task, the rule improves AP from 0.595 to 0.646 using 1,500 training cases, while a matched random forest attains 0.725. More independently sourced operational labels and supervision-matched comparisons remain necessary before a general performance claim.')
s=s.replace('A minority-aware split repairs a degeneracy of the ball component and improves held-out average precision on two additional classification-derived ODDS datasets.','A minority-aware split repairs a degeneracy of the ball component and improves held-out average precision on two classification-derived ODDS datasets and the official Scania APS component-failure test partition, while a matched random forest remains stronger on APS.')
(p/'jifs_paper_aps_operational.tex').write_text(s)
data=np.load(p/'aps_first_seed_scores.npz'); y=data['y']
fig,ax=plt.subplots(figsize=(7.6,4.2))
for name,key,color in [('Original combined','Original_Combined','#abb6bf'),('Minority-aware combined','Minority_aware_Combined','#007f82'),('Random forest','Random_forest','#c76828')]:
 pred=data[key];prec,rec,_=precision_recall_curve(y,pred)
 ax.plot(rec,prec,label=f'{name} (AP {average_precision_score(y,pred):.3f})',color=color,lw=2)
ax.axhline(y.mean(),ls=':',color='#555',label=f'Prevalence {y.mean():.3f}')
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(p/'aps_pr_official.pdf')
