from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt,numpy as np
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_aps_diagnosis.tex').read_text()
a=pd.read_csv(p/'secom_temporal_results.csv');b=pd.read_csv(p/'steel_fault_results.csv')
labels=['Original stop','Minority-aware, global','Minority-aware, top 3','Random forest']
map_names=['Original','Global','Top 3','Forest']
lines=[]
for n,short in zip(labels,map_names):
 v=a[(a.model==n)&(a.component=='Combined')].iloc[0]
 t=b[(b.model==n)&(b.component=='Combined')]
 lines.append(f'{short} & {v.ap:.3f} & {v.auc:.3f} & {t.ap.mean():.3f} ({t.ap.std():.3f}) & {t.auc.mean():.3f} ({t.auc.std():.3f}) \\\\')
section=r'''
\subsection{Fixed three-ball locality trial on further industrial data}
The diffuse kernel diagnostic motivated a single, explicitly exploratory locality candidate: for each test object retain only the three largest $K_G(z)$, set all other kernel weights to zero, and renormalize the retained weights in $q_{\rm ball}$. If fewer than three balls exist, retain all. The density partition, minority stopping rule, local component, $k=15$, score mixture, and radius remain unchanged. The value three was specified before examining either of the following source outcomes; no parameter search was conducted on their labels. This candidate remains a new model, not a replacement for the fixed score reported above.

SECOM (UCI ID 179) has 1,567 manufacturing observations, 590 numeric sensor fields, pass/fail outcome and a timestamp \cite{uci_secom}. We sorted by timestamp, assigned the earliest 70\% (1,096 records, 78 failures) to training and latest 30\% (471 records, 26 failures) to testing. The timestamp was used only for splitting and excluded from predictors. Training-only median imputation and min--max scaling were applied; the three ball variants and a 100-tree random forest share this exact train/test partition. As a second source, Steel Plates Faults (UCI ID 198) comprises 1,941 examples with 27 measured predictors and seven mutually exclusive fault-type labels \cite{uci_steel}. We fixed \texttt{Pastry} as the designated positive (158 records) against the other six \emph{fault} types before fitting, excluded all seven label columns from features, and used five 70/30 stratified splits with random state 20260928. This is fault-type discrimination, not screening sound steel for any defect. We used the same imputation and scaling conventions and forest settings; each steel split shares training records across methods. SECOM contains only one chronological test partition, while steel splits overlap.
\begin{table*}[t]\caption{Further-source evaluation of the top-three-ball candidate. SECOM reports one temporal holdout (26 test positives); steel reports mean (sample standard deviation) over five stratified splits (about 47 test positives). All rows are combined scores except the random-forest comparator.}\label{tab:localitytrial}
\centering\small\begin{tabular}{lcccc}\toprule
Model & SECOM AP & SECOM AUC & Steel AP & Steel AUC\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.85\textwidth]{top3_industrial_trial.pdf}
\caption{Average precision for the fixed locality trial on two distinct industrial outcomes; dashed lines are the corresponding test-positive prevalence. SECOM has one chronological partition; steel points are five overlapping stratified partitions and bars show their means.}\label{fig:localitytrial}\end{figure*}
SECOM test prevalence is $26/471=0.055$. The candidate achieves AP 0.057, approximately prevalence and indistinguishable in practical ranking utility from the forest AP 0.055 on this partition. Steel test prevalence is approximately 0.081; top-three AP 0.527 is below the untruncated minority-aware score's 0.557 and the random forest's 0.644. The five steel test folds overlap and are not independent experimental units. These results reject an immediate general improvement claim for three-ball truncation. The SECOM chronology may introduce distribution shift, but all compared models share the same partition. This candidate was examined on SECOM before choosing the steel source; consequently even the second source should be read as an exploratory cross-check, not a definitive confirmatory test. No APS or ODDS test result was used to choose among alternative truncation sizes.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('whether localizing the kernel improves independent operational outcomes is unresolved.','a fixed three-ball truncation did not yield convincing improvement on SECOM and reduced AP on steel fault-type ranking.')
s=s.replace('More independent operational sources remain necessary before a general performance claim.','The exploratory three-ball candidate did not achieve stable benefits across the additional manufacturing sources. More independent operational sources remain necessary before a general performance claim.')
s=s.replace('A mechanism audit reveals increasingly diffuse kernel weights. The study documents','A mechanism audit reveals increasingly diffuse kernel weights, and a fixed three-ball truncation fails to improve two further industrial tasks consistently. The study documents')
s=s.replace('\\end{thebibliography}',r'\bibitem{uci_secom} SECOM [Dataset], UCI Machine Learning Repository, ID 179, \url{https://archive.ics.uci.edu/dataset/179/secom}.'+'\n'+r'\bibitem{uci_steel} Steel Plates Faults [Dataset], UCI Machine Learning Repository, ID 198, \url{https://archive.ics.uci.edu/dataset/198/steel+plates+faults}.'+'\n'+r'\end{thebibliography}')
s=s.replace('\\begin{thebibliography}{11}','\\begin{thebibliography}{13}')
(p/'jifs_paper_industrial_locality.tex').write_text(s)
fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=False)
colors=['#9ca6b2','#287d86','#db9852','#7257a8']
for ax,title,series,preval in [(axes[0],'SECOM: later production records',a,26/471),(axes[1],'Steel: Pastry fault type',b,158/1941)]:
 vals=[]
 for model in labels:
  subset=series[(series.model==model)&(series.component=='Combined')]
  vals.append(subset.ap.to_numpy())
 for i,(v,col) in enumerate(zip(vals,colors)):
  ax.bar(i,v.mean(),color=col,width=.65,alpha=.87)
  ax.scatter(np.repeat(i,len(v))+np.linspace(-.12,.12,len(v)),v,c='#192b36',s=15,zorder=3)
 ax.axhline(preval,ls='--',color='#313e47',lw=1)
 ax.set(title=title,xticks=range(4),xticklabels=map_names,ylabel='Held-out AP',ylim=(0,.78));ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(p/'top3_industrial_trial.pdf')
