from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_feature_audit.tex').read_text()
d=pd.read_csv(p/'missing_indicator_results.csv')
lines=[]
for dataset,short in [('APS exploratory','APS'),('SECOM exploratory','SECOM'),('Cervical biopsy held out','Cervical biopsy')]:
 for model in ['GB Combined','Random forest']:
  x=d[(d.dataset==dataset)&(d.model==model)]
  b=x[x.variant=='Median only'].ap
  f=x[x.variant=='Median + missing flags'].ap
  fmt=lambda v:f'{v.mean():.3f} ({v.std():.3f})' if len(v)>1 else f'{v.mean():.3f}'
  lines.append(f'{short} & {model} & {fmt(b)} & {fmt(f)} \\\\')
section=r'''
\subsection{Fixed missing-indicator candidate on a new source}
The APS training audit motivated a simple candidate: fit a median imputer and min--max scaler on training objects as before, then append a binary missingness indicator for each original feature with at least 5\% missing entries in that training partition. A present value is 0 and a missing value is 1. The indicator list is chosen without test labels, and indicators enter both the cityblock density metric and Euclidean test-to-ball and local-neighbor metrics at the same per-coordinate weight as original scaled features. All granular parameters and random-forest settings are unchanged. This prespecified threshold was fixed before outcomes on the new source were examined. APS and SECOM have already guided the mechanism discussion and are exploratory design checks, not independent confirmations.

For a source not used in the preceding score development, we used the UCI Cervical Cancer (Risk Factors) dataset (ID 383), which has 858 records and 55 positive \texttt{Biopsy} outcomes \cite{uci_cervical}. We designated \texttt{Biopsy} as the target and removed the other concurrent screening results (\texttt{Hinselmann}, \texttt{Schiller}, \texttt{Citology}) and four \texttt{Dx} diagnostic-history columns from predictors to reduce direct outcome leakage. Thus 28 original risk-factor columns remain. Five 70/30 stratified splits use random state 20260928, with imputation, feature scaling and indicator choice fitted separately on each training fold. The test positive count is about 17. These overlapping splits are small and their sample standard deviations below are descriptive. This is ranking of a clinical biopsy result, not a claim of medical screening utility or externally adjudicated point anomalies.
\begin{table*}[t]\caption{Median-only versus fixed missing-indicator augmentation, held-out AP. APS and SECOM each use their previously inspected test partition; the cervical biopsy source is newly introduced and reports mean (sample standard deviation) across five stratified splits. Models within a split use identical training objects.}\label{tab:missingtrial}
\centering\small\begin{tabular}{llcc}\toprule
Source & Model & Median only & Median + indicators\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.83\textwidth]{missing_flags_trial.pdf}
\caption{Change in held-out AP when appending training-selected missing indicators (augmented minus median-only baseline). Steel has no missing entries and is not included. Cervical points correspond to five overlapping test splits.}\label{fig:missingtrial}\end{figure*}
The fixed rule creates 62 additional indicators for the APS draw, 52 for SECOM and 21 in each cervical training fold. APS combined AP declines from 0.656 to 0.620; SECOM combined AP rises from 0.051 to 0.055, close to its 0.055 test prevalence; cervical combined AP rises slightly from 0.124 to 0.130. On the cervical source, the random-forest comparator changes from 0.146 to 0.150 and remains above the granular mixture. Results differ by source and do not support adopting the indicator augmentation as a general improvement. Missingness is a possible source of label information, yet appending raw flags also changes distance dimension and geometry. Disentangling those effects requires a separate design set and further independent outcomes, rather than another adjustment on these same test partitions.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('A training-only distance audit identifies missingness signal in APS and weak median class separation in SECOM, without attributing a causal performance mechanism.','A training-only distance audit identifies missingness signal in APS and weak median class separation in SECOM, without attributing a causal performance mechanism. Fixed missing-indicator augmentation shows mixed effects on three sources and is not adopted.')
s=s.replace('The exploratory three-ball candidate did not achieve stable benefits across the additional manufacturing sources. More independent operational sources remain necessary before a general performance claim.','Neither the exploratory three-ball candidate nor fixed missing-indicator augmentation yields stable gains across the further sources. More independent operational sources remain necessary before a general performance claim.')
s=s.replace('The exploratory three-ball candidate did not achieve stable benefits across the additional manufacturing sources.','The exploratory three-ball candidate did not achieve stable benefits across the additional manufacturing sources.')
s=s.replace('More independent operational sources remain necessary before a general performance claim.','Further independent operational sources remain necessary before a general performance claim.')
s=s.replace('\\end{thebibliography}',r'\bibitem{uci_cervical} Cervical Cancer (Risk Factors) [Dataset], UCI Machine Learning Repository, ID 383, \url{https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors}.'+'\n'+r'\end{thebibliography}')
s=s.replace('\\begin{thebibliography}{13}','\\begin{thebibliography}{14}')
(p/'jifs_paper_missing_flags.tex').write_text(s)
fig,ax=plt.subplots(figsize=(8.5,3.7)); colors={'GB Combined':'#16828b','Random forest':'#b26e31'}
for i,(dataset,short) in enumerate([('APS exploratory','APS'),('SECOM exploratory','SECOM'),('Cervical biopsy held out','Cervical biopsy')]):
 for j,model in enumerate(['GB Combined','Random forest']):
  subset=d[(d.dataset==dataset)&(d.model==model)]
  b=subset[subset.variant=='Median only'].sort_values('seed').ap.to_numpy()
  f=subset[subset.variant=='Median + missing flags'].sort_values('seed').ap.to_numpy()
  delta=f-b; xpos=i*2+j*.63
  ax.bar(xpos,delta.mean(),color=colors[model],width=.54)
  ax.scatter(xpos+np.linspace(-.12,.12,len(delta)),delta,color='#172a35',s=13,zorder=3)
ax.axhline(0,color='#334',lw=1);ax.set(xticks=[.315,2.315,4.315],xticklabels=['APS','SECOM','Cervical biopsy'],ylabel='AP change from missing indicators',ylim=(-.07,.06));ax.grid(axis='y',alpha=.2)
for model in colors:ax.bar([],[],color=colors[model],label=model)
ax.legend(frameon=False,ncol=2,fontsize=8);fig.tight_layout();fig.savefig(p/'missing_flags_trial.pdf')
