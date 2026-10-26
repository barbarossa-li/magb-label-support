from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_aps_operational.tex').read_text()
a=pd.read_csv(p/'aps_official_test_results.csv');a['train_n']=1500
b=pd.read_csv(p/'aps_training_size_results.csv')
d=pd.concat([a,b],ignore_index=True)
models=['Original Combined','Minority-aware Combined','Random forest']
lines=[]
for n in (1500,3000,5000):
 sub=d[d.train_n==n]
 vals=[sub[sub.model==model].ap for model in models]
 pos=int(sub.train_positive.iloc[0])
 lines.append(f'{n:,} & {pos} & '+' & '.join(f'{v.mean():.3f} ({v.std():.3f})' for v in vals)+r' \\')
section=r'''
\subsection{Sensitivity to labeled training-set size}
To examine the small labeled training budget, we increased the training draw to 3,000 and 5,000 examples while preserving official-training prevalence: each draw contains 50 or approximately 83 positives. The same seeds 110, 211 and 312 and official 16,000-example test partition were used; imputation, scaling, all model settings and the $b=5$ stopping rule are unchanged. Stratified draws for different sizes overlap and reuse the same test data, so between-size differences are descriptive, not independent significance tests.
\begin{table*}[t]
\caption{APS official-test AP versus stratified training budget, mean (sample standard deviation) across three training draws. Models within each draw share exactly the same training labels.}\label{tab:apssize}
\centering\small\begin{tabular}{rcccc}\toprule
Training size & Positive cases & Original combined & Minority-aware combined & Random forest\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.77\textwidth]{aps_size_ap.pdf}
\caption{Mean official-test AP across three stratified training draws at each size; error bars show descriptive sample standard deviations. The same official test set is reused.}\label{fig:apssize}\end{figure*}
The minority-aware combination increases mean AP from 0.646 to 0.669 and 0.684 across the three budgets; the original combination reaches 0.595, 0.635 and 0.665. Although the modified rule remains ahead of the original on AP for every size, its incremental gain shrinks from 0.051 to 0.034 and 0.019. Random forest improves from 0.725 to 0.804 and 0.832; its AP advantage over the modified score is 0.079, 0.135 and 0.148, respectively. Ball-only AP for the modified stop is 0.595, 0.583 and 0.552, which does not improve with more training records; the original ball-only AP remains near test prevalence at all three sizes. Thus more labeled observations improve the combination, but do not close the supervised baseline gap. The quadratic training distance computation limits this study to 5,000 examples, and full 60,000-example training is not evaluated.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('The APS operational outcome is now included, but its three 25-positive training samples and single shared test partition cannot establish a general advantage. Additional operational sources and statistical comparisons remain necessary.','The APS operational outcome and training-size study are now included, but each setting uses just three overlapping draws and one shared test partition. Increasing the training budget to 5,000 examples narrows the modified-versus-original AP gain while increasing the random forest advantage. Additional operational sources and statistical comparisons remain necessary.')
s=s.replace('On the separately held-out operational APS component-failure task, the rule improves AP from 0.595 to 0.646 using 1,500 training cases, while a matched random forest attains 0.725. More independently sourced operational labels and supervision-matched comparisons remain necessary before a general performance claim.','On the separately held-out operational APS component-failure task, the rule improves AP from 0.595 to 0.646 using 1,500 training cases, while a matched random forest attains 0.725. At 5,000 training cases their respective AP values are 0.665, 0.684 and 0.832. The AP advantage of the revised stopping rule therefore decreases as the supervised baseline advantage increases. More independent operational sources remain necessary before a general performance claim.')
s=s.replace('while a matched random forest remains stronger on APS. The study documents','while a matched random forest remains stronger across three APS training budgets. The study documents')
(p/'jifs_paper_aps_four_authors.tex').write_text(s)
fig,ax=plt.subplots(figsize=(7.4,3.8))
for model,color,marker in [('Original Combined','#9ba5b2','s'),('Minority-aware Combined','#008783','o'),('Random forest','#bb6022','^')]:
 v=d[d.model==model].groupby('train_n').ap.agg(['mean','std']);ax.errorbar(v.index,v['mean'],yerr=v['std'],marker=marker,capsize=3,linewidth=2,color=color,label=model)
ax.set(xlabel='Training examples from official partition',ylabel='Average precision on official test',xticks=[1500,3000,5000],ylim=(.55,.9))
ax.grid(axis='y',alpha=.22);ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(p/'aps_size_ap.pdf')
