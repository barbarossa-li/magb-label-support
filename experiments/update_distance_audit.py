from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt,numpy as np
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_industrial_locality.tex').read_text();d=pd.read_csv(p/'industrial_distance_audit.csv')
lines=[]
for r in d.itertuples():
 lines.append(f'{r.dataset} & {r.missing_cell_fraction:.3f} & {r.features_missing_gt_half} & {r.constant_features} & {r.missing_only_train_auc:.3f} & {r.positive_distance_ratio:.3f} \\\\')
section=r'''
\subsection{Training-only audit of industrial feature geometry}
Because Gaussian kernels and density centers depend on scaled feature distances, we audited the same training partitions used above without consulting their test labels or fitting another score. APS uses its 1,500-object draw at seed 110, SECOM the chronological 1,096-object training portion, and steel the first 1,358-object stratified training split. Missingness is measured before training-median imputation; constant features and distances are computed after that imputation and training min--max scaling. As a descriptive gauge, $A_{\rm miss}$ is ROC AUC for each training object's raw fraction of missing attributes against its training class label; it is not a held-out prediction. The distance ratio $R_d$ divides median Euclidean distance among distinct positive training pairs by median distance between a positive and a negative training object, after division by $\sqrt m$. A ratio near one indicates limited separation in these summary distances, without excluding a nonlinear boundary.
\begin{table*}[t]\caption{Training-only industrial feature audit. ``$>50\%$ missing'' counts features with more than half of training entries missing. $A_{\rm miss}$ is an in-training descriptive score, and $R_d$ is the positive--positive versus positive--negative median distance ratio.}\label{tab:featureaudit}
\centering\small\begin{tabular}{lccccc}\toprule
Source & Missing cells & $>50\%$ missing & Constant & $A_{\rm miss}$ & $R_d$\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.85\textwidth]{industrial_distance_audit.pdf}
\caption{Train-only distribution of pairwise scaled Euclidean distances in APS, SECOM and steel. Dots denote median distances; horizontal bars span the 5th to 95th percentile of 50,000 fixed-seed training pairs. Different feature spaces preclude direct performance comparison from their absolute distances.}\label{fig:distanceaudit}\end{figure*}
In the APS development draw, 17.2\% of positive entries and 8.4\% of negative entries are missing; raw missing fraction alone yields in-training $A_{\rm miss}=0.697$. Median imputation without missingness flags discards this pattern, although a held-out benefit from flags has not been measured. SECOM has 122 constant features after imputation, and $R_d=1.000$; its pair-distance 5th and 95th percentiles are 0.128 and 0.196. This is consistent with the weak SECOM ranking on the chronological split, but neither observation proves a cause. Steel has no missing values and $R_d=0.815$, so its lower AP for three-ball truncation cannot be ascribed to missingness. A subsequent model would need a prespecified distance treatment, a separate design partition, and a new untouched source for confirmatory evaluation; these diagnostics do not justify selecting a new formula on the current test sets.

'''
s=s.replace('\\FloatBarrier\n\\section{Discussion and limitations}',section+'\\FloatBarrier\n\\section{Discussion and limitations}')
s=s.replace('The SECOM chronology may introduce distribution shift, but all compared models share the same partition.','The SECOM chronology may introduce distribution shift, but all compared models share the same partition.')
s=s.replace('Additional operational sources and statistical comparisons remain necessary.','Additional operational sources and statistical comparisons remain necessary.')
s=s.replace('A mechanism audit reveals increasingly diffuse kernel weights, and a fixed three-ball truncation fails to improve two further industrial tasks consistently.','A mechanism audit reveals increasingly diffuse kernel weights, and a fixed three-ball truncation fails to improve two further industrial tasks consistently. A training-only distance audit identifies missingness signal in APS and weak median class separation in SECOM, without attributing a causal performance mechanism.')
(p/'jifs_paper_feature_audit.tex').write_text(s)
fig,ax=plt.subplots(figsize=(8,3.5))
for i,r in enumerate(d.itertuples()):
 ax.plot([r.pair_distance_p05,r.pair_distance_p95],[i,i],color='#318294',lw=6,solid_capstyle='round')
 ax.scatter(r.pair_distance_p50,i,color='#c27427',s=65,zorder=3)
ax.set(yticks=range(3),yticklabels=d.dataset,xlim=(0,.53),xlabel='Scaled Euclidean distance between training records',ylim=(-.5,2.5));ax.invert_yaxis();ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(p/'industrial_distance_audit.pdf')
