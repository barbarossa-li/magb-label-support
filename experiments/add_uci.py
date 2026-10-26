import csv,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_redesigned.tex').read_text()
rows=list(csv.DictReader(open(p/'uci_results.csv')))
manifest=list(csv.DictReader(open(p/'uci_manifest.csv')))
methods=['New GB','Random forest','Logistic','kNN-label','LOF','Isolation Forest']
lines=[]
for metric,label in [('auc','ROC AUC'),('ap','AP')]:
 for j,name in enumerate(['Cardio','HCV','Glass','Ionosphere']):
  vals=[]
  for method in methods:
   v=[float(r[metric]) for r in rows if r['dataset']==name and r['method']==method]
   vals.append(f'{statistics.mean(v):.3f} ({statistics.stdev(v):.3f})')
  lines.append((label if j==0 else '')+' & '+name+' & '+' & '.join(vals)+r' \\')
 if metric=='auc':lines.append(r'\midrule')
feature_lines=[]
for r in manifest:
 feature_lines.append(f"{r['dataset']} & {r['n']} & {r['features']} & {r['positive']} & {int(r['n'])-int(r['positive'])} & {r['missing_cells']} \\")
section=r'''
\section{UCI dataset validation at original prevalence}
A further evaluation uses four distinct UCI sources not used when designing $S_{\rm new}$. Their target mappings were fixed from dataset descriptions before scores were inspected. In Cardiotocography (ID 193), fetal state \texttt{NSP=3} is positive and both normal and suspect states are negative; the second target \texttt{CLASS} is excluded from predictors \cite{uci_cardio}. In HCV (ID 571), hepatitis, fibrosis and cirrhosis are positive, whereas donor and suspect-donor records are negative; ID is removed and sex is binary encoded \cite{uci_hcv}. In Glass (ID 42), type 7 is the designated rare class and the sample identifier is removed \cite{uci_glass}. In Ionosphere (ID 52), the \texttt{bad} radar return is positive \cite{uci_iono}. These labels operationalize a rare or adverse class, not externally adjudicated point anomalies. In particular, the Ionosphere positive class is relatively common.
\begin{table*}[t]
\caption{UCI sources after the fixed label mapping; missing cells count excludes removed ID columns and target fields.}
\centering\small\begin{tabular}{lrrrrr}\toprule
Dataset & Objects & Features & Positives & Negatives & Missing cells\\\midrule
'''+ '\n'.join(feature_lines)+r'''
\bottomrule\end{tabular}
\end{table*}
For each source, a stratified shuffle split with 30\% test objects is repeated five times (random state 20260928). The original positive prevalence is preserved within sampling variability. All missing numerical values are filled using the training median; constant columns remain zero after min-max scaling fitted on training alone. The target and any ID column are excluded. All benchmark parameters remain as stated above. A distance weighted $k=15$ label-informed kNN classifier is added to assess the contribution of the ball posterior beyond a local neighborhood rule. ROC AUC, AP and precision in the top $k$ where $k$ is the test positive count are calculated using held out labels. Repeated splits overlap, so standard deviations are descriptive and should not be treated as independent confidence intervals.
\begin{table*}[t]
\caption{UCI held out mean (sample standard deviation) across five stratified splits at original prevalence.}
\centering\small\resizebox{\textwidth}{!}{\begin{tabular}{llcccccc}\toprule
Measure & Dataset & New GB & Forest & Logistic & kNN-label & LOF & Isolation\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}}
\end{table*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_uci_ap.pdf}
\caption{Five test split AP values and their mean on each UCI source. Dotted lines indicate the source-specific test prevalence.}\label{fig:uci_ap}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_uci_roc.pdf}
\caption{Mean held out ROC curves for the redesigned score and three label-informed baselines on the UCI sources.}\label{fig:uci_roc}
\end{figure*}
The new score achieves mean AP 0.918 (Cardio), 0.720 (HCV), 0.932 (Glass) and 0.954 (Ionosphere). The random forest has higher mean AP on every source: 0.974, 0.925, 0.973 and 0.966, respectively. The largest gap appears on HCV. The new score and label informed kNN are close on Cardio, HCV and Glass, implying that the present evidence does not isolate a large gain from the ball posterior. As shown in Figures~\ref{fig:uci_ap} and \ref{fig:uci_roc}, the method is effective at ranking the chosen classes but is not the best supervised method tested.
'''
s=s.replace(r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}',section+'\n'+r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}')
s=s.replace('Five splits overlap, and only ten rare objects appear in each test set.', 'The original small constructed tasks have only ten rare objects per test set; five UCI splits also overlap.')
s=s.replace('The held out extension and scaling need further validation on independently annotated anomaly datasets, including missing values and larger sample sizes.', 'The UCI evaluation adds distinct sources and a missing-value preprocessing protocol, but its adverse-class labels are classification proxies. Independent anomaly annotations and additional statistical comparisons remain necessary.')
s=s.replace('Independent, externally annotated anomaly datasets remain necessary before a journal-level performance claim.', 'The UCI class proxy experiments show useful ranking but lower mean AP than random forest on all four sources. Independently annotated anomaly datasets remain necessary before a journal-level performance claim.')
s=s.replace('A subsequently fixed granular label-support score performs well on four new class tasks, with remaining gaps against supervised baselines.', 'A subsequently fixed granular label-support score performs well on four new class tasks and four distinct UCI sources, with remaining gaps against supervised baselines.')
needle=r'\end{thebibliography}'
bib=r'''\bibitem{uci_cardio} D. Campos and J. Bernardes, Cardiotocography [Dataset], UCI Machine Learning Repository, 2000, doi:10.24432/C51S4N.
\bibitem{uci_hcv} R. Lichtinghagen, F. Klawonn and G. Hoffmann, HCV data [Dataset], UCI Machine Learning Repository, 2020, doi:10.24432/C5D612.
\bibitem{uci_glass} B. German, Glass Identification [Dataset], UCI Machine Learning Repository, 1987, doi:10.24432/C5WW2P.
\bibitem{uci_iono} Ionosphere [Dataset], UCI Machine Learning Repository, ID 52, https://archive.ics.uci.edu/dataset/52/ionosphere.
'''
s=s.replace(needle,bib+needle)
(p/'jifs_paper_uci.tex').write_text(s)
