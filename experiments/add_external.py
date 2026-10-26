import csv,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_diagnostic.tex').read_text()
rows=list(csv.DictReader(open(p/'external_results.csv')))
methods=['GB-original','GB-scaled','Logistic regression','Random forest','LOF','Isolation Forest']
lines=[]
for measure,label in [('auc','ROC AUC'),('ap','AP')]:
 for i,task in enumerate(['Digits 0','Digits 1','Synthetic local']):
  vals=[]
  for method in methods:
   v=[float(r[measure]) for r in rows if r['task']==task and r['method']==method]
   vals.append(f'{statistics.mean(v):.3f} ({statistics.stdev(v):.3f})')
  lines.append((label if i==0 else '')+' & '+task+' & '+' & '.join(vals)+r' \\')
 if measure=='auc':lines.append(r'\midrule')
section=r'''
\subsection{New task evaluation without retuning}
The scale aware threshold $\tau=0.05$ and all other settings are transferred unchanged to new tasks. Two tasks use the scikit-learn handwritten digits collection, designating digit 0 or digit 1, respectively, as rare against the remaining digits. These are two tasks derived from one dataset, not two independent data sources. A third source is generated for each seed: 600 normal points around each of two Gaussian modes in ten dimensions and 100 anomalous points in a compact Gaussian group beside one normal mode (standard deviations 0.8 and 0.25, respectively; the first two normal mode coordinates are shifted by $\pm1.5$, and the rare mode by $+1.5$). The source code fixes the full generation rule. As before, each run fits on 25 rare and 75 remaining objects and tests on disjoint 10 rare and 25 remaining objects, with five seeds. These are constructed rare class tasks; the handwritten digit labels and generated group are not external field anomaly annotations. Logistic regression, random forest, LOF and Isolation Forest use exactly the settings described above.
\begin{table*}[t]
\caption{New task held out mean (sample standard deviation), with no parameter changes after the earlier diagnosis.}
\centering\small
\resizebox{\textwidth}{!}{\begin{tabular}{llcccccc}\toprule
Measure & Task & GB-original & GB-scaled & Logistic & Forest & LOF & Isolation Forest\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}}
\end{table*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_external.pdf}
\caption{Held out AP on the new tasks without parameter changes. Points are the five splits, bars their mean, and dotted lines the $10/35$ test prevalence.}\label{fig:external}
\end{figure*}
The transferred scaled method has AP 0.300 on digit 0, 0.185 on digit 1 and 0.173 on the synthetic local task. ROC AUC is 0.499, 0.099 and 0.000, respectively. The synthetic construction intentionally represents a dense anomalous pocket, so a rarity score built from large tolerance granules can rank its anomalies as ordinary; this interpretation is consistent with the measured reversal but is not a proof of mechanism. The labeled classifiers are substantially stronger in these tasks. Figure~\ref{fig:external} displays all individual splits. Taken together, these failures reject a broad performance claim for the present score.
'''
s=s.replace(r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}',section+'\n'+r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}')
s=s.replace('The current evidence supports continued methodological development, not a claim of superior detection.', 'New digit and dense local anomaly tasks also expose failure after scale correction. The current evidence supports redesign of the score, not a claim of superior detection.')
s=s.replace('The original score has a dimensional scale defect, and an exploratory correction improves AP while remaining below matched-label baselines.', 'The original score has a dimensional scale defect. An exploratory correction improves AP on the development datasets, remains below matched-label baselines, and fails on new tasks.')
s=s.replace('Strong performance is not consistent across the three datasets.', 'Strong performance is not consistent across the development datasets or the new tasks.')
s=s.replace('Strong performance is not consistent across the three datasets; the current evidence', 'Strong performance is not consistent across datasets; the current evidence')
s=s.replace('The study documents both the theoretical model and its present empirical limitations.', 'Transfer to handwritten digit tasks and a generated dense local anomaly task reveals additional failures. The study documents both the theoretical model and its empirical limitations.')
(p/'jifs_paper_external.tex').write_text(s)
