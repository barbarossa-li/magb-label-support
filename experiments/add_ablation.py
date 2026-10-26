import csv,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_uci.tex').read_text()
rows=list(csv.DictReader(open(p/'uci_ablation_results.csv')))
lines=[]
for name in ['Cardio','HCV','Glass','Ionosphere']:
 vals=[]
 for method in ['Combined','Local only','Ball only']:
  x=[float(r['ap']) for r in rows if r['dataset']==name and r['method']==method]
  vals.append(f'{statistics.mean(x):.3f} ({statistics.stdev(x):.3f})')
 lines.append(name+' & '+' & '.join(vals)+r' \\')
section=r'''
\subsection{Contribution of the ball component}
To test whether the learned granular balls add information beyond labeled neighbors, the frozen score is evaluated as $q_{\rm loc}$ alone, $q_{\rm ball}$ alone, and their prespecified equal-weight combination on exactly the same UCI splits. No configuration is selected from the test results.
\begin{table*}[t]
\caption{Ablation AP, mean (sample standard deviation) across the same five UCI splits.}
\centering\small\begin{tabular}{lccc}\toprule
Dataset & Combined & Local only & Ball only\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}
\end{table*}
The ball term improves AP on Ionosphere (0.894 to 0.954), has effectively no effect on Cardio (0.918 in both), and slightly reduces AP on HCV and Glass relative to the local-only score. On Cardio, ball-only AP is 0.082, close to its positive prevalence of $176/2126\approx0.083$. Therefore, the present results do not demonstrate a general incremental benefit from the granular-ball term. This outcome motivates changes to ball construction or the aggregation rule rather than further claims about the current fixed mixture.
'''
s=s.replace(r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}',section+'\n'+r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}')
s=s.replace('The UCI evaluation adds distinct sources and a missing-value preprocessing protocol, but its adverse-class labels are classification proxies.', 'The UCI evaluation adds distinct sources and a missing-value preprocessing protocol, but its adverse-class labels are classification proxies. The ball component helps on only one of four UCI sources under the fixed mixture, so its incremental value remains unproven.')
s=s.replace('The UCI class proxy experiments show useful ranking but lower mean AP than random forest on all four sources.', 'The UCI class proxy experiments show useful ranking but lower mean AP than random forest on all four sources, and the ball component has inconsistent ablation effects.')
(p/'jifs_paper_ablation.tex').write_text(s)
