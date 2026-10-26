from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_ablation.tex').read_text()
s=s.replace('Split a ball if $p(G)<\\theta$, provided each child contains at least five objects.', 'Split a ball if $p(G)<\\theta$, provided each child contains at least five objects.')
needle='\\FloatBarrier\n\\section{Discussion and limitations}'
d=pd.read_csv(p/'odds_holdout_results.csv')
lines=[]
for dataset in ['Thyroid','Satimage-2']:
 for component in ['Combined','Local only','Ball only']:
  vals=[d[(d.dataset==dataset)&(d.stop==stop)&(d.component==component)].ap for stop in ['Original','Minority-aware']]
  lines.append(f'{dataset} & {component} & {vals[0].mean():.3f} ({vals[0].std():.3f}) & {vals[1].mean():.3f} ({vals[1].std():.3f}) \\\\')
section=r'''
\subsection{Minority-aware granular ball stopping and source-held-out checks}
The Cardio ablation revealed a mechanical degeneracy of the original purity stopping condition. Because its majority-class fraction is $1950/2126\approx0.917>\theta=0.9$, a mixed root ball can meet the purity threshold and remain unsplit. This observation motivated exactly one modification to the ball construction. With $n_-(G)=\min_{t\in\{0,1\}}|G\cap D_t|$ and fixed $b=5$, retain a mixed ball at the purity threshold only when $n_-(G)\leq b$:
\begin{equation}
 \operatorname{stop}_{\rm minority}(G)=\bigl[p(G)\geq\theta\ \land\ n_-(G)\leq b\bigr]\ \lor\ |G|<10.
\end{equation}
The existing child-size rule (at least five objects per child), density center, score weights and $k=15$ are unchanged. This is a label-assisted stopping condition. The value $b=5$ was fixed using the four previously inspected UCI sources; they are development data for this modification. On these sources, the old and modified ball-only AP respectively are Cardio 0.082 and 0.810, HCV 0.467 and 0.563, Glass 0.922 and 0.922, Ionosphere 0.943 and 0.946. Combined AP respectively is 0.918 and 0.917, 0.720 and 0.750, 0.932 and 0.932, 0.954 and 0.955. Thus removing the degenerate ball does not itself guarantee improved combined ranking.

We then evaluated the already fixed rule on two additional ODDS sources, Thyroid ($n=3772$, 93 designated positives, six features) and Satimage-2 ($n=5803$, 71 designated positives, 36 features) \cite{odds}. Three stratified 70/30 splits use fixed random state 20260928. Training is stratified downsampled to 1500 objects per split to bound the quadratic distance computation; test objects retain their natural prevalence. Median imputation and min-max scaling are fitted on training data only. Both stopping conditions use precisely the same splits. AP is evaluated solely on held-out labels. Each split contains 28 or 21 positives in the Thyroid or Satimage-2 test set, respectively; repeated test sets overlap and the deviations below are descriptive.
\begin{table*}[t]
\caption{Untouched-source ODDS checks: held-out AP, mean (sample standard deviation) over three splits. The label definitions are repurposed classification labels, not separately annotated anomaly events.}\label{tab:odds}
\centering\small\begin{tabular}{llcc}\toprule
Source & Component & Original stop & Minority-aware stop\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}
\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.76\textwidth]{odds_ap_comparison.pdf}
\caption{Held-out AP across three splits on two ODDS sources. Dots are split results and horizontal bars indicate their mean; test prevalence is 0.025 for Thyroid and 0.012 for Satimage-2.}\label{fig:oddsap}\end{figure*}
The revised combined score gains 0.039 AP on Thyroid and 0.020 on Satimage-2 relative to the original stopping rule. Its ball-only AP increases sharply on both sources, while its local-only scores are identical by design. ODDS Thyroid takes hyperfunction from an original thyroid classification dataset, and Satimage-2 selects and downsamples a land-cover class \cite{odds}. These source-held-out checks are stronger evidence for the ball mechanism than the development ablation, but are not evidence of independently adjudicated field anomalies. Operational labels, such as the original component-failure outcome in the UCI APS Failure at Scania Trucks dataset, are a more appropriate future domain test \cite{uci_aps}; its substantial missingness requires a separately prespecified preprocessing protocol.

'''
s=s.replace(needle,section+needle)
s=s.replace('The ball component helps on only one of four UCI sources under the fixed mixture, so its incremental value remains unproven. Independent anomaly annotations and additional statistical comparisons remain necessary.','A minority-aware stopping condition repairs the Cardio root-ball degeneracy and improves combined AP on two untouched ODDS classification-derived anomaly benchmarks. These three-split checks are small and do not isolate a broad advantage over supervision-matched classifiers. Operational anomaly annotations and additional statistical comparisons remain necessary.')
s=s.replace('The UCI class proxy experiments show useful ranking but lower mean AP than random forest on all four sources, and the ball component has inconsistent ablation effects. Independently annotated anomaly datasets remain necessary before a journal-level performance claim.','The original UCI class proxy experiments show useful ranking but lower mean AP than random forest on all four sources. A minority-aware ball stopping rule improves ball-only AP on development sources and improves combined AP on two further ODDS sources (Thyroid: 0.827 to 0.866; Satimage-2: 0.938 to 0.958). Their labels originate from classification problems. Independently annotated operational anomaly datasets and comparisons with matched supervised baselines remain necessary before a general performance claim.')
s=s.replace('\\end{thebibliography}',r'\bibitem{odds} S. Rayana, ODDS Library: Outlier Detection Datasets, Stony Brook University, https://odds.cs.stonybrook.edu/. Accessed 2026.'+'\n'+r'\bibitem{uci_aps} APS Failure at Scania Trucks [Dataset], UCI Machine Learning Repository, ID 421, https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks.'+'\n'+r'\end{thebibliography}')
s=s.replace('The study documents the original theory, a redesigned score, and the limits of the current evidence.','A minority-aware split repairs a degeneracy of the ball component and improves held-out average precision on two additional classification-derived ODDS datasets. The study documents the original theory, the revised score, and the limits of these labels.')
(p/'jifs_paper_minority_odds.tex').write_text(s)
fig,ax=plt.subplots(figsize=(8,3.4))
colors={'Original':'#aeb7c2','Minority-aware':'#167c80'}
for i,dataset in enumerate(['Thyroid','Satimage-2']):
 for j,stop in enumerate(['Original','Minority-aware']):
  vals=d[(d.dataset==dataset)&(d.stop==stop)&(d.component=='Combined')].sort_values('seed').ap.to_numpy()
  xx=i*2+j*.7
  ax.scatter([xx]*len(vals),vals,color=colors[stop],s=27,zorder=3,alpha=.85)
  ax.plot([xx-.19,xx+.19],[vals.mean()]*2,color='#202a35',lw=2)
ax.set_xticks([.35,2.35],['Thyroid','Satimage-2']);ax.set_ylabel('Held-out average precision');ax.set_ylim(.65,1.01)
for stop in colors:ax.scatter([],[],color=colors[stop],label=stop)
ax.legend(frameon=False,ncol=2,loc='lower right');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(p/'odds_ap_comparison.pdf')
