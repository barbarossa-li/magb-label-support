import csv,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_external.tex').read_text()
rows=list(csv.DictReader(open(p/'locked_validation_results.csv')))
methods=['Redesigned GB','Original GB','Scaled GB','Logistic','Forest','LOF','Isolation']
lines=[]
for metric,label in [('auc','ROC AUC'),('ap','AP')]:
 for j,task in enumerate(['Digits 2','Digits 3','Circles','Moons']):
  vals=[]
  for method in methods:
   v=[float(r[metric]) for r in rows if r['task']==task and r['method']==method]
   vals.append(f'{statistics.mean(v):.3f} ({statistics.stdev(v):.3f})')
  lines.append((label if j==0 else '')+' & '+task+' & '+' & '.join(vals)+r' \\')
 if metric=='auc':lines.append(r'\midrule')
section=r'''
\section{Redesigned granular label-support score}
The failure on compact anomalies suggests that granule size alone cannot determine whether an object belongs to the designated rare class. A new supervised score uses local training labels and class proportions of terminal granular balls. This is a new model informed by the ball construction, rather than an algebraically equivalent form of the original rough outlier factor.

Let $r(z,u)=\|x(z)-x(u)\|_2/\sqrt m$ and let $\epsilon$ be the median nearest-other-object distance in training, floored at $10^{-8}$. For the $k=15$ nearest training objects $N_k(z)$ set
\begin{equation}
q_{\rm loc}(z)=\frac{\sum_{u\in N_k(z)}\frac{d(u)}{\max\{r(z,u),\epsilon\}}}{\sum_{u\in N_k(z)}\frac{1}{\max\{r(z,u),\epsilon\}}}.
\end{equation}
For each fitted terminal ball $G$, use the observed center $c_G$, its Laplace smoothed positive rate $q_G=(|G\cap D_1|+1)/(|G|+2)$, and radius
\begin{equation}
h_G=\max\left\{\epsilon,\sqrt{|G|^{-1}\sum_{u\in G}r(u,c_G)^2}\right\}.
\end{equation}
The ball kernel and score are
\begin{align}
K_G(z)&=\exp[-r(z,c_G)^2/(2h_G^2)],\\
q_{\rm ball}(z)&=\frac{\sum_G K_G(z)q_G}{\sum_G K_G(z)},\\
S_{\rm new}(z)&=\tfrac12q_{\rm loc}(z)+\tfrac12q_{\rm ball}(z).
\end{align}
If the denominator underflows numerically, the posterior of the nearest ball is used. The local rate responds to a dense group of rare class objects; the ball term aggregates label evidence over learned granules. The score estimates class support rather than unsupervised geometric anomaly. The coefficients $k=15$ and $1/2$ were fixed before the new task run, without a search over the validation results. Training labels guide both the ball split and the score.

\subsection{Locked task validation}
The revised method was checked on the three development datasets only to confirm execution. Its unoptimized mean AP values were 0.978 (Iris), 1.000 (Wine) and 0.975 (Breast Cancer). The parameters were then frozen. New tasks designated digits 2 and 3 as rare against the other classes in the same handwritten digit source used earlier for digits 0 and 1; therefore these are unseen class tasks but not an independent source. Two new synthetic generators use noisy concentric circles ($n=1400$, factor 0.42, noise 0.10) and noisy interleaved moons ($n=1400$, noise 0.17), each augmented with six weak Gaussian noise features of standard deviation 0.13. Five fixed seeds beginning at 10200 generate samples; each split again has 25 rare and 75 remaining training objects and disjoint 10 rare and 25 remaining test objects. Rare labels are constructed from the geometric class and do not represent field anomaly annotations. All model and baseline settings remain fixed.
\begin{table*}[t]
\caption{Locked held out task results: mean (sample standard deviation) over five splits.}
\centering\small
\resizebox{\textwidth}{!}{\begin{tabular}{llccccccc}\toprule
Measure & Task & New GB & Original & Scaled & Logistic & Forest & LOF & Isolation\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}}
\end{table*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_locked_validation.pdf}
\caption{Held out AP across the locked tasks. Individual points represent five splits and horizontal bars their means; dotted lines are the $10/35$ prevalence.}\label{fig:locked}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_locked_roc.pdf}
\caption{Mean ROC curves on the locked tasks for the redesigned granular ball score, the scale corrected original score and the random forest.}\label{fig:lockedroc}
\end{figure*}
The new score obtains mean AP 1.000 and 0.949 on digits 2 and 3, and 0.824 and 0.858 on circles and moons. It exceeds the scale corrected score in all four tasks, yet random forest reaches higher AP on circles and moons; logistic regression also leads on moons. The digit tasks share a feature source previously inspected, and the geometrical labels are constructed. Thus these results demonstrate promising behavior of a clearly supervised new score under the specified split; they do not establish superiority on independently annotated anomaly benchmarks.
'''
s=s.replace(r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}',section+'\n'+r'\FloatBarrier'+'\n'+r'\section{Discussion and limitations}')
s=s.replace('The ball score should therefore be redesigned before claims of practical advantage.', 'A separately defined granular label-support score addresses these ranking failures on the locked class tasks. It is a supervised model, and its stronger results must be interpreted against label-matched baselines.')
s=s.replace('This study formalized the supplied granular ball rough score and tested it on untouched test objects with six figures. Dimensional scaling and dense local anomalies expose substantial failure modes. The exploratory correction does not solve them. The present method is not ready for a claim of superior anomaly detection.', 'This study formalized and diagnosed the supplied granular ball rough score. A new label-support model performs well on fixed digit-class and synthetic geometry tasks, but does not surpass strong supervised baselines across all tasks. Independent, externally annotated anomaly datasets remain necessary before a journal-level performance claim.')
s=s.replace('Transfer to handwritten digit tasks and a generated dense local anomaly task reveals additional failures. The study documents both the theoretical model and its empirical limitations.', 'A subsequently fixed granular label-support score performs well on four new class tasks, with remaining gaps against supervised baselines. The study documents the original theory, a redesigned score, and the limits of the current evidence.')
s=s.replace('Figures report ROC and precision recall curves, top k coverage, parameter sensitivity and a scale diagnostic.', 'Figures report ROC and precision recall curves, top k coverage, parameter sensitivity, scale diagnosis and locked task validation.')
s=s.replace('Granular ball rough approximations for label assisted anomaly ranking in numerical decision tables','Granular ball label support for rare class ranking in numerical decision tables')
s=s.replace('Granular ball rough approximations for anomaly ranking','Granular ball label support for rare class ranking')
(p/'jifs_paper_redesigned.tex').write_text(s)
