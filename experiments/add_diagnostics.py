import csv,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'jifs_paper_revised.tex').read_text()
rows=list(csv.DictReader(open(p/'diagnostic_results.csv')))
methods=['GB-original','GB-scaled','Logistic regression','Random forest']

def tbl(metric):
 out=[]
 for dataset in ['Iris','Wine','Breast cancer']:
  vals=[]
  for method in methods:
   v=[float(r[metric]) for r in rows if r['dataset']==dataset and r['method']==method]
   vals.append(f'{statistics.mean(v):.3f} ({statistics.stdev(v):.3f})')
  out.append(dataset+' & '+' & '.join(vals)+r' \\')
 return '\n'.join(out)
addition=r'''
\subsection{Scale diagnosis and matched-label benchmarks}
The original single attribute tolerance condition is
\begin{equation}
\Delta_{\{a\}}(z,u)\leq\lambda
\quad\Longleftrightarrow\quad
|x_a(z)-x_a(u)|\leq m\lambda.
\end{equation}
For $m=30$ and $\lambda=0.05$, the right threshold is 1.5. Every pair of training objects satisfies the condition because training min-max feature values lie in $[0,1]$. Its training single attribute granule is therefore the entire training set and its weight becomes zero. Held out values can exceed that interval, so held out scores may vary slightly; this does not repair the scale issue. Iris ($m=4$) is less directly affected, but its small test set and class geometry warrant additional study.

An exploratory scale aware variant sets $g_a^{\rm scaled}(z)=\{u\in O_{\rm tr}:|x_a(z)-x_a(u)|\leq\tau\}$ with $\tau=0.05$, equivalent to threshold $\tau/m$ for the single attribute distance. The complementary subset accuracy calculations retain $\lambda=0.05$. Thus this is a changed model with two scales; the common threshold monotonicity theorem above cannot simply be asserted across its granules. Parameters were fixed for this diagnostic, not chosen by optimizing test labels. For matched label information, a logistic regression and a 300 tree random forest (minimum leaf size two) are trained on the same labeled training split. No test labels are used for their fitting.
\begin{table*}[t]
\caption{Held out mean (sample standard deviation) over five splits for the scale diagnostic and labeled benchmarks.}
\centering\small
\begin{tabular}{llcccc}\toprule
Measure & Dataset & Original & Scaled & Logistic regression & Random forest\\\midrule
'''
for i,(metric,label) in enumerate([('auc','ROC AUC'),('ap','AP')]):
 for j,line in enumerate(tbl(metric).splitlines()):
  addition+= (label if j==0 else '')+' & '+line+'\n'
 if i==0:addition+=r'\midrule'+'\n'
addition+=r'''\bottomrule\end{tabular}
\end{table*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_diagnostic.pdf}
\caption{Held out AP of the original score, exploratory scale aware score and two labeled baselines. Points show five splits; bars show their mean. The dotted line is the test prevalence.}\label{fig:diagnostic}
\end{figure*}
The scale change raises mean AP from 0.357 to 0.436 on Iris, 0.549 to 0.578 on Wine, and 0.300 to 0.752 on Breast Cancer. This is a diagnosis of a dimensional scaling defect, not an unbiased estimate of an optimized method: the variant was proposed after inspecting the original results. Both labeled baselines score higher than the revised model on these datasets. Figure~\ref{fig:diagnostic} shows individual split variability and makes the comparison visible beyond summary tables.
'''
needle=r'\section{Discussion and limitations}'
s=s.replace(needle,addition+'\n'+r'\clearpage'+'\n'+needle)
s=s.replace('The framework uses decision labels to stop splitting balls.', 'The scale diagnostic identifies a degeneracy of the original fixed threshold in high dimensions, while the proposed two scale modification changes the source model and needs a separately designed validation study. The framework uses decision labels to stop splitting balls.')
s=s.replace('Strong performance is not consistent across the three datasets; the current evidence supports continued methodological development, not a claim of superior detection.', 'Strong performance is not consistent across the three datasets. The original score has a dimensional scale defect, and an exploratory correction improves AP while remaining below matched-label baselines. The current evidence supports continued methodological development, not a claim of superior detection.')
s=s.replace('Four figures report ROC and precision recall curves, top k coverage, and parameter sensitivity.', 'Figures report ROC and precision recall curves, top k coverage, parameter sensitivity and a scale diagnostic.')
(p/'jifs_paper_diagnostic.tex').write_text(s)
