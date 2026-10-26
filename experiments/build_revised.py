import csv, statistics
from pathlib import Path
p=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'heldout_results.csv')))
methods=['GB-rough','GB-no-drop','LOF','Isolation Forest','kNN-10']
names=['Iris','Wine','Breast cancer']
def table(metric):
 out=[]
 for name in names:
  cells=[]
  for method in methods:
   vals=[float(r[metric]) for r in rows if r['dataset']==name and r['method']==method]
   cells.append(f'{statistics.mean(vals):.3f} ({statistics.stdev(vals):.3f})')
  out.append(name+' & '+' & '.join(cells)+r' \\')
 return '\n'.join(out)
head=r'''\documentclass[crcready]{iosart2c}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage[numbers]{natbib}
\usepackage{amsmath,amssymb,booktabs,graphicx}
\begin{document}
\begin{frontmatter}
\title{Granular ball rough approximations for label assisted anomaly ranking in numerical decision tables}
\runningtitle{Granular ball rough approximations for anomaly ranking}
\author[A]{\fnms{Xiaohan} \snm{Li}\thanks{Faculty of Innovation Engineering, Macau University of Science and Technology, Macau, China. Email: xiaohanl06@student.must.edu.mo}},
\author[B]{\fnms{Yuxiang} \snm{Yang}\thanks{Guangdong University of Science and Technology, Dongguan 523083, Guangdong, China. Corresponding author. Email: 592494877@qq.com}}
\runningauthor{Li and Yang}
\address[A]{Faculty of Innovation Engineering, Macau University of Science and Technology, Macau, China}
\address[B]{Guangdong University of Science and Technology, Dongguan 523083, Guangdong, China}
\begin{abstract}
An anomaly ranking score is investigated using density based granular balls and neighborhood rough approximations. The score integrates single attribute neighborhood size, approximation accuracy on complementary attributes, and leave one attribute out stability. The original theoretical construction is made executable by specifying degenerate splits and undefined ratios. Training labels guide ball purity; an extension scores held out objects without using their labels. In five stratified subsamples of each of three numerical datasets, the proposed score obtains held out mean ROC AUCs of 0.518, 0.771 and 0.486 on Iris, Wine and Breast Cancer, respectively. Four figures report ROC and precision recall curves, top k coverage, and parameter sensitivity. Stronger unsupervised baselines on two datasets and the sensitivity of conclusions to the evaluation protocol limit claims of superiority. The study documents both the theoretical model and its present empirical limitations.
\end{abstract}
\begin{keyword} granular ball computing \sep rough sets \sep anomaly ranking \sep numerical decision table \sep held out evaluation
\end{keyword}
\end{frontmatter}
\section{Introduction}
Anomaly detection ranks unusual observations for inspection. Granular computing describes a dataset through groups of objects; rough approximations indicate whether neighborhoods lie wholly or partly within a target granule. Zhao et al. combined rough set theory and granular computing for incomplete numerical information systems and evaluated twelve datasets \cite{zhao}. The supplied theoretical manuscript instead builds density based granular balls from normalized numerical distance and proposes a score over single attribute tolerance classes \cite{draft}. It has no completed experimental evaluation. This article makes that construction precise, supplies an out of sample extension and studies its behavior against established novelty detectors. Since ball purity uses training labels, the proposed procedure is explicitly label assisted.

\section{Decision table and granular balls}
Let $O=\{o_1,\ldots,o_n\}$, $A=\{a_1,\ldots,a_m\}$ and $d:O\to\{0,1\}$. The decision classes are $D_t=\{o\in O:d(o)=t\}$, with $O/d=\{D_0,D_1\}$. For numerical attribute $a$, define
\begin{equation}x_a(o)=\frac{a(o)-\min_{u\in O}a(u)}{\max_{u\in O}a(u)-\min_{u\in O}a(u)}.\end{equation}
A constant attribute is assigned zero. For $P\subseteq A$ the distance and tolerance class are
\begin{align}
\Delta_P(o,o')&=\frac{1}{m}\sum_{a\in P}|x_a(o)-x_a(o')|,\\
N_P^\lambda(o)&=\{o':\Delta_P(o,o')\leq\lambda\}.
\end{align}
The fixed denominator $m=|A|$ implies $N_Q^\lambda(o)\subseteq N_P^\lambda(o)$ whenever $P\subseteq Q$. This relation is reflexive and symmetric. A denominator $|P|$ would invalidate this inclusion in general. The formula assumes observed numerical values and does not implement missingness.

Sort all $M=n(n-1)/2$ full attribute pairwise distances into $\Delta^{(1)}\leq\cdots\leq\Delta^{(M)}$. Define
\begin{align}
d_c^\delta&=\max\{\Delta^{(\lceil\delta M\rceil)},10^{-9}\},\\
\rho^\delta(o)&=\sum_{o'\in O}\exp\!\left[-\left(\frac{\Delta_A(o,o')}{d_c^\delta}\right)^2\right].
\end{align}
For a current ball $G\subseteq O$, set $c_G=\arg\max_{o\in G}\rho^\delta(o)$ and $r_G=|G|^{-1}\sum_{o\in G}\Delta_A(o,c_G)$. Its children are
\begin{align}
G_1&=\{o\in G:\Delta_A(o,c_G)\leq r_G\},\\
G_2&=\{o\in G:\Delta_A(o,c_G)>r_G\}.
\end{align}
The purity $p(G)=\max_t|G\cap D_t|/|G|$ uses training labels. Split a ball if $p(G)<\theta$, provided each child contains at least five objects. Otherwise retain the parent. Repeated splitting yields disjoint terminal balls $\mathcal G_{\delta,\theta}$. The five object safeguard means that some terminal balls have purity below $\theta$; a guarantee that all balls exceed the threshold is not claimed. Ties in density are resolved by input order.

\section{Rough approximations and outlier score}
For target set $X\subseteq O$, ball centers $c_G$ and attribute subset $P$, define
\begin{align}
\underline P_\lambda(X)&=\{G\in\mathcal G:N_P^\lambda(c_G)\subseteq X\},\\
\overline P_\lambda(X)&=\{G\in\mathcal G:N_P^\lambda(c_G)\cap X\ne\varnothing\}.
\end{align}
These collections contain balls, whereas $X$ contains objects. The approximation accuracy is
\begin{equation}
\alpha_P(X)=\begin{cases}
|\underline P_\lambda(X)|/|\overline P_\lambda(X)|,&|\overline P_\lambda(X)|>0,\\
0,&|\overline P_\lambda(X)|=0.
\end{cases}
\end{equation}
For any nonempty $X$, $\underline P_\lambda(X)\subseteq\overline P_\lambda(X)$. If $P\subseteq Q$, the lower collections increase and the upper collections decrease; therefore $\alpha_P(X)\leq\alpha_Q(X)$ when the zero denominator convention is used. Also $\underline P_\lambda(X\cap Y)=\underline P_\lambda(X)\cap\underline P_\lambda(Y)$ and $\overline P_\lambda(X\cup Y)=\overline P_\lambda(X)\cup\overline P_\lambda(Y)$. The supplied draft's claimed union identity for $\overline P_\lambda(X\cap Y)$ is false and is not used here.

For a single feature $a$, let $g_a(o)=N_{\{a\}}^\lambda(o)$, $C_a=A\setminus\{a\}$, $s=m-1$ and $C_a^{-b}=C_a\setminus\{b\}$. The source's granule outlierness, weight and object score are
\begin{align}
D_a(g)&=1-\frac{|g|}{n(s+1)}\bigg[\alpha_{C_a}(g)\notag\\
&\quad+\sum_{b\in C_a}\frac{\alpha_{C_a^{-b}}(g)+1}{2}\bigg],\\
w_a(o)&=1-\left(\frac{|g_a(o)|}{n}\right)^{1/3},\\
S(o)&=\frac{1}{m}\sum_{a\in A}w_a(o)D_a(g_a(o)).
\end{align}
Larger $S$ signifies a higher anomaly rank. A leave one attribute out ablation uses $D_a^{(0)}(g)=1-|g|\alpha_{C_a}(g)/n$. The binary outlier designation in the original manuscript is $\Omega_\mu=\{o:S(o)>\mu\}$; the ranking experiments evaluate continuous scores without fitting $\mu$ from test labels.

\subsection{Held out extension}
Let $O_{\rm tr}$ contain $n$ training objects. Scaling, density, balls and centers are fitted using training objects and training labels only. For test object $z$, define the training restricted granule $g_a^{\rm tr}(z)=\{u\in O_{\rm tr}:\Delta_{\{a\}}(z,u)\leq\lambda\}$. Each approximation tests intersections and containments using training center neighborhoods and this granule. In the single attribute weight and degree, use $|g_a^{\rm tr}(z)|+1$ and $n+1$ to include $z$ in its own granule; $z$ is excluded from training center neighborhoods. This explicit extension applies the source score to a previously unseen object without consulting $d(z)$. Its treatment of the test object is a modeling choice requiring further study.

\section{Experiments}
\subsection{Data and protocol}
Three locally available scikit-learn datasets are used. Iris class 1, Wine class 2 and Breast Cancer class 0 are designated as the positive rare class. For each seed $0,\ldots,4$, draw 35 rare and 100 remaining class objects without replacement, allocating 25 rare and 75 remaining to training and 10 rare and 25 remaining to testing. Shuffle each split. Each training set has $n=100$ and each test set has 35 objects; test prevalence is $10/35$. The split does not use test features when fitting min-max normalization. Settings are $\delta=0.015$, $\theta=0.9$, $\lambda=0.05$, minimum child size five. Results use five overlapping resamples, so their standard deviations are descriptive rather than independent confidence intervals.

Comparators are LOF with $k=20$ in novelty mode, Isolation Forest with 100 trees, and the distance to the 10th nearest training object. Baselines use the same training features but no labels. The no-drop ablation shares all information with the proposed method. This distinction prevents a claim that the proposed method outperforms methods given equal supervision. ROC AUC, average precision (AP), and precision at 10 (P@10) use test labels only after all scores are computed. Random ranking has expected AP and P@10 around $10/35=0.286$. Sensitivity uses $\lambda\in\{0.02,0.05,0.10\}$ and $\theta\in\{0.8,0.9\}$ with all other choices fixed; this grid is descriptive and is not selected using test outcomes.

\subsection{Held out results}
'''
for metric,cap in [('auc','ROC AUC'),('ap','Average precision'),('p_at_10','Precision at 10')]:
 head+=r'''\begin{table*}[t]
\caption{'''+cap+r''', mean (sample standard deviation) over five held out splits.}
\centering\small
\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}\toprule
Dataset & GB-rough & GB-no-drop & LOF & Isolation Forest & kNN-10\\\midrule
'''+table(metric)+r'''
\bottomrule\end{tabular}}
\end{table*}
'''
head+=r'''
The proposed score is near random on Iris and Breast Cancer, while it has meaningful separation on Wine. Isolation Forest has higher mean ROC AUC and AP on Wine and Breast Cancer. The no-drop ablation changes scores only slightly. In particular, the in-sample Iris AUC of 0.838 reported in the earlier pilot becomes 0.518 in held out testing. This gap supports the need for separated evaluation.
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_roc.pdf}
\caption{Mean held out ROC curves over five splits for each dataset. The diagonal shows chance discrimination. Curves average true positive rates interpolated on a common false positive rate grid.}\label{fig:roc}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_pr.pdf}
\caption{Mean held out precision recall curves; the dotted horizontal line marks test prevalence $10/35$. AP values are reported separately in the table.}\label{fig:pr}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_topk.pdf}
\caption{Mean fraction of the ten rare class test objects recovered among the top $k$ ranked test objects.}\label{fig:topk}
\end{figure*}
Figures~\ref{fig:roc} and \ref{fig:pr} show threshold behavior beyond one summary statistic. Figure~\ref{fig:topk} describes inspection yield as the review budget grows. All lines are averages across the same five test splits; the curves do not represent an external clinical or field deployment dataset.
\subsection{Parameter sensitivity}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{fig_sensitivity.pdf}
\caption{Held out average precision across the specified neighborhood threshold and ball purity grid. The grid is analyzed without selecting a configuration from test results.}\label{fig:sensitivity}
\end{figure*}
Figure~\ref{fig:sensitivity} shows that the choice of $\lambda$ affects the score. The limited grid and the small test sets preclude claims of parameter robustness. The full run level results and sensitivity grid are distributed with the code.
\section{Discussion and limitations}
The framework uses decision labels to stop splitting balls. Thus it is a label assisted ranker, although LOF and Isolation Forest are unsupervised comparison anchors. Held out test labels are withheld during fitting, but the subsamples overlap across seeds and the test sets contain only ten positive objects. The out of sample granule extension differs from a full transductive calculation, and its calibration deserves further study. The breast cancer result is a substantial negative finding. Numerical min-max scaling is affected by extreme values, and neither missing data nor large datasets are examined. Further work should assess datasets with independent anomaly annotations, train only hyperparameter selection, alternative ball splitting safeguards, labeled baselines under matched information, computational scaling and confidence intervals across independent datasets.
\section{Conclusion}
The supplied granular ball rough set score has been formalized, tested on untouched test objects, and accompanied by ROC, precision recall, top $k$ and sensitivity figures. Strong performance is not consistent across the three datasets; the current evidence supports continued methodological development, not a claim of superior detection.
\begin{thebibliography}{9}
\bibitem{zhao} Z. Zhao, G. Yang, Z. Li and G. Yu, ``Outlier detection for incomplete real-valued data via rough set theory and granular computing,'' \emph{Journal of Intelligent \& Fuzzy Systems}, 45 (2023), 6247--6271. doi:10.3233/JIFS-230737.
\bibitem{draft} Supplied manuscript, ``Outlier detection based on granular-ball computing using distance,'' unpublished working draft, 2026.
\bibitem{lof} M. M. Breunig et al., ``LOF: Identifying density-based local outliers,'' \emph{SIGMOD}, 2000.
\bibitem{iforest} F. T. Liu, K. M. Ting and Z.-H. Zhou, ``Isolation forest,'' \emph{ICDM}, 2008.
\end{thebibliography}
\end{document}
'''
(p/'jifs_paper_revised.tex').write_text(head)
