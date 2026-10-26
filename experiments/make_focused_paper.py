from pathlib import Path
import re
p=Path(__file__).resolve().parent
source=(p/'jifs_paper_missing_flags.tex').read_text()
def between(a,b):
 return source.split(a,1)[1].split(b,1)[0]
front=r'''\documentclass[crcready]{iosart2c}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage[numbers]{natbib}
\usepackage{amsmath,amssymb,booktabs,graphicx}
\usepackage{placeins,url}
\begin{document}
\begin{frontmatter}
\title{Minority-aware granular-ball label support for ranking rare outcomes in numerical decision tables}
\runningtitle{Minority-aware granular-ball label support}
\author[A]{\fnms{Chaoyang} \snm{Li}},
\author[B]{\fnms{Xiaohan} \snm{Li}},
\author[A]{\fnms{Yuxiang} \snm{Yang}\thanks{Corresponding author. Email: 592494877@qq.com}},
\author[C]{\fnms{Zhaowen} \snm{Li}\thanks{Corresponding author. Email: lzwli@ptu.edu.cn}}
\runningauthor{C. Li et al.}
\address[A]{Guangdong University of Science and Technology, Dongguan 523083, Guangdong, China. Email: lichaoyang1@gdust.edu.cn (C.L.)}
\address[B]{Faculty of Innovation Engineering, Macau University of Science and Technology, Macau, China. Email: xiaohanl06@student.must.edu.mo}
\address[C]{Fujian Key Laboratory of Financial Information Processing, Putian University, Putian, Fujian 351100, P.R. China}
\begin{abstract}
A granular-ball rough outlier score is formalized and tested on unseen objects. Its ranking is unstable when rare examples form compact groups. We therefore study a distinct, label-assisted score that averages a distance-weighted neighbor label rate with the Gaussian-weighted posterior of density-based granular balls. The usual majority-purity stopping rule collapses an imbalanced training set into one ball; a fixed minority-aware stopping condition continues splitting when more than five minority examples remain. After this rule was designed on four UCI class tasks, mean average precision (AP) increased from 0.827 to 0.866 on ODDS Thyroid and from 0.938 to 0.958 on ODDS Satimage-2. On the official Scania APS component-failure test set, using 1,500 labeled training observations, mean AP increased from 0.595 to 0.646; a matched random forest reached 0.725. At 5,000 training observations, these AP values were 0.665, 0.684, and 0.832. Diagnostics show that the revised kernel still distributes weight over most fitted balls. Predefined three-ball truncation and missing-indicator augmentations produced inconsistent or negative effects on further sources and were not adopted. The method predicts designated rare outcomes using training labels; general superiority in anomaly detection is not established.
\end{abstract}
\begin{keyword} granular-ball computing \sep rough sets \sep rare class ranking \sep label-assisted detection \sep held-out evaluation
\end{keyword}
\end{frontmatter}
\section{Introduction}
Density-based granular balls and rough approximations provide two descriptions of a numerical decision table. The earlier theoretical construction scores granules using neighborhood size and approximation accuracy; it requires an explicit out-of-sample protocol before its ranking can be assessed \cite{zhao}. We give its definitions and study an independent, label-assisted score suited to ranking a specified rare class. Label supervision is essential: this task differs from unsupervised point anomaly detection. Our main methodological change addresses a failure of majority-purity stopping when positive examples are scarce. We distinguish development sources, previously unexamined source checks, and subsequent exploratory variants throughout. The main evaluation uses average precision (AP) at the source prevalence and matched supervised comparisons.
'''
theory='\\section{Decision table and granular balls}'+between('\\section{Decision table and granular balls}','\\section{Experiments}')
theory=theory.replace('Sort all $M=n(n-1)/2$ full attribute pairwise distances into $\\Delta^{(1)}\\leq\\cdots\\leq\\Delta^{(M)}$. Define','Let $Q_{\\delta}$ denote the empirical $\\delta$-quantile of the $M=n(n-1)/2$ full-attribute distances between distinct training objects, with linear interpolation between adjacent ordered values. Define')
theory=theory.replace('\\Delta^{(\\lceil\\delta M\\rceil)}','Q_{\\delta}(\\{\\Delta_A(o_i,o_j):i<j\\})')
theory=theory.replace('The supplied draft\'s claimed union identity for $\\overline P_\\lambda(X\\cap Y)$ is false and is not used here.','The corresponding union identity for $\\overline P_\\lambda(X\\cap Y)$ does not hold in general.')
theory=theory.replace('The source\'s granule outlierness, weight and object score are','The granule outlierness, weight and object score are')
theory=theory.replace('The binary outlier designation in the original manuscript','A binary outlier designation')
theory=theory.replace('The formula assumes observed numerical values and does not implement missingness.','The formula assumes observed numerical values; missing entries are imputed from the training partition in experiments.')
model='\\section{Minority-aware granular-ball label support}'+between('\\section{Redesigned granular label-support score}','\\subsection{Locked task validation}')
model=model.replace('The failure on compact anomalies suggests that granule size alone cannot determine whether an object belongs to the designated rare class.','Pilot held-out tests of the rough score gave mean ROC AUCs 0.518 on Iris, 0.771 on Wine, and 0.486 on Breast Cancer; a dense synthetic rare cluster was ranked poorly. Granule size alone therefore cannot reliably identify a designated rare class.')
model=model.replace('The coefficients $k=15$ and $1/2$ were fixed before the new task run, without a search over the validation results.','The coefficients $k=15$ and $1/2$ were fixed before the initial four-source UCI run.')
stop=r'''
\subsection{Minority-aware stopping}
The usual condition $p(G)\geq\theta$ can retain an imbalanced mixed root as a single ball: in the Cardiotocography development source, its majority fraction is $1950/2126=0.917>\theta=0.9$. Set $n_-(G)=\min_{t\in\{0,1\}}|G\cap D_t|$ and fix $b=5$. The revised stopping condition is
\begin{align}
 \operatorname{stop}_{\rm minority}(G)={}&[p(G)\geq\theta\ \land\ n_-(G)\leq b]\notag\\
 &\lor\ |G|<10.
\end{align}
A split is allowed only when both resulting children have at least five objects. The rule can therefore retain impure, unsplittable balls and does not guarantee a minimum terminal purity. Density, centers, posterior smoothing, $k=15$, and the equal score weights remain fixed. The minority threshold was motivated and fixed on the four UCI development sources below; those four sources are not independent validation of this modification.
'''
protocol=r'''
\section{Experimental protocol}
All preprocessing parameters, density estimates, labels used for splitting, centers, and posteriors are fitted on the training partition only. Numerical missing entries receive a training median; min--max scaling is fitted on training and clips test values to the training range in the industrial tasks. Class identifiers and other outcome columns are excluded from predictors. Mean AP and ROC AUC use held-out labels; precision among the first $k$ predictions uses a fixed $k$ stated per dataset. Overlapping repeated splits yield descriptive standard deviations, not independent confidence intervals. LOF and Isolation Forest are unsupervised context; labeled $k$NN and random forest provide comparisons with matched access to training labels. The train-distance matrix costs $O(n^2m)$ in time and $O(n^2)$ in memory, motivating the stated training caps.
\subsection{Four UCI development sources}
We used Cardiotocography (ID 193, positive \texttt{NSP=3}, excluding the secondary \texttt{CLASS} target), HCV (ID 571, hepatitis/fibrosis/cirrhosis versus donor and suspected-donor classes, removing ID), Glass (ID 42, type 7 versus other types, removing sample ID), and Ionosphere (ID 52, \texttt{bad} versus \texttt{good}) \cite{uci_cardio,uci_hcv,uci_glass,uci_iono}. These tasks discriminate designated classes, rather than externally adjudicated point anomalies. Five 70/30 stratified splits at random state 20260928 were inspected before specifying the minority-aware stop. For the original combined score, development APs were 0.918, 0.720, 0.932 and 0.954, respectively; random forest APs were 0.974, 0.925, 0.973 and 0.966. Under the revised stop, combined APs were 0.917, 0.750, 0.932 and 0.955. The Cardiotocography ball-only AP moved from 0.082 to 0.810, while its combined AP did not improve. These sources motivate the correction but cannot confirm a generalized performance claim.
\begin{figure*}[t]\centering\includegraphics[width=.85\textwidth]{fig_uci_ap.pdf}
\caption{AP on the four previously inspected UCI class tasks for the first label-support score and matched baselines. These sources were subsequently used to design the minority-aware stopping rule and are development evidence only.}\label{fig:developmentap}\end{figure*}
'''
odds=r'''
\section{Source-held-out checks}
\subsection{ODDS classification-derived outlier labels}
Two further ODDS sources were not used to construct the stopping modification: Thyroid (3,772 objects, 93 positives, 6 attributes) and Satimage-2 (5,803 objects, 71 positives, 36 attributes) \cite{odds}. Three 70/30 stratified splits with random state 20260928 were used. For both sources, the training portion was stratified downsampled to 1,500 to bound pairwise-distance computation, while the full test portion retained its prevalence. All method settings were fixed before their scores were inspected.
\begin{table*}[t]\caption{ODDS held-out AP, mean (sample standard deviation) over three overlapping splits.}\label{tab:focusedodds}
\centering\small\begin{tabular}{llcc}\toprule
Source & Component & Original stop & Revised stop\\\midrule
Thyroid & Combined & 0.827 (0.050) & 0.866 (0.007)\\
Thyroid & Ball only & 0.024 (0.001) & 0.778 (0.070)\\
Satimage-2 & Combined & 0.938 (0.019) & 0.958 (0.025)\\
Satimage-2 & Ball only & 0.015 (0.001) & 0.937 (0.025)\\
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.76\textwidth]{odds_ap_comparison.pdf}
\caption{ODDS held-out AP for each of the three test splits; dots denote splits and bars show their means.}\label{fig:focusedodds}\end{figure*}
Thyroid designates an original thyroid classification category as an outlier; Satimage-2 downsamples a land-cover category. Both results support repair of the root-ball degeneracy, but neither source provides independently adjudicated anomaly events.
\subsection{Operational APS component failures}
APS Failure at Scania Trucks (UCI ID 421) distinguishes failure of one specified air-pressure-system component from failures of other truck components; the negative class is not healthy trucks \cite{uci_aps}. Its official training portion has 60,000 examples with 1,000 positives; its separate official test portion has 16,000 examples with 375 positives. The minority-aware rule and its $b=5$ threshold were fixed before the first APS test run. We drew 1,500 stratified training examples (25 positives) from the official training portion with seeds 110, 211 and 312, then scored all 16,000 official test examples each time. The fixed supervised random-forest comparator has 100 trees and minimum leaf size two; all methods within a draw use the same labeled examples. Random AP is 0.0234.
\begin{table*}[t]\caption{APS official-test results, mean (sample standard deviation) over three training draws. P@375 is precision in the first 375 test ranks.}\label{tab:focusedaps}
\centering\small\begin{tabular}{lccc}\toprule
Method & ROC AUC & AP & P@375\\\midrule
Original combined & 0.908 (0.007) & 0.595 (0.006) & 0.622 (0.011)\\
Minority-aware combined & 0.984 (0.002) & 0.646 (0.015) & 0.607 (0.002)\\
Minority-aware ball only & 0.983 (0.002) & 0.595 (0.006) & 0.563 (0.005)\\
Random forest & 0.984 (0.003) & 0.725 (0.009) & 0.668 (0.048)\\
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.76\textwidth]{aps_pr_official.pdf}
\caption{Official APS test precision--recall curves for the first prespecified training draw; Table~\ref{tab:focusedaps} summarizes all three draws.}\label{fig:focusedapspr}\end{figure*}
The revised mixture raises mean AP by 0.051 and ROC AUC by 0.076 relative to the original stop, but slightly lowers P@375 and does not surpass the matched random forest. The three draws reuse the same official test partition, and 25 positive training records per draw limit precision.
\subsection{Labeled budget and ball mechanism}
We also examined 3,000 and 5,000 stratified training records from the official APS training portion with the same three seeds and entire official test set. These larger-budget checks follow the first APS evaluation and are exploratory. Each training size contains approximately 50 or 83 positive records. The original stopping rule still retains a single root ball in every draw. For normalized ball weights $w_G(z)=K_G(z)/\sum_HK_H(z)$, define effective kernel support
\begin{equation}N_{\rm eff}(z)=\left(\sum_Gw_G(z)^2\right)^{-1}.\end{equation}
The table reports the mean of within-test median effective supports over the three draws.
\begin{table*}[t]\caption{APS official-test AP and mechanism versus labeled training budget, mean across three overlapping draws; deviations in parentheses for AP.}\label{tab:focusedsize}
\centering\small\begin{tabular}{rcccccc}\toprule
Train & Original & Revised & Forest & Revised balls & Effective balls & Ball-only AP\\\midrule
1,500 & 0.595 (0.006) & 0.646 (0.015) & 0.725 (0.009) & 10.0 & 8.9 & 0.595\\
3,000 & 0.635 (0.009) & 0.669 (0.006) & 0.804 (0.003) & 17.7 & 16.0 & 0.583\\
5,000 & 0.665 (0.038) & 0.684 (0.029) & 0.832 (0.016) & 27.3 & 23.5 & 0.552\\
\bottomrule\end{tabular}\end{table*}
\begin{figure*}[t]\centering\includegraphics[width=.76\textwidth]{aps_size_ap.pdf}
\caption{Official APS test AP across three overlapping training draws at each budget; error bars are descriptive standard deviations.}\label{fig:focusedsize}\end{figure*}
The mean revised-versus-original AP gain shrinks from 0.051 to 0.019 as the labeled budget increases; the forest lead over the revision grows from 0.079 to 0.148. Effective kernel support approaches the number of balls, consistent with diffuse aggregation. This association does not establish that diffuse weights cause the AP trend.
'''
exploration=r'''
\section{Exploratory variants and limitations}
An exploratory attempt to retain only the three largest ball-kernel weights was fixed after inspecting APS kernel diagnostics. On UCI SECOM, the earliest 70\% of 1,567 timestamped manufacturing observations (78 failures) formed training and the latest 30\% (26 failures) formed testing; combined AP was 0.051 for global weighting, 0.057 for three-ball weighting, and 0.055 for forest, near the 0.055 test prevalence \cite{uci_secom}. On UCI Steel Plates Faults, \texttt{Pastry} versus six other fault types (158 of 1,941 objects) yielded AP 0.557 for global weighting, 0.527 for three-ball weighting, and 0.644 for forest over five overlapping 70/30 stratified splits \cite{uci_steel}. These outcomes do not justify adopting three-ball truncation. A training-only feature audit found 122 constant columns after SECOM imputation and higher missingness among APS positives, but it did not establish a causal source of model error.

A second fixed candidate appended binary missingness indicators for original attributes with at least 5\% missing training entries. On already inspected APS and SECOM test partitions, mixture AP changed from 0.656 to 0.620 and from 0.051 to 0.055, respectively. UCI Cervical Cancer (Risk Factors) provided a new biopsy-outcome source: we excluded concurrent screening targets and four diagnostic-history columns, leaving 28 risk factors; five overlapping stratified splits (about 17 test positives each) yielded mean mixture AP 0.124 without indicators and 0.130 with them, versus forest 0.146 and 0.150 \cite{uci_cervical}. This modest, source-dependent change does not support adopting the candidate. The biopsy task is not a clinically validated screening tool, and these outcome labels are not independently adjudicated point anomalies. The alternative experiments were evaluated sequentially, so source selection and interpretation are exploratory. Reusing or overlapping test partitions, source label heterogeneity, small positive counts, and the 5,000-case cap due to quadratic training distances restrict generalization.
\section{Conclusion}
We formalized a granular-ball rough score and showed a failure mode of majority-purity stopping for rare classes. A distinct, supervised neighborhood-and-ball posterior with a fixed minority-aware stopping rule repairs its single-ball degeneracy. On two untouched classification-derived ODDS sources, and in the first official APS test, the revised rule improved mean AP over the original stop; a supervision-matched random forest remained stronger on APS. Larger APS training draws narrowed the stop-rule gain while increasing the forest gap. Neither subsequent locality nor missingness variants delivered stable gains. The present evidence supports a specific correction to ball construction, not broad anomaly-detection superiority. Further independently sourced operational outcomes and scalable ball fitting are needed before a general performance claim.
\section*{Acknowledgment}
This work is supported by the National Natural Science Foundation of China (11971420).
'''
bib='\\begin{thebibliography}{14}'+between('\\begin{thebibliography}{14}','\\end{thebibliography}')+'\\end{thebibliography}\n\\end{document}\n'
bib=bib.replace('\\bibitem{draft} Supplied manuscript, ``Outlier detection based on granular-ball computing using distance,\'\' unpublished working draft, 2026.\n','')
(p/'jifs_paper_focused.tex').write_text(front+theory+model+stop+protocol+odds+exploration+bib)
