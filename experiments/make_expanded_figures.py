"""Figures for the extended ODDS evaluation (13 sources, 10 methods).

Style matches make_focused_figures.py: small fonts, per-split dots, mean bars.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6})
df = pd.read_csv(p / 'odds_expanded_results.csv')
order = ['Thyroid', 'Satimage-2', 'Arrhythmia', 'Letter', 'Mammography', 'Musk',
         'Optdigits', 'Pendigits', 'Pima', 'Speech', 'Vertebral', 'Vowels', 'Wine']

# ---- Figure 1: per-split AP, original vs minority-aware stopping rule ----
fig, ax = plt.subplots(figsize=(6.9, 2.5))
for i, source in enumerate(order):
    for j, (method, color) in enumerate([('GB-original', '#a7b1bf'), ('MAGB-LS', '#187e82')]):
        v = df[(df.dataset == source) & (df.method == method)].ap.to_numpy()
        xpos = i * 2 + j * .65
        ax.scatter(np.repeat(xpos, len(v)), v, s=12, c=color, zorder=3)
        ax.plot([xpos - .16, xpos + .16], [v.mean()] * 2, c='#27323b', lw=1.4)
ax.set_xticks(np.arange(len(order)) * 2 + .325, order, rotation=30, ha='right')
ax.set(ylabel='Held-out AP', ylim=(0, 1.04))
ax.grid(axis='y', alpha=.2)
for color, label in [('#a7b1bf', 'Original stopping'), ('#187e82', 'Minority-aware')]:
    ax.scatter([], [], color=color, label=label)
ax.legend(frameon=False, loc='upper left', ncol=2)
fig.tight_layout()
fig.savefig(p / 'odds_expanded_ap.pdf'); plt.close(fig)

# ---- Figure 2: mean AP heatmap, all methods ----
methods = ['GB-original', 'MAGB-LS', 'MAGB-LS (local only)', 'MAGB-LS (ball only)',
           'kNN-15', 'Logistic (balanced)', 'Forest', 'HistGB (balanced)',
           'Isolation Forest', 'LOF']
M = df.pivot_table(index='dataset', columns='method', values='ap', aggfunc='mean').reindex(order)[methods]
prev = df.groupby('dataset').prevalence.first().reindex(order)
fig, ax = plt.subplots(figsize=(6.9, 3.0))
im = ax.imshow(M.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
ax.set_xticks(range(len(methods)), ['GB-orig', 'MAGB-LS', 'local', 'ball', 'kNN', 'Logistic',
                                    'Forest', 'HistGB', 'iForest', 'LOF'], rotation=30, ha='right')
labels = [f'{s}\n({prev[s]:.3f})' for s in order]
ax.set_yticks(range(len(order)), labels)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        val = M.iloc[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6,
                color='white' if val > .55 else '#27323b')
cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.02)
cb.set_label('Mean AP', fontsize=7)
fig.tight_layout()
fig.savefig(p / 'odds_expanded_heat.pdf'); plt.close(fig)

# ---- LaTeX table rows for the manuscript ----
cols = [('GB-original', 'GB-original'), ('MAGB-LS', 'MAGB-LS'),
        ('kNN-15', 'kNN-15'), ('Logistic (balanced)', 'Logistic'),
        ('Forest', 'Forest'), ('HistGB (balanced)', 'HistGB'),
        ('Isolation Forest', 'iForest'), ('LOF', 'LOF')]
rows = []
for s in order:
    mean_by_method = {m: df[(df.dataset == s) & (df.method == m)].ap.mean() for m, _ in cols}
    best_m = max(mean_by_method, key=mean_by_method.get)
    cells = [f'\\textbf{{{mean_by_method[m]:.3f}}}' if m == best_m else f'{mean_by_method[m]:.3f}'
             for m, _ in cols]
    rows.append(f"{s} & {prev[s]:.3f} & " + ' & '.join(cells) + r' \\')
(p / 'odds_expanded_table.tex').write_text('\n'.join(rows))
print('\n'.join(rows))
