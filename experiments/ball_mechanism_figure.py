"""Mechanism scatter: ball-only AP vs max terminal-ball positive rate.

Label placement avoids axis overflow: points near the right edge are labelled
to the left, points near the top are labelled below, and crowded pairs are
separated manually.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
df = pd.read_csv(p / 'ball_mechanism_all_sources.csv')
g = df.groupby('dataset').agg(ball_ap=('ball_ap', 'mean'), pmax=('posterior_max', 'mean')).reset_index()
r = np.corrcoef(g.pmax, g.ball_ap)[0, 1]

fig, ax = plt.subplots(figsize=(3.4, 2.7))
ax.scatter(g.pmax, g.ball_ap, s=16, c='#187e82', zorder=3)
# Manual label placement: dx/dy in points; None = default (right, above).
placement = {
    'Thyroid':     (-3, -8),   # left, below
    'Satimage-2':  (-3, 3),    # left (near right edge)
    'Arrhythmia':  (3, -9),    # right, below (Pima sits above it at same x)
    'Letter':      (3, 3),
    'Mammography': (3, 3),
    'Musk':        (-3, -8),   # left, below
    'Optdigits':   (-3, -9),   # left, below (near top-right corner)
    'Pendigits':   (3, 3),
    'Pima':        (3, 3),
    'Speech':      (3, 3),
    'Vertebral':   (3, 3),
    'Vowels':      (3, 3),
    'Wine':        (3, -4),    # right, slightly below (near top edge)
}
for _, row in g.iterrows():
    dx, dy = placement.get(row.dataset, (3, 3))
    ax.annotate(row.dataset, (row.pmax, row.ball_ap), fontsize=5.5,
                xytext=(dx, dy), textcoords='offset points',
                ha='right' if dx < 0 else 'left', va='center')
ax.set(xlabel='Maximum terminal-ball positive rate', ylabel='Ball-only AP',
       xlim=(-0.07, 1.07), ylim=(-0.05, 1.07))
ax.grid(alpha=.2)
ax.text(.03, .95, f'$r = {r:.2f}$', transform=ax.transAxes, fontsize=7, va='top')
fig.tight_layout()
fig.savefig(p / 'ball_mechanism_scatter.pdf')
fig.savefig(p / 'ball_mechanism_scatter.png', dpi=150)
print('saved, r =', round(r, 3))
