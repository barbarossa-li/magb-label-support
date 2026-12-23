# Granular-ball research — Ball Q and historical MAGB-LS

## Current study: Ball Q (V23)

**Contextual Anomaly Detection via Granular-Ball Reference Sharing and Object-Level Scoring.** The [V23 reproduction release](ball_q/v23/README.md) contains code, pinned source information, derived evidence, SHA-256 checks and reproducible entry points. The repository name is historical; the earlier MAGB-LS study below remains intact and is not the current evaluation.

---

# MAGB-LS: Minority-Aware Granular-Ball Label-Support for Rare-Outcome Prediction

Source code and per-draw aggregate results for the manuscript
"Minority-Aware Granular-Ball Label-Support for Rare-Outcome Prediction"
(Applied Intelligence submission).

## Repository layout

- `experiments/` — all experiment scripts and aggregate result CSV files
  - `redesigned_score.py` — the core MAGB-LS implementation (fit + scoring)
  - `minority_split_dev.py` — development study on the four UCI sources
  - `odds_holdout.py` — prespecified ODDS checks (Thyroid, Satimage-2)
  - `odds_expanded.py` — extended 13-source ODDS evaluation (Table 5, Figs. 6–7)
  - `odds_adaptive_weight.py`, `shrunk_cv_odds.py` — aggregation analysis (Table 6)
  - `score_variants_dev.py` — candidate scoring variants (Section on mechanism)
  - `make_expanded_figures.py`, `ball_mechanism_figure.py`, `make_focused_figures.py` — figure generation
  - APS scripts: `aps_official_test.py`, `aps_training_size.py`, `aps_ball_diagnosis.py`, ...
- `data_sha256.txt` — SHA-256 checksums of every dataset file used in the paper
- `data_checksums.json`, `runtime_versions.json` — original archive metadata

## Requirements

Python 3.12+ with numpy, pandas, scipy, scikit-learn, matplotlib.

## Data acquisition

Original third-party datasets are **not** redistributed in this repository.
Retrieve them from their primary sources and verify with the checksums above:

1. **ODDS sources** (`odds_raw/`): at submission time the ODDS site
   (odds.cs.stonybrook.edu) was unreachable; the `.mat` files used in the paper
   were obtained from a public mirror and verified against the official
   per-dataset statistics (objects, attributes, positive counts) documented at
   ODDS. Download the following into `odds_raw/`:
   `thyroid.mat`, `satimage-2.mat`, `arrhythmia.mat`, `letter.mat`,
   `mammography.mat`, `musk.mat`, `optdigits.mat`, `pendigits.mat`,
   `pima.mat`, `speech.mat`, `vertebral.mat`, `vowels.mat`, `wine.mat`.
2. **UCI development sources** (`uci_raw/`): download `data.csv` from
   `https://archive.ics.uci.edu/static/public/{id}/data.csv` for IDs
   193 (Cardiotocography), 571 (HCV), 42 (Glass), 52 (Ionosphere), renamed to
   `{id}.csv`.
3. **Scania APS**: download `aps421.zip` from the UCI repository (ID 421) and
   place it one level above the scripts.

After download, run `sha256sum -c data_sha256.txt` (or the PowerShell
equivalent) to confirm the files match those used in the paper.

## Reproduction

All random seeds are fixed (split seed 20260928, APS draw seeds 110/211/312).
Run scripts in this order to regenerate the main tables:

```bash
cd experiments
python minority_split_dev.py     # Table 3 (development sources)
python odds_holdout.py           # Table 4 (prespecified checks)
python odds_expanded.py          # Table 5, Figures 6-7 (extended ODDS)
python shrunk_cv_odds.py         # Table 6 (aggregation analysis)
python aps_official_test.py      # Table 7 (APS official test)
python make_expanded_figures.py  # figures from the CSV outputs
```

Precomputed aggregate CSVs are included so every table can be inspected
without rerunning the experiments.

## Citation

If you use this code, please cite the associated manuscript.
