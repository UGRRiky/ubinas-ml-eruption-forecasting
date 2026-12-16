# Multi-station machine-learning system for short-term eruption forecasting at Ubinas volcano (Peru)

This repository contains the code, catalogs, and figure scripts accompanying
the article:

> Centeno, R., Ibáñez, J. M., et al. (2026). *A transferable multi-station machine-learning
> system for short-term eruption forecasting: application to Ubinas volcano (Peru).*
> Frontiers in Earth Science. [DOI to be added upon publication]

It reproduces the classification of volcanic states and the early-warning
results reported in the paper, training exclusively on the 2023 eruptive crisis
and validating, without retraining, on the independent 2019 crisis.

> **Version 2.0.0 (revised manuscript).** The 60-min smoothing of the
> normalized indicators is now strictly causal (it was centered in v1.0.0),
> the decision thresholds no longer use any eruptive label (configurations A
> and B, Section 5), and a Stage 8 adds the analyses requested in review.
> See [CHANGELOG.md](CHANGELOG.md). The submitted version remains available
> as release v1.0.0.

---

## 1. Repository structure

```
.
├── README.md
├── LICENSE.txt                 (MIT, for the code)
├── requirements.txt            (Python dependencies)
├── pipeline/                   (the processing pipeline, stages 0–7)
│   ├── config.py               Stage 0 — single source of truth (paths, catalogs, parameters)
│   ├── load.py                 Stage 1 — loading and normalization to a 1-min grid
│   ├── label.py                Stage 2 — labeling of the four volcanic states (2019 and 2023)
│   ├── features.py             Stage 3 — causal z-score normalization + 85 features
│   ├── train.py                Stage 4 — Random Forest training + LOSO validation
│   ├── validate.py             Stage 5 — blind validation on 2019 (26-column output)
│   ├── postprocess.py          Stage 6 — causal HMM, thresholds, unrest and event anticipation
│   ├── event_type.py           Stage 7 — prospective explosion/emission classifier
│   ├── reviewer_analyses.py    Stage 8 — thresholds A/B, 2023 out-of-fold metrics, Table 2, AUC by sub-problem
│   ├── sustained.py            Shared alert-density definition (used across stages)
│   ├── run_all.py              Runs the full pipeline (stages 0–8)
│   ├── run_stages_0_1_2.py     Runs only loading + labeling (quick check)
│   ├── run_window_sensitivity.py  Pipeline with 10-, 20- and 30-day z-score windows
│   ├── make_revision_figures.py   Figures 3, 5, 6, 7 and supplementary figures (from pipeline outputs)
│   └── diagnostics/            Optional diagnostic and threshold-sweep scripts
├── indicators/
│   └── calcular_parametros_completos_SSAM.m  MATLAB function that computes SE, K, FI and SSAM per 60-s window
├── figures/
│   ├── plot_fig2_split_rev.py  Figure 2 (raw and normalized entropy, 30-day window)
│   └── legacy_v1/              v1.0.0 figure scripts (kept for reference; do not use for v2)
├── notebooks/
│   └── compare_v1_v2.ipynb     Side-by-side comparison of v1.0.0 and v2.0.0 outputs
├── catalogs/
│   ├── ubinas_catalog_2019.csv     9 episodes (3 explosions, 6 emissions)
│   └── ubinas_catalog_2023.csv     80 episodes (18 explosions, 62 emissions)
├── supplementary/
│   └── Figure_S3_threshold_sweep.png
└── data/                       (INPUT DATA — see Section 3)
```

---

## 2. Installation

```bash
python -m venv venv && source venv/bin/activate   # (or conda)
pip install -r requirements.txt
```
Tested with Python 3.9–3.11.

---

## 3. Input data

The pipeline operates on **per-minute seismic parameter series** (Shannon
entropy, kurtosis, frequency index, and SSAM) for stations UBI1, UBI2, and
UBI4, one CSV per station per period:

```
data/Parametros_7params_UB1_BHZ_20230101_to_20231231_wd.csv
data/Parametros_7params_UB2_BHZ_20230101_to_20231231_wd.csv
data/Parametros_7params_UB4_BHZ_20230101_to_20231231_wd.csv
data/Parametros_7params_UB4_BHZ_20180814_to_20191231_wd.csv
```

Each file has 1-min resolution with columns:
`DateTime_UTC, SH_Shannon, Curtosis, FreqIndex, SSAM_Mean, SH_Shannon_Smooth,
FreqIndex_Smooth, Station, Has_Gaps`.

These derived-parameter files are sufficient to reproduce **all** the figures
and results in the paper.

> **Raw seismic waveforms** are the property of the Instituto Geofísico del
> Perú (IGP) and are available from the IGP upon reasonable request. The
> derived parameters provided here allow full reproduction of the analysis
> without the raw traces.

Before running, edit `pipeline/config.py` → `BASE_DATA` to point to your `data/`
folder.

---

## 4. How to reproduce the results

```bash
cd pipeline
python run_all.py
```

This runs the eight stages in order and writes all intermediate outputs
(Parquet files, trained models, out-of-fold LOSO predictions and the 2019
validation CSV) to `pipeline/intermediate/`, and the review analyses to
`pipeline/intermediate/reviewer/`. The console reports the key results:

- LOSO AUC per station and mean (Stage 4)
- 2019 operational AUC (Stage 5)
- Unrest declaration and per-event anticipation (Stage 6)
- Explosion/emission cross-validated accuracy (Stage 7)
- Thresholds A and B, Table 2 and the AUC by sub-problem (Stage 8,
  `intermediate/reviewer/summary.txt`)

Optional sensitivity test of the normalization window (about 45 min):

```bash
python run_window_sensitivity.py      # writes intermediate_W10/, _W20/, _W30/ and window_sensitivity_summary.csv
```

To regenerate the figures (after `run_all.py`):

```bash
python make_revision_figures.py       # Figures 3, 5, 6, 7 and S (written to pipeline/figures_revision/)
cd ../figures && python plot_fig2_split_rev.py   # Figure 2 (needs the 10-min parameter files; set UBINAS_BASE_PATH)
```
Episode photographs and external-event files used in Figures 3 and 7 are
optional; place them in `data/` or point `UBINAS_EXTRA_DIR` to their folder.

To compare v1.0.0 and v2.0.0 from their saved outputs, open
`notebooks/compare_v1_v2.ipynb` (set `UBINAS_V1` and `UBINAS_V2` to the two
pipeline folders).

---

## 5. Key parameters (in config.py)

| Parameter | Value | Meaning |
|---|---|---|
| W_ROLLING_DAYS | 30 | Causal z-score normalization window |
| N_TREES | 400 | Random Forest trees |
| MIN_LEAF | 20 | Minimum leaf size |
| N_FEATURES_FINAL | 45 | Features retained (from 85) |
| PERSIST_HOURS | 6 | Sustained-alert window |
| DENSITY_FRAC | 0.85 | Alert-density criterion |
| ASSOC_WINDOW_H | 24 | Event–alert association window |

Decision thresholds (no eruptive labels are used in either configuration):

| Configuration | Calibration interval | th_op | th_unrest |
|---|---|---|---|
| A | 2023 quiescence (1 Jan–16 May 2023), out-of-fold LOSO probabilities, all stations | 0.39 | 0.936 |
| B | UBI4 quiescence before the 2019 crisis (1 Jan–17 Jun 2019) | 0.61 | 0.894 |

th_op is the lowest value with no sustained declaration in the quiescent
interval; th_unrest is the 99.5th percentile of P(≥Unrest) over the same
interval. Version 1.0.0 used th_op = 0.62 and th_unrest = 0.902, calibrated on
the 2019 quiescence with the centered smoothing.

---

## 6. Reproducibility notes

- All computations are strictly causal (only present and past information).
  In v1.0.0 the 60-min smoothing of the normalized indicators was centered
  (about 30 min of look-ahead); this is fixed in v2.0.0.
- The Random Forest uses `random_state=0` for reproducibility; the models in
  v1.0.0 and v2.0.0 were saved with scikit-learn 1.6.1.
- Stage 6 uses a causal Viterbi decoding for operational states; a retrospective
  decoding is computed only for descriptive comparison.

---

## 7. License and citation

Code is released under the MIT License (see LICENSE.txt). If you use this code
or the catalogs, please cite the article above and this repository
(Zenodo DOI: 10.5281/zenodo.23051412).
