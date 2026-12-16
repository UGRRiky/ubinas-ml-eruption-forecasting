# Changelog

## v2.0.0 — revision for Frontiers in Earth Science (manuscript 2016550)

### Fixed
- **Causal smoothing.** The 60-min smoothing of the normalized indicators in
  `pipeline/features.py` used a centered window (`center=True`), which gave the
  model about 30 min of future data. It is now a trailing window
  (`center=False`). All results were recomputed. The 2019 operational AUC
  changes from 0.962 to 0.958 and the LOSO AUCs from 0.937/0.934/0.951 to
  0.930/0.927/0.947.
- **OOB curves (Figure 5a-b).** They were computed on one row out of three and
  without majority-class subsampling. They now use the exact training set of
  the final model (`train.py`, warm start), so the point at 400 trees equals
  the OOB score of the final model.
- **Display normalization in the figure scripts.** The old figure scripts
  applied `rolling(30*1440)` to 10-min series, i.e. a 300-day window. The new
  figure scripts compute the window from the sampling interval (30 days).
  The model was never affected.

### Added
- `indicators/calcular_parametros_completos_SSAM.m`: the MATLAB function that
  computes Shannon entropy, kurtosis, frequency index and SSAM in each 60-s
  window (Section 3.2 of the revised manuscript; Reviewer 3, comment 7).

### Changed
- **2023 catalog.** Re-checked against the photographic record: three emissions
  (1 and 10 August, 11 December) and the explosion of 2 August 02:14 UTC
  (column 3.3 km, NW) were added. The catalog now has 80 episodes
  (18 explosions, 62 emissions). The explosion had been left out because UBI1
  has no data at that time; the pipeline already excludes those minutes at UBI1.
- **Decision thresholds without eruptive labels.** Two configurations:
  A, calibrated on the 2023 quiescence with out-of-fold LOSO probabilities
  (th_op = 0.39, th_unrest = 0.936); B, recalibrated on the quiescent record
  of UBI4 before the 2019 crisis (th_op = 0.61, th_unrest = 0.894).
- **Explosion/emission classifier (`event_type.py`).** Uses the smoothed
  out-of-fold P(Alert) and the 2023 threshold (set `EVENT_TYPE_V2 = False` in
  `config.py` to reproduce v1).
- **`train.py`** saves the out-of-fold LOSO predictions
  (`intermediate/loso_oof_2023.parquet`), including the 4-class probabilities.
- **`run_all.py`** adds Stage 8.
- **Configuration.** `config.py` falls back to `catalogs/ubinas_catalog_2023.csv`
  when the 2023 catalog is not in `data/`.

### Added
- `pipeline/reviewer_analyses.py` (Stage 8): thresholds calibrated only on
  2023, out-of-fold metrics for 2023, anticipation of the 80 episodes of 2023,
  per-episode alert table for 2019 (activation, deactivation, lead time,
  fresh / started during the previous episode / inherited), AUC by
  sub-problem, excluded episodes of the explosion/emission classifier and the
  entropy-only comparison.
- `pipeline/run_window_sensitivity.py`: the whole pipeline with z-score
  windows of 10, 20 and 30 days.
- `pipeline/make_revision_figures.py`: Figures 3, 5, 6, 7 and the
  supplementary figures, read directly from the pipeline outputs.
- `figures/plot_fig2_split_rev.py`: Figure 2 with the corrected 30-day window.
- `notebooks/compare_v1_v2.ipynb`: side-by-side comparison of the submitted
  version (v1) and v2 from their saved outputs.

### Moved
- The v1 figure scripts are in `figures/legacy_v1/`. They hard-code the v1
  thresholds and a consecutive-minute alert rule that is not the rule of the
  pipeline; do not use them for v2 results.

## v1.0.0 — submitted version
