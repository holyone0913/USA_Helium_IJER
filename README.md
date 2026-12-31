# Predicting Natural Helium Concentrations and Prioritizing Exploration Targets across Six Geological Regions of the Conterminous United States

**IJER manuscript v21 | v1.1.0 | reproducibility release.** This snapshot is separate from the earlier IJAEOG study. It does not replace an existing tag. See [data sources and reuse](ATTRIBUTION.md).

## Table 5 and Fig. 11

From the repository root, run the following in an environment with pandas, numpy and matplotlib. The first step writes allocation.csv in the working directory. Compare it with reference/allocation.csv. Use the mean rows for Table 5 and Fig. 11. The other 750 rows describe 50 paired holdouts for three models at five quota shares. The visited column counts distinct 50 km cells containing selections. The cells column counts those with a hit. The coverage column uses all observed high-He cells in the corresponding evaluation set as its denominator. The 25% and 75% analyses are exploratory. No new model fits are required.

```
python src/allocation.py .
python src/plot.py
python src/compare.py .
```

## What changed

- All **9,337 API10 wells in 267 occupied 100 km blocks** enter the pooled evaluation, including 222 wells in four blocks held out only three or four times. The recorded 50 spatial holdouts, RF and TabICLv2 predictions were reused. The per-well mean is taken in log10 space, then back-transformed. Each well has 3 to 21 predictions.
- CatBoost was fitted separately using the same 21 inputs, well medians and 50 partitions. Its random well-grouped and spatial block-grouped five-fold predictions are included too. This benchmark is distinct from the RF control without basement depth.
- Every pooled ranking selects 934 wells. The Hybrid rule fills 467 places by regional quota, then 467 by national rank among the remaining wells. A hit means an observed median of at least 0.30 mol% in a selected well. A hit cell contains at least one hit. These are retrospective checks at sampled wells, not discoveries in undrilled cells.

| Model | Well R² | Well MAE | Block R² | Block MAE | National | Hybrid | Regional |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF | 0.7090 | 0.19207 | 0.5839 | 0.17761 | 835 / 54 | 728 / 72 | 612 / 77 |
| CatBoost | 0.7032 | 0.19492 | 0.5908 | 0.17704 | 836 / 53 | 734 / 70 | 606 / 68 |
| TabICLv2 | 0.7199 | 0.19066 | 0.6296 | 0.16906 | 877 / 56 | 780 / 71 | 637 / 75 |

R² uses log10 concentrations and MAE uses mol%. Selection columns show **hit wells / distinct 50 km hit cells**. Compared with National, Hybrid reached 15–18 additional cells while returning 97–107 fewer high-He wells. The three rules do not change predictions or refit models. The 50 km reporting grid is distinct from the 100 km validation blocks.

## Reproduce from the included predictions

Extract the entire snapshot. From its root, use Python 3.12 without optimization. Only the first command requires the standard library alone. After installing dependencies, the analysis runs offline on CPU. The scripts write to output/ and do not modify the input data.

```bash
python src/verify.py
python -m pip install -r requirements.txt
python src/reproduce.py
python src/plot_all.py
```

The evaluation recomputes the well medians, scores, paired block intervals, selection decisions and prediction variability. It tests these against frozen CSVs under reference/. The plotting script regenerates Figs. 1–10 and A1–A6 under output/figures/. Font availability affects label spacing. Optional geographic audits: `python src/geography.py` and `python src/grid_check.py`.

| Manuscript | Key files (CSV unless noted) |
|---|---|
| Tables 1–2, Figs. 1–3 | data/observations, lineage, samples, wells, predictors, test_blocks; protocol.json |
| Tables 3–4, Figs. 4–8 | predictions/held_out, mean_predictions; reference/Table_3_display, Table_4, scores, paired_intervals |
| Figs. 9–10, A1–A2 | predictions/selected_wells; reference/selection, pooled, regions, grid_origin, holdouts |
| Tables A1–A3, Fig. A3 | reference/Table_A1 through Table_A3; predictions/fivefold/ and record_holdouts |
| Fig. A4 | grid/estimates_5km.csv.gz, a full-data TabICLv2 illustration, **not** validation |
| Fig. A5 | reference/well_stability, stability_summary, stability_bootstrap; within-well variation, **not** prediction intervals |
| Table A4, Fig. A6 | reference/Table_A4, three_scores, three_rankings, three_paired_bootstrap, three_split_rankings |

## What is not distributed

All three main estimators used **21** predictors. Only **12** numerical or categorical input columns are distributed at wells and grid centers. Two gravity, six radiometric and one elevation column are external because redistribution permission was not confirmed. Names, source citations and processing descriptions are retained; no values or substitute predictors are supplied for those columns. Models and pretrained weights are not included.

Exact refitting requires separately authorized inputs and, for TabICLv2, the matching checkpoint. See [replay instructions](MODEL_REPLAY.md) and [data dictionary](DATA.md). Use the archived predictions to reproduce evaluation without restricted input values. INVENTORY.csv and SHA256SUMS list the release contents and verify their integrity.
