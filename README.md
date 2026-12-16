# Natural helium prediction across six US geological regions

Reproducibility materials for **Predicting Natural Helium Concentrations to Guide Exploration across Six Geological Regions of the Conterminous United States** (IJER study, manuscript in preparation).

**Scope of this release.** The two primary models used 21 predictors, and RF20 used 20. No model was fitted with only the 12 predictors supplied here. Nine columns (two gravity, six radiometric and one topographic) are omitted from the public sample table because redistribution permission could not be confirmed. All archived predictions, split assignments and scoring weights are retained. You can reproduce the scores and figures without these columns. Exact model replay requires a separate authorised input file; see [MODEL_REPLAY.md](MODEL_REPLAY.md) and [source notes](ATTRIBUTION.md).

This is a separate study, not a replacement for [USA_Helium v1.1.0](https://github.com/holyone0913/USA_Helium/releases/tag/v1.1.0) or a reproduction of its CatBoost maps. The two studies share observations and spatial partitions. They are **not independent tests** of each other.

| | Earlier IJAEOG study | This analysis |
|---|---|---|
| Analyses / API10 identifiers | 10,279 / 9,342 | 10,274 / 9,337 |
| Inputs | 20 surface or 25 extended predictors | 20 mapped variables plus depth to basement |
| Models | CatBoost | Nationwide RF and TabICLv2, plus a matched RF20 control |
| Evaluation focus | National prediction and regional mapping | Paired errors, sampling density, training proximity and screening across six reporting regions |

Five analyses lacked USGS land-surface elevation. We kept all other records, including repeated gas analyses at a well. The primary analysis used 10,046 samples from 9,115 wells in 263 blocks with at least five holdouts. G1 through G6 are reporting groups, not model inputs or separate training populations.

## 1. Reproduce results without training

Extract the archive and work in the directory containing this README. Use a clean Python 3.12 environment. The integrity check uses only the standard library. Apart from installing dependencies, these steps require no network, GPU, previous release or pretrained weights.

```bash
python src/verify.py
python -m pip install -r requirements.txt
python src/evaluate.py
python src/geography.py
python src/figures.py
```

Run normally, not with Python optimization (-O); the checks use assertions. Run evaluation before plotting. The optional geography step reclusters the wells and independently recomputes nearest-training distances. All products go to the ignored **output/** directory. Reruns replace these local products, never the frozen inputs or reference files.

**Evaluation** joins 108,106 sample/holdout pairs per model to observed He and verifies sample order, split membership, well and block separation, depth and mean predictions. It recomputes statistics and compares them to the original research outputs under reference/ (absolute and relative numerical tolerance 1e-10). A successful run prints eight Matched lines. Table 2 is the static predictor dictionary, checked against the ordered model feature list. The plotting scripts create PNG, PDF and TIFF versions. Times New Roman was used for the manuscript and is not distributed; a DejaVu Serif fallback changes typography.

| Manuscript item | Main outputs under output/ |
|---|---|
| Tables 1 and 2; Figs. 1 and 2 | Table_1.csv, Table_2.csv, map_samples.csv, cells.csv, geological_regions.csv |
| Fig. 3 | split_audit.csv, dist1.csv, nearest_wells.csv |
| Table 3; Fig. 4 | Table_3_display.csv, mean_predictions.csv, by_block.csv, holdout_stats.csv |
| Appendix Table A1; Fig. 5 | Table_A1.csv, density_contributions.csv, sparse_influence.csv, Figure_5_6.csv |
| Table 4; Fig. 6 | Table_4.csv, within_region_blocks.csv, all_contrasts.csv, repeat_wins.csv |
| Fig. 7 | top_hits.csv, top_blocks.csv, top_splits.csv, primary.csv |
| Fig. 8 | case_summary.csv, case_predictions.csv, case_errors.csv |
| Additional checks | RF_depth_comparison.csv, sensitivity.csv, by_split.csv, largest_gains.csv |

## 2. Interpretation and expected checks

All spatial splits use 213 training blocks and 54 held-out blocks (100 km squares, no buffer). Predictions are out of sample by block, not tree-level RF out-of-bag estimates. The same well never crosses the split. Adjacent blocks can be close. The 50 splits overlap.

| Weighting | RF log10 R2 | TabICLv2 log10 R2 | RF MAE (mol%) | TabICLv2 MAE (mol%) |
|---|---:|---:|---:|---:|
| Each sample | 0.6910 | 0.6972 | 0.25050 | 0.25113 |
| Each occupied block | 0.5696 | 0.6244 | 0.18675 | 0.17663 |

The primary evaluation first averages log10 predictions by analysis, then exponentiates for MAE. Block weighting divides each block's unit weight by its number of evaluated samples, recalculated inside each evaluation subset. R2 uses one pooled weighted mean, not a mean of block R2 values. Precision and recall pool weighted counts. Distances instead use individual holdout predictions. Paired 95% intervals resample occupied blocks 5,000 times with predictions fixed (seed 20261215). These are not prediction intervals for future wells.

The high-He threshold is 0.30 mol%, not an economic cutoff. Rank the top 10% by decreasing predicted log concentration, break ties by ascending record ID, round the quota up. Of 1,005 primary selections, RF21 and TabICLv2 identified 895 and 960 high-He samples in 30 and 25 selected blocks, respectively. The separate RF20 control identified 961. Within individual holdouts TabICLv2 won 24 times, tied 6 and lost 20 versus RF21. The pooled ranking is not an estimate of future drilling success.

Raw Table_3.csv reports TabICLv2 minus RF and rates as fractions. **Table_3_display.csv** reverses the MAE sign and interval endpoints and scales classification rates to percent as in the manuscript. Table_A1.csv uses fractions for rates. A positive MAE gain in maps and diagnostics means RF minus TabICLv2.

## 3. Optional model replay

Use a fresh environment for each backend. See [model instructions](MODEL_REPLAY.md) for checkpoint, hardware and commands. The primary results are traceable to archived predictions, not substituted reruns. [DATA.md](DATA.md) describes fields, provenance and what is not included. Machine-readable settings are in protocol.json.

## Citation and terms

Please cite the IJER study when using these results, the earlier study and the applicable [data providers](ATTRIBUTION.md). See [DATA.md](DATA.md) for file-level provenance. Source-specific terms apply. No new blanket licence is granted for the software, datasets or third-party materials.
