# U.S. helium prediction and exploration screening

**Predicting Natural Helium Concentrations to Guide Exploration across Six Geological Regions of the Conterminous United States**  
Sungil Kim and Daein Jeong | IJER study | Release v1.0.0 (24 December 2026)

This package answers two separate questions: how accurately can the models predict a well's median helium concentration, and how does the selection rule change which enriched wells and geographic areas are identified? All rankings are retrospective. The exploratory 5 km map is not a set of validation scores.

## What changed since RC2

RC2 scored individual gas analyses. Here, 10,274 analyses were reduced to 10,262 distinct records and then to **9,337 API10 well medians**. We averaged the two middle values in mol% for even counts, then transformed to base-10 logs. A well contributed one predictor vector from its most frequent retained location, breaking ties by lowest retained record ID. Of 267 occupied 100 km blocks, 263 contained the 9,115 wells withheld at least five times. The other 222 wells still contribute to individual holdout comparisons. The packages share observations and partitions with [the earlier IJAEOG study](https://doi.org/10.1016/j.jag.2026.105722); these are not independent studies of different populations.

**All main fits used 21 predictors.** For both wells and grid centers, we distribute the values of 12, not a reduced model. The two gravity, six radiometric and one topographic columns remain external. See [data and conventions](DATA.md), [sources](ATTRIBUTION.md) and [optional replay](MODEL_REPLAY.md). The RF20 control drops only depth to basement.

## Run from the unpacked repository root

Use Python 3.12 in a fresh environment. The first command uses only the standard library. The numerical reproduction step needs only the NumPy and pandas versions in requirements.txt. Run without -O. No command contacts a service or downloads weights during analysis.

```bash
python src/verify.py
python -m pip install -r requirements.txt
python src/reproduce.py
python src/geography.py
python src/grid_check.py
python src/plot_all.py
```

The last three steps are optional. The geography check recomputes six regions and geodesic distances; the grid check independently verifies Fig. A4 support. Run reproduce.py before plotting. Generated files go to **output/**, which can be regenerated. No GPU, private columns or prior repository are needed for these steps. The original figures use Times New Roman; the fallback is DejaVu Serif. Rendering differences can affect label spacing.

### Expected numerical checks

The evaluator compares 28 reference CSVs with absolute and relative tolerances of 1e-10, including the well/record comparisons, block bootstrap intervals, coverage and repeated rankings. No estimator is refitted in that check.

| Weighting | RF log10 R² | TabICLv2 log10 R² | RF MAE (mol%) | TabICLv2 MAE (mol%) |
|---|---:|---:|---:|---:|
| Well | 0.7071 | 0.7186 | 0.19529 | 0.19397 |
| Occupied block | 0.5822 | 0.6288 | 0.17907 | 0.17050 |

**Observed median He ≥ 0.30 mol%** defines a hit among selected wells. A threshold classification also requires predicted He ≥ 0.30 mol%; the ranked lists do not. The pooled budget is 912 wells per model and rule. A hit cell contains at least one such hit and counts once nationally.

| Selection | RF hits | RF 50 km hit cells | TabICLv2 hits | TabICLv2 50 km hit cells |
|---|---:|---:|---:|---:|
| National | 815 | 50 | 857 | 53 |
| Hybrid | 710 | 70 | 761 | 68 |
| Regional | 596 | 75 | 622 | 73 |

Hybrid is a quota rule, not an additional model. National ranking maximized hits in this comparison. Regional allocation reached the most 50 km cells. Hybrid balanced the two objectives. The advantage in hit counts is design-dependent: in the separate spatial five-fold analysis RF found 858 and TabICLv2 846 of 934 selected wells. These are not forecasts of drilling success.

## Manuscript crosswalk

| Item | Sources or generated products |
|---|---|
| Tables 1–2, Figs. 1–3 | data/wells.csv, data/predictors.csv, output/Table_1.csv, cells.csv, map_samples.csv, dist1.csv, split_audit.csv |
| Table 3, Fig. 4 | output/Table_3_display.csv, holdout_stats.csv, depth_control.csv, predictions/mean_predictions.csv |
| Table 4, Table A1, Figs. 5–6, A3 | output/Table_4.csv, Table_A1.csv, paired_intervals.csv, all_contrasts.csv, influence.csv, regional_share.csv |
| Figs. 7–9 | output/top_hits.csv, top_blocks.csv, top_splits.csv, case_errors.csv, selection.csv, selection_repeat.csv |
| Fig. 10, Figs. A1–A2 | predictions/selected_wells.csv, output/pooled.csv, regions.csv, holdouts.csv, grid_origin.csv, cell_counts.csv |
| Tables A2–A3 | output/Table_A2.csv and Table_A3.csv; common-well scores and native units are distinguished in DATA.md |
| Fig. A4 | grid/estimates_5km.csv.gz, grid/predictors_5km.csv.gz, output/grid_audit.csv |
| Figure files | output/figures/Figure_1.png through Figure_10.png and Figure_A1.png through Figure_A4.png |

Cite the study and the applicable [data providers](ATTRIBUTION.md). No blanket licence for code or data is granted by this snapshot. No rights in external inputs or pretrained weights are conveyed.
