# Optional replay of the original estimators

Start in the repository root. Use separate environments; the reference evaluation does not require any model to be refitted. The original CPU and GPU runs used different library versions. Record order and the training-only category mapping matter. Always use the supplied partition mask.

## 1. Inputs for exact replay

All three fitted models use the same nine external columns. They are **not** required to regenerate tables and plots. Obtain the inputs from sources you are authorised to use. See [source links and transformations](ATTRIBUTION.md) and the full [input dictionary](data/predictors.csv). Do not replace these values with zeros, new proxies or a reduced feature list.

Supply an external UTF-8 CSV (optionally gzip-compressed) **outside** the study repository. It must contain one row per helium_record_id and the following columns:

```text
helium_record_id
bouguer_gravity_mGal_4km
gravity_mean_100km
radiometric_potassium_percent
radiometric_potassium_mean_100km
radiometric_equivalent_uranium_ppm
radiometric_equivalent_uranium_mean_100km
radiometric_equivalent_thorium_ppm
radiometric_equivalent_thorium_mean_100km
topography_surface_elevation_m
```

Use the study's numeric record IDs, not API10. Preserve full precision and leave missing cells empty. An authorised processed table may have extra columns or additional unique IDs: the loader reads only these ten fields, selects the 10,274 matched IDs and orders them by the public table. It does not download, cache or write the nine columns. Local and regional values must match the study extraction, not just share the column names.

After installing the appropriate environment, check alignment without training or loading a checkpoint:

```bash
python src/verify.py
python src/refit.py RF --external /path/to/external_predictors.csv --check-inputs
```

The input check uses a single SHA-256 digest of the nine columns in protocol order, including the original missing-value pattern. It rejects duplicate or absent keys, missing fields and changed numerical values. It cannot regenerate the original grids. A failed check means that exact replay has not been established.

## 2. RF21 and RF20

Python 3.12, NumPy 2.3.5, pandas 3.0.1, scikit-learn 1.7.2.

```bash
python -m pip install -r requirements-rf.txt
python src/refit.py RF --external /path/to/external_predictors.csv --split 1
python src/refit.py RF20 --external /path/to/external_predictors.csv --split 1
```

RF denotes the main 21-feature model. RF20 omits only depth to basement. Numerical predictors use median imputation with missingness indicators, standardization and float32 model inputs. Categories are one-hot encoded. All transformations are fitted on training rows. The forest has 600 trees, max_features 0.8, minimum leaf size 2, one worker and seed 42.

## 3. TabICLv2

Use a separate Python 3.10 environment with compatible CUDA support. The original GPU was an NVIDIA GeForce RTX 3090. Install the original PyTorch CUDA build, then the TabICL environment:

```bash
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-tabicl.txt
python src/refit.py TabICLv2 --external /path/to/external_predictors.csv --split 1 --checkpoint /path/to/tabicl-regressor-v2-20260212.ckpt
```

Obtain the [exact upstream checkpoint](https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt) separately under its provider's terms. The script verifies SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` before loading it; no automatic weight download. The model conditions on training rows with fixed network weights, 8 estimators, batch size 2 and seed 42. GPU floating-point and library differences may change predictions slightly.

## 4. CatBoost (Table A4, Fig. A6)

In a separate Python 3.12 CPU environment:

```bash
python -m pip install -r requirements-catboost.txt
python src/refit.py CatBoost --external /outside/records.csv --split 1
python src/refit.py CatBoost --external /outside/records.csv --design spatial --split 1
python src/refit.py CatBoost --external /outside/records.csv --design random --split 1
```

CatBoost is available only for the 9,337 well medians (C). Its 600 depth-8 symmetric trees use RMSE, learning rate 0.05, L2 leaf penalty 5, random strength 0.5, seed 42 and eight CPU threads. Version 1.2.10 handles categorical columns and missing numerical values internally after the common training-only pooling step. This is a new benchmark on the same data and partitions, not predictions imported from the earlier IJAEOG article.

## 5. Replay outputs

In each environment, omit `--split 1` to run all 50 partitions sequentially. Each partition file under output/refit/MODEL/CASE/DESIGN/ contains the record ID, stored log prediction, replayed log prediction and absolute difference. Training never writes to predictions/. Compare deviations before interpreting differences. Use the archived predictions for the published comparison protocol. In all three models, categories with fewer than 10 training rows become OTHER_RARE, except UNKNOWN, AMBIGUOUS and OUTSIDE if seen in training. Unseen categories are treated as rare.

## 6. Design and grid variants

By default, the script uses well medians (C) and the 50 spatial holdouts. Even for C, first supply all 10,274 original external rows; the script selects the representative rows by ID and replaces the target with the well median. For RF and TabICLv2, specify --case A to replay record-level models. The M comparison reuses A predictions. For Table A2, --design random or spatial accepts cases A, B and C and --split 1 through 5. RF20 is only available for repeated holdouts. For example:

```bash
python src/refit.py RF --design spatial --case C --split 1 --external /outside/records.csv
python src/refit.py RF --design random --case B --split 1 --external /outside/records.csv
```

For the exploratory map, also supply the nine external values for all valid centers keyed by grid_id instead of helium_record_id, in a separate file. The check is over the aligned, full-precision matrix in both cases. Do not reuse the well input rows for grid centers.

```bash
python src/refit.py TabICLv2 --design grid --external /outside/records.csv --grid-external /outside/grid.csv.gz --check-inputs
python src/refit.py TabICLv2 --design grid --external /outside/records.csv --grid-external /outside/grid.csv.gz --checkpoint /outside/tabicl-regressor-v2-20260212.ckpt
```

The grid prediction uses all well medians for context. Query rows are permuted with NumPy default_rng(42), batched in groups of 8,192 and restored to their archived order. That batch size is distinct from the estimator batch_size. Outputs contain predictions and differences, never the restored input table. The package is self-contained for evaluation, not for exact model training or extraction from source grids.
