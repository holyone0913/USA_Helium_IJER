# Optional replay of the original estimators

Start in the repository root. Use separate environments; the reference evaluation does not require either model to be refitted. The original CPU and GPU runs used different library versions. Record order and the training-only category mapping matter. Always use the supplied partition mask.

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

## 4. Replay outputs

In either environment, omit `--split 1` to run all 50 partitions sequentially. Each output file in output/refit/MODEL/ contains the record ID, stored log prediction, replayed log prediction and absolute difference. Training never writes to predictions/. Compare deviations before interpreting differences. Use the archived predictions for the published comparison protocol. In both models, categories with fewer than 10 training rows become OTHER_RARE, except UNKNOWN, AMBIGUOUS and OUTSIDE if seen in training. Unseen categories are treated as rare.

Local smoke test: for surface_01 (2,379 held-out analyses), RF21 and RF20 exactly matched the saved vectors. Maximum absolute TabICLv2 deviation was 2.39e-7 log10 units or less. This is a one-partition implementation check, not a claim of exact replay on all hardware.
