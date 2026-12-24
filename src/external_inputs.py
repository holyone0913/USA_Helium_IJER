"""Attach authorised predictors in memory for an optional exact replay."""
import csv, gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def complete(samples, path, config):
    info = config['external_inputs']
    key, fields = info['key'], info['features']
    source = path.expanduser().resolve()
    if source.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Keep the external CSV outside the repository.')
    with (gzip.open if source.suffix=='.gz' else open)(source,'rt',encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f), [])
    if len(header) != len(set(header)):
        raise ValueError('Duplicate headers in external file.')
    missing = [c for c in [key, *fields] if c not in header]
    if missing:
        raise ValueError('Missing external columns: ' + ', '.join(missing))
    if samples[key].duplicated().any() or samples[key].isna().any() or set(fields).intersection(samples):
        raise ValueError('Expected the unmodified public sample table. Run src/verify.py.')
    other = pd.read_csv(source, usecols=[key, *fields], encoding='utf-8-sig',
                        dtype={key: str}, float_precision='round_trip')
    if other[key].isna().any() or other[key].duplicated().any():
        raise ValueError('Provide one row per input ID. Do not join on api10.')
    order = samples[key].astype(str)
    other = other.set_index(key)
    absent = ~order.isin(other.index)
    if absent.any():
        raise ValueError(f'Missing {absent.sum()} analysis IDs; no partial-cohort fit is permitted.')
    data = other.loc[order, fields].to_numpy(dtype=np.float64)
    if np.isinf(data).any():
        raise ValueError('Infinite external input.')
    # Hash the complete ordered matrix, including the original missing-value pattern.
    digest = hashlib.sha256()
    for row in data:
        digest.update((','.join('' if np.isnan(v) else float(v).hex() for v in row)+'\n').encode())
    if digest.hexdigest() != info['matrix_sha256']:
        raise ValueError('Inputs differ from the study. Check record IDs, source versions, precision and missing values.')
    return samples.assign(**dict(zip(fields, data.T)))
