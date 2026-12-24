"""Verify the unmodified study snapshot using only the Python standard library."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
entries = (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
issues = []
for line in entries:
    expected, relpath = line.split('  ', 1)
    p = (root / relpath).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        issues.append(relpath)
    elif hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        issues.append(relpath)

if not entries or issues:
    raise SystemExit('Missing or modified files: ' + ', '.join(issues))
import csv
import json
config = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
external = config['external_inputs']['features']
import gzip
features=config['features']
public=config['public_features']
if len(public)!=12 or len(external)!=9 or set(features)!=set(public+external) or set(public)&set(external):
    raise SystemExit('Invalid inventory.')
counts={'data/samples.csv':10274,'data/wells.csv':9337,'data/lineage.csv':10274,
        'data/observations.csv':10274,'data/distance_km.csv':98664,'data/test_blocks.csv':267,
        'predictions/held_out.csv':98664,'predictions/record_holdouts.csv':108106,
        'predictions/mean_predictions.csv':9337,'predictions/selected_wells.csv':9115,
        'grid/estimates_5km.csv.gz':312137,'grid/predictors_5km.csv.gz':260784}
for case,n in zip('ABC',[10274,10262,9337]):
    for design in ['spatial','random']:
        counts[f'predictions/fivefold/oof_{case}_{design}.csv']=n
for _,rel in (line.split('  ',1) for line in entries):
    if not rel.endswith(('.csv','.csv.gz')):continue
    accessor=gzip.open if rel.endswith('.gz') else open
    with accessor(root/rel,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f)
        head=next(reader)
        if len(set(head))!=len(head) or set(external).intersection(head):
            raise SystemExit('Unexpected or restricted columns in '+rel)
        if rel in ['data/samples.csv','data/wells.csv','grid/predictors_5km.csv.gz']:
            if [k for k in head if k in features]!=public:
                raise SystemExit('Unexpected public feature list in '+rel)
        if rel in counts:
            if sum(1 for row in reader)!=counts.pop(rel):
                raise SystemExit('Invalid count in '+rel)
if counts:raise SystemExit('Missing inputs: '+str(counts))
print('Verified',len(entries),'files; 12 distributed predictors and 9 external predictors.')
