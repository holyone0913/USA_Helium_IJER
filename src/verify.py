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
with (root / 'data/samples.csv').open(encoding='utf-8',newline='') as f:
    header = next(csv.reader(f))
provided = [c for c in config['features'] if c in header]
if len(provided) != 12 or len(external) != 9 or [c for c in config['features'] if c not in header] != external:
    raise SystemExit('Unexpected public input schema.')
print('SHA-256 verified:', len(entries), 'files. Model predictors: 12 supplied, 9 external.')
