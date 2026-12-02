"""Inspect and validate saved aggregate results without datasets, PyTorch or network."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def load_summary(root=ROOT):
    folder = root/'results/encore_final_v1'
    records = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines() if line.strip()]
    validation = {}
    for record in records:
        key = (record['run'], record['seed'])
        if key in validation:
            raise ValueError('Duplicate final development fit: '+str(key))
        validation[key] = record
    if len(validation) != 66 or len({k[0] for k in validation}) != 22:
        raise ValueError('Expected 22 families with 3 seeds = 66 development fits')
    for family in {k[0] for k in validation}:
        if {s for f,s in validation if f==family} != {230,231,232}:
            raise ValueError('Unexpected seed membership')
    lock_raw = (folder/'test_lock.json').read_bytes()
    lock = json.loads(lock_raw)
    receipt = json.loads((folder/'test_receipt.json').read_text())
    test = json.loads((folder/'test_metrics.json').read_text())
    if hashlib.sha256(lock_raw).hexdigest() != receipt['lock_sha256'] or test['receipt'] != receipt:
        raise ValueError('Lock/receipt identity mismatch')
    expected = {name+'_seed'+str(seed) for name in lock['runs'] for seed in lock['seeds']}
    if set(test['per_run']) != expected or set(lock['checkpoints_sha256']) != expected:
        raise ValueError('Locked comparator membership differs')
    rows = []
    for family in lock['runs']:
        ids = [family+'_seed'+str(seed) for seed in lock['seeds']]
        mean = statistics.mean(test['per_run'][name]['mae'] for name in ids)
        sd = statistics.stdev(test['per_run'][name]['mae'] for name in ids)
        published = test['families'][family]
        if abs(mean-published['seed_mae_mean'])>1e-10 or abs(sd-published['seed_mae_sd'])>1e-10:
            raise ValueError('Saved test aggregation differs: '+family)
        rows.append(dict(model=family,
            validation_mae=statistics.mean(validation[family,seed]['validation']['mae'] for seed in lock['seeds']),
            test_mae=mean,test_seed_sd=sd))
    return rows, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Optional output table; existing experiment files are never changed')
    args = parser.parse_args()
    rows, lock = load_summary()
    print('Validated 66 development fits, 27 locked checkpoints, test lock/receipt and saved seed means.')
    print('Primary:',lock['primary'],' Reference:',lock['reference'])
    print(f'{"Model":42s} {"Val MAE":>9s} {"Test MAE":>9s} {"Seed SD":>9s}')
    for row in rows:
        print(f'{row["model"]:42s} {row["validation_mae"]:9.3f} {row["test_mae"]:9.3f} {row["test_seed_sd"]:9.3f}')
    print('Checks use aggregate records; private predictions and weights are not independently re-evaluated.')
    if args.csv:
        args.csv.parent.mkdir(parents=True,exist_ok=True)
        with args.csv.open('w',newline='') as destination:
            writer=csv.DictWriter(destination,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    main()
