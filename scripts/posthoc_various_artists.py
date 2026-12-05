"""Post-hoc test sensitivity analysis: exclude Spotify's "Various Artists" placeholder.

This analysis was chosen after the single locked test scoring (report, Section 6), so it
is labelled post-hoc and was not used for model selection. It reuses the saved locked
test predictions and does not retrain or re-predict anything.

By default it recomputes the numbers and compares them with
``results/encore_final_v1/test_posthoc_various_artists.json``. Use ``--write`` to
save a fresh copy to ``runs/<out>/test_posthoc_various_artists.json``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from baseline_utils import paired_artist_bootstrap  # noqa: E402
from encore_data import load_bundle, load_test_labels  # noqa: E402

VARIOUS_ARTISTS = '0LyfQWJT6nXafLPZqxe9Of'  # Spotify artist id of the "Various Artists" placeholder
NOTE = 'Post-hoc sensitivity analysis after the single locked scoring; not used for model selection.'


def compute(out):
    lock = json.loads((out/'test_lock.json').read_text())
    saved = np.load(out/'test_predictions.npz', allow_pickle=True)
    bundle = load_bundle()
    test = np.flatnonzero(bundle['split'] == 'test')
    if not np.array_equal(saved['track_ids'], bundle['track_ids'][test]):
        raise ValueError('Saved test predictions are not aligned with the bundle test rows.')
    y = load_test_labels(bundle['track_ids'][test]).astype(np.float64)
    artists = bundle['artist_ids'][test]
    keep = artists != VARIOUS_ARTISTS
    mae = {}
    for run in lock['runs']:
        values = [float(np.abs(y[keep] - np.clip(saved[f'{run}_seed{s}'], 0, 100)[keep]).mean()) for s in lock['seeds']]
        mae[run] = [round(float(np.mean(values)), 3), round(float(np.std(values, ddof=1)), 3)]
    seed = lock['seeds'][0]
    ref = np.clip(saved[f"{lock['reference']}_seed{seed}"], 0, 100)
    cand = np.clip(saved[f"{lock['primary']}_seed{seed}"], 0, 100)
    boot = paired_artist_bootstrap(y[keep], ref[keep], cand[keep], artists[keep])
    return dict(excluded_artist=VARIOUS_ARTISTS, tracks=int((~keep).sum()), mae=mae,
                delta=[boot['delta_mae'], boot['delta_mae_95pct']], note=NOTE)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='encore_final_v1', help='run directory under runs/')
    p.add_argument('--write', action='store_true', help='write runs/<out>/test_posthoc_various_artists.json')
    args = p.parse_args()
    result = compute(ROOT/'runs'/args.out)
    print(json.dumps(result, indent=1))
    reference = ROOT/'results'/'encore_final_v1'/'test_posthoc_various_artists.json'
    if reference.exists():
        recorded = json.loads(reference.read_text())
        same = recorded['mae'] == result['mae'] and np.allclose(recorded['delta'][0], result['delta'][0]) \
            and np.allclose(recorded['delta'][1], result['delta'][1])
        print('Matches recorded results/encore_final_v1 file:', same)
    if args.write:
        (ROOT/'runs'/args.out/'test_posthoc_various_artists.json').write_text(json.dumps(result, indent=1)+'\n')
