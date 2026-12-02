"""Score the locked models on the held-out test artists, once.

Protocol
1. `--lock` writes runs/<out>/test_lock.json: the model list chosen from
   validation results, the checkpoint hashes and the reference model. It refuses
   to overwrite an existing lock.
2. `--score` loads exactly those checkpoints (trained on training rows and
   early-stopped on validation; nothing is refitted), predicts every test track,
   and writes the predictions plus their SHA-256 *before* reading test labels.
   It then scores MAE (primary), RMSE, Spearman and artist-macro MAE, paired
   artist-bootstrap intervals against the reference, follower-quintile
   (cold-start) breakdowns and within-artist pair accuracy. It refuses to run twice.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts')); sys.path.insert(0, str(ROOT/'scripts/aws'))
from artist_pairs import pair_metrics  # noqa: E402
from baseline_utils import paired_artist_bootstrap  # noqa: E402
from encore_data import load_bundle, load_test_labels  # noqa: E402
from encore_train import Data, make_forward, make_model, make_predict, parse, safe  # noqa: E402
from residual_fusion_models import follower_buckets  # noqa: E402
from train_mert_heads_worker import score  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock(args, out):
    path = out/'test_lock.json'
    if path.exists():
        raise SystemExit('Test lock already exists; the selection is final.')
    checkpoints = {f'{safe(r)}_seed{s}': sha(out/f'{safe(r)}_seed{s}.pt') for r in args.runs for s in args.seeds}
    path.write_text(json.dumps(dict(runs=args.runs, seeds=args.seeds, reference=args.reference, primary=args.primary,
                                    checkpoints_sha256=checkpoints, rationale=args.rationale), indent=2)+'\n')
    print('Locked', len(checkpoints), 'checkpoints')


TEST_INTERPRETATION = ('Held-out test interval (paired artist bootstrap, seed-230 models), for models locked '
                       'on validation before scoring; not adjusted for training randomness.')


def relabel_test_intervals(results):
    """paired_artist_bootstrap() labels its output as a validation interval; these are test intervals."""
    for entry in results.get('bootstrap_vs_reference', {}).values():
        entry['interpretation'] = TEST_INTERPRETATION
        if 'lowest_follower_quintile' in entry:
            entry['lowest_follower_quintile']['interpretation'] = TEST_INTERPRETATION


def score_test(args, out):
    locked = json.loads((out/'test_lock.json').read_text())
    if (out/'test_metrics.json').exists():
        raise SystemExit('Test set already scored.')
    bundle = load_bundle()
    split = bundle['split']
    rows = np.arange(len(split))
    train = np.flatnonzero(split == 'train'); val = np.flatnonzero(split == 'validation'); test = np.flatnonzero(split == 'test')
    data = Data(bundle, rows, train, val, args.device)
    predictions = {}
    for run_id, digest in locked['checkpoints_sha256'].items():
        path = out/f'{run_id}.pt'
        if sha(path) != digest:
            raise ValueError('Checkpoint changed after lock: '+run_id)
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        family, options = parse(ckpt['run'])
        model = make_model(family, options, data.contexts['x_metadata'].shape[1], data.contexts['x_summaries'].shape[1])
        model.load_state_dict(ckpt['state_dict']); model.to(args.device)
        forward, _ = make_forward(model, family, data)
        predict = make_predict(model, forward, ckpt['target_mean'], ckpt['target_scale'])
        # Sanity: validation predictions must match the development run exactly.
        dev = np.load(out/'predictions.npz')
        np.testing.assert_allclose(predict(val), dev[run_id][dev['val']], atol=2e-3)
        predictions[run_id] = predict(test).astype(np.float32)
        print('predicted', run_id, flush=True)
    np.savez(out/'test_predictions.npz', track_ids=bundle['track_ids'][test], **predictions)
    receipt = dict(test_predictions_sha256=sha(out/'test_predictions.npz'), lock_sha256=sha(out/'test_lock.json'))
    (out/'test_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    # Labels are opened only now.
    y = load_test_labels(bundle['track_ids'][test]).astype(np.float64)
    artists = bundle['artist_ids'][test]
    is_train = np.zeros(len(split), bool); is_train[train] = True
    buckets = follower_buckets(bundle['x_metadata'][:, 0], is_train)[0][test]
    results = dict(receipt=receipt, tracks=int(len(test)), artists=int(len(set(artists))), per_run={}, families={})
    for run_id, p in predictions.items():
        clipped = np.clip(p, 0, 100)
        results['per_run'][run_id] = dict(**score(y, clipped, artists), pairs=pair_metrics(y, p, artists),
                                          mae_by_follower_quintile=[float(np.abs(y-clipped)[buckets == k].mean()) for k in range(5)])
    for run in locked['runs']:
        ids = [f'{safe(run)}_seed{s}' for s in locked['seeds']]
        maes = [results['per_run'][i]['mae'] for i in ids]
        ensemble = np.clip(np.mean([predictions[i] for i in ids], axis=0), 0, 100)
        results['families'][run] = dict(seed_mae_mean=float(np.mean(maes)), seed_mae_sd=float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.,
                                        seed_ensemble=score(y, ensemble, artists))
    ref = f"{safe(locked['reference'])}_seed{locked['seeds'][0]}"
    results['bootstrap_vs_reference'] = {}
    for run in locked['runs']:
        if run == locked['reference']:
            continue
        cand = f'{safe(run)}_seed{locked["seeds"][0]}'
        results['bootstrap_vs_reference'][run] = paired_artist_bootstrap(
            y, np.clip(predictions[ref], 0, 100), np.clip(predictions[cand], 0, 100), artists)
        low = buckets == 0
        results['bootstrap_vs_reference'][run]['lowest_follower_quintile'] = paired_artist_bootstrap(
            y[low], np.clip(predictions[ref], 0, 100)[low], np.clip(predictions[cand], 0, 100)[low], artists[low])
    relabel_test_intervals(results)
    (out/'test_metrics.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results['families'], indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='encore_final_v1')
    p.add_argument('--lock', action='store_true')
    p.add_argument('--score', action='store_true')
    p.add_argument('--runs', nargs='+')
    p.add_argument('--seeds', nargs='+', type=int, default=[230, 231, 232])
    p.add_argument('--reference', default='metadata_reference')
    p.add_argument('--primary')
    p.add_argument('--rationale', default='')
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    args = p.parse_args()
    out = ROOT/'runs'/args.out
    if args.lock:
        lock(args, out)
    if args.score:
        score_test(args, out)
