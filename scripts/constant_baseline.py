"""Score the training-median baseline on development splits only; never opens test labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from encore_data import BUNDLE
from evaluation_metrics import score


def evaluate(features):
    split = features['split']
    train, val = split == 'train', split == 'validation'
    y = features['y_development']
    if not train.any() or not val.any() or not np.isfinite(y[train | val]).all():
        raise ValueError('Finite training and validation labels are required')
    constant = float(np.median(y[train]))
    return dict(model='training_median', constant=constant,
                train=score(y[train].astype(float), np.full(train.sum(), constant), features['artist_ids'][train]),
                validation=score(y[val].astype(float), np.full(val.sum(), constant), features['artist_ids'][val]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, default=BUNDLE/'features.npz')
    args = p.parse_args()
    with np.load(args.features, allow_pickle=False) as features:
        result = evaluate(features)
    # Constant predictions have undefined Spearman correlation.
    for part in ('train', 'validation'):
        result[part]['spearman'] = None
    print(json.dumps(result, indent=2, allow_nan=False))
