"""Measure the predictive contribution of observed followers, using validation only."""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import train_metadata_baselines as trainer
from baseline_utils import metrics, paired_artist_bootstrap
from prepare_data import sha256

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/follower_ablation_v1'
BASE = ROOT / 'runs/metadata_baselines_v1'


def main():
    (RUN / 'models').mkdir(parents=True, exist_ok=True)
    (RUN / 'sources').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train, val, provenance = trainer.load_development()
    hashes = json.loads((BASE / 'artifact_hashes.json').read_text())
    for name in ['models/metadata_encoder.joblib', 'validation_predictions.csv']:
        if sha256(BASE / name) != hashes[name]: raise ValueError('Baseline artifact changed: ' + name)
    encoder = joblib.load(BASE / 'models/metadata_encoder.joblib')
    x_train, x_val = encoder.transform(train), encoder.transform(val)
    names = encoder.feature_names_
    groups = {
        'followers_only': ['log1p_followers'],
        'followers_release_year': ['log1p_followers', 'release_year'],
        'metadata_without_followers': [n for n in names if n not in ['log1p_followers', 'log1p_followers_missing']],
    }
    config = {'experiment': 'follower_ablation_v1', 'manifest_sha256': provenance['manifest_sha256'],
        'processed_table_sha256': provenance['processed_table_sha256'], 'feature_groups': groups,
        'configs': trainer.MLP_CONFIGS, 'primary_seed': 230, 'repeat_seeds': [231, 232],
        'training': 'Same CPU trainer, MSE, AdamW, batch size 512, max 60 epochs and validation MAE stopping as metadata baseline.',
        'selection': 'Three preset configurations selected on validation MAE at seed 230; repeat selected settings, retain seed 230 primary result.',
        'preprocessing': 'Reuse training-fitted metadata encoder; select columns without refitting on validation.',
        'interpretation': 'Retrained feature-set comparison, not a causal effect or a decomposition of variance explained; network parameter counts differ.',
        'test_evaluated': False}
    paths = [Path(__file__), ROOT / 'scripts/train_metadata_baselines.py', ROOT / 'scripts/baseline_utils.py']
    for path in paths: shutil.copy2(path, RUN / 'sources' / path.name)
    config['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    trainer.write_json(RUN / 'experiment_config.json', config)
    base = pd.read_csv(BASE / 'validation_predictions.csv').set_index('track_id').loc[val.track_id].reset_index()
    np.testing.assert_allclose(base.popularity, val.popularity, rtol=0, atol=0)
    predictions = base[['track_id', 'artist_id', 'split_group_id', 'popularity', 'training_median', 'metadata_mlp', 'metadata_mlp_seed_231', 'metadata_mlp_seed_232']].copy()
    y_train, y_val = train.popularity.to_numpy(), val.popularity.to_numpy()
    artists = val.artist_id.to_numpy()
    rows = [{'model': m, **metrics(y_val, predictions[m], artists)} for m in ['training_median', 'metadata_mlp']]
    trials, seeds, selected = [], [], {}
    trainer.RUN = RUN
    for family, columns in groups.items():
        indices = [names.index(c) for c in columns]
        a, b = x_train[:, indices].copy(), x_val[:, indices].copy()
        best = None
        for index, parameters in enumerate(trainer.MLP_CONFIGS):
            name = f'{family}_config_{index}_seed_230'
            prediction, _, details, elapsed = trainer.fit_mlp(a, y_train, b, y_val, parameters, 230, name)
            result = metrics(y_val, prediction, artists)
            trials.append({'model': family, 'config_index': index, **result, 'seconds': elapsed, 'best_epoch': details['best_epoch']})
            pd.DataFrame(trials).to_csv(RUN / 'tuning_results.csv', index=False)
            if best is None or result['mae'] < best[0]: best = (result['mae'], prediction, details, name, index)
        _, prediction, details, name, index = best
        predictions[family] = prediction
        rows.append({'model': family, **metrics(y_val, prediction, artists)})
        selected[family] = {'checkpoint': f'models/{name}.pt', 'config_index': index, **details}
        seeds.append({'model': family, 'seed': 230, **metrics(y_val, prediction, artists)})
        for seed in [231, 232]:
            prediction, _, _, _ = trainer.fit_mlp(a, y_train, b, y_val, details['config'], seed, f'{family}_selected_seed_{seed}')
            predictions[f'{family}_seed_{seed}'] = prediction
            seeds.append({'model': family, 'seed': seed, **metrics(y_val, prediction, artists)})
        pd.DataFrame(rows).to_csv(RUN / 'validation_metrics.csv', index=False)
        pd.DataFrame(seeds).to_csv(RUN / 'seed_metrics.csv', index=False)
        predictions.to_csv(RUN / 'validation_predictions.csv', index=False)
        trainer.write_json(RUN / 'selected_configs.json', selected)
        print(f'Completed {family}: primary MAE {rows[-1]["mae"]:.4f}', flush=True)
    intervals = {}
    for reference, candidate in [('training_median', 'followers_only'), ('followers_only', 'metadata_mlp'), ('metadata_without_followers', 'metadata_mlp'), ('followers_only', 'followers_release_year')]:
        intervals[candidate + '_vs_' + reference] = paired_artist_bootstrap(y_val, predictions[reference], predictions[candidate], artists)
    trainer.write_json(RUN / 'paired_validation_bootstrap.json', intervals)
    scores = pd.DataFrame(rows).set_index('model')
    constant = float(scores.loc['training_median', 'mae'])
    full = float(scores.loc['metadata_mlp', 'mae'])
    follower = float(scores.loc['followers_only', 'mae'])
    summary = {'primary_validation_mae': scores.mae.to_dict(),
        'followers_fraction_of_full_metadata_mae_reduction_vs_constant': (constant-follower)/(constant-full),
        'definition': '(constant MAE - followers-only MAE) / (constant MAE - full metadata MAE); not variance explained or causal attribution.',
        'test_evaluated': False}
    trainer.write_json(RUN / 'summary.json', summary)
    trainer.write_json(RUN / 'artifact_hashes.json', {str(p.relative_to(RUN)): sha256(p) for p in sorted(RUN.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4): main()
