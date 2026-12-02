"""Train ENCORE metadata baselines; model selection uses validation artists only.

Run: python scripts/train_metadata_baselines.py
Requires NumPy, pandas, scipy, scikit-learn, torch, joblib, threadpoolctl.
"""
import copy
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from baseline_utils import MetadataEncoder, bounded_predictions, metrics, paired_artist_bootstrap
from prepare_data import sha256

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs' / 'metadata_baselines_v1'
SEED = 230
RIDGE_CONFIGS = [{'alpha': value} for value in [1., 10., 100.]]
TREE_CONFIGS = [
    {'max_leaf_nodes': 15, 'min_samples_leaf': 50, 'l2_regularization': 10.},
    {'max_leaf_nodes': 31, 'min_samples_leaf': 50, 'l2_regularization': 10.},
    {'max_leaf_nodes': 31, 'min_samples_leaf': 100, 'l2_regularization': 30.},
]
MLP_CONFIGS = [
    {'hidden': [128, 64], 'dropout': 0.1, 'learning_rate': 0.001, 'weight_decay': 0.0001},
    {'hidden': [128, 64], 'dropout': 0.2, 'learning_rate': 0.0003, 'weight_decay': 0.001},
    {'hidden': [256, 128], 'dropout': 0.2, 'learning_rate': 0.001, 'weight_decay': 0.001},
]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def build_mlp(input_dim, config):
    layers = []
    for width in config['hidden']:
        layers.extend([torch.nn.Linear(input_dim, width), torch.nn.ReLU(), torch.nn.Dropout(config['dropout'])])
        input_dim = width
    layers.append(torch.nn.Linear(input_dim, 1))
    return torch.nn.Sequential(*layers)


def neural_predict(model, x, target_mean, target_scale):
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(batch).flatten() for batch in x.split(4096)]).numpy()
    return bounded_predictions(prediction * target_scale + target_mean)


def fit_mlp(x_train, y_train, x_val, y_val, config, seed, name):
    torch.manual_seed(seed)
    model = build_mlp(x_train.shape[1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    target_mean, target_scale = float(y_train.mean()), float(y_train.std())
    target = torch.from_numpy(((y_train - target_mean) / target_scale).astype(np.float32))
    train_tensor, val_tensor = torch.from_numpy(x_train), torch.from_numpy(x_val)
    generator = torch.Generator().manual_seed(seed)
    history, best_state, best_epoch = [], None, None
    best_mae, patience_reference, stale = np.inf, np.inf, 0
    start = time.perf_counter()
    for epoch in range(1, 61):
        model.train()
        order = torch.randperm(len(target), generator=generator)
        total_loss = 0.
        for indices in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(train_tensor[indices]).flatten()
            loss = torch.nn.functional.mse_loss(prediction, target[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        val_prediction = neural_predict(model, val_tensor, target_mean, target_scale)
        val_mae = float(np.mean(np.abs(y_val - val_prediction)))
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())
        if val_mae < patience_reference - 0.005:
            patience_reference, stale = val_mae, 0
        else:
            stale += 1
        history.append({'run': name, 'epoch': epoch, 'training_mse_standardized': total_loss / len(target), 'validation_mae': val_mae})
        if epoch == 1 or epoch % 5 == 0:
            print(f'{name}: epoch {epoch:02d}, val MAE {val_mae:.4f}, best {best_mae:.4f}', flush=True)
        if stale >= 8:
            break
    model.load_state_dict(best_state)
    checkpoint = {'state_dict': best_state, 'input_dim': x_train.shape[1], 'config': config,
        'target_mean': target_mean, 'target_scale': target_scale, 'seed': seed,
        'best_epoch': best_epoch, 'epochs_run': epoch,
        'trainable_parameters': sum(p.numel() for p in model.parameters())}
    path = RUN / 'models' / f'{name}.pt'
    torch.save(checkpoint, path)
    pd.DataFrame(history).to_csv(RUN / f'{name}_learning_curve.csv', index=False)
    val_prediction = neural_predict(model, val_tensor, target_mean, target_scale)
    train_prediction = neural_predict(model, train_tensor, target_mean, target_scale)
    # Reload inference artifact and require that it reproduces the saved predictions.
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    restored = build_mlp(loaded['input_dim'], loaded['config'])
    restored.load_state_dict(loaded['state_dict'])
    np.testing.assert_allclose(val_prediction, neural_predict(restored, val_tensor, loaded['target_mean'], loaded['target_scale']), rtol=0, atol=1e-6)
    return val_prediction, train_prediction, {k: v for k, v in checkpoint.items() if k != 'state_dict'}, time.perf_counter()-start


def load_development():
    processed = ROOT / 'data' / 'processed'
    metadata = json.loads((processed / 'preparation_metadata.json').read_text())
    if sha256(processed / 'split_manifest.csv') != metadata['manifest_sha256']:
        raise ValueError('Split manifest hash mismatch')
    if sha256(processed / 'single_artist_tracks.csv.gz') != metadata['processed_table_sha256']:
        raise ValueError('Processed table hash mismatch')
    columns = ['track_id', 'artist_id', 'split_group_id', 'split', 'popularity',
               'log1p_followers', 'release_year', 'genres_json']
    parts = []
    for chunk in pd.read_csv(processed / 'single_artist_tracks.csv.gz', usecols=columns, chunksize=10000):
        parts.append(chunk.loc[chunk.split.isin(['train', 'validation'])].copy())
    development = pd.concat(parts, ignore_index=True).sort_values('track_id')
    manifest = pd.read_csv(processed / 'split_manifest.csv', usecols=['track_id', 'artist_id', 'split_group_id', 'split'])
    wanted = manifest.loc[manifest.split.ne('test')].sort_values('track_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(development[wanted.columns].reset_index(drop=True), wanted)
    train = development.loc[development.split.eq('train')].reset_index(drop=True)
    validation = development.loc[development.split.eq('validation')].reset_index(drop=True)
    if set(train.artist_id) & set(validation.artist_id) or set(train.split_group_id) & set(validation.split_group_id):
        raise ValueError('Training/validation group overlap')
    # Artist bootstrap is valid for this validation cohort: shared-asset components
    # that merge different artists are all in training, as audited at preparation.
    if validation.groupby('split_group_id').artist_id.nunique().max() > 1:
        raise ValueError('Validation has linked artists; use component bootstrap instead')
    return train, validation, metadata


def main():
    (RUN / 'models').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    print('Verifying cohort hashes and loading development rows...', flush=True)
    train, val, metadata = load_development()
    config = {
        'experiment': 'metadata_baselines_v1', 'seed': SEED, 'manifest_sha256': metadata['manifest_sha256'],
        'processed_table_sha256': metadata['processed_table_sha256'],
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), ROOT / 'scripts' / 'baseline_utils.py']},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'torch': torch.__version__},
        'device': 'cpu', 'threads': 4, 'predictors': ['log1p_followers', 'release_year', 'genres_json'],
        'encoding': 'Training-only numeric median imputation and standardization; genre multi-hot vocabulary with >=5 distinct training artists; missing and rare/unseen genre flags.',
        'selection': 'Lowest validation track MAE; ties select the first preset configuration. Same validation tracks for all models.',
        'prediction_rule': 'Clip all predictions to the known target range [0,100] before selection and evaluation.',
        'ridge_configs': RIDGE_CONFIGS, 'tree_configs': TREE_CONFIGS, 'mlp_configs': MLP_CONFIGS,
        'tree_fixed': {'learning_rate': 0.08, 'max_iter': 200, 'max_features': 0.5, 'early_stopping': False, 'loss': 'squared_error'},
        'mlp_fixed': {'optimizer': 'AdamW', 'loss': 'MSE on train-standardized targets', 'batch_size': 512, 'max_epochs': 60, 'patience': 8, 'patience_min_delta_mae': 0.005, 'restore': 'Lowest actual validation MAE', 'primary_seed': SEED, 'additional_seeds_for_selected_config': [231, 232]},
        'test_status': 'No fitting, prediction, metric or model selection on test rows.',
    }
    write_json(RUN / 'experiment_config.json', config)
    train[['track_id', 'artist_id']].to_csv(RUN / 'training_ids.csv', index=False)
    encoder = MetadataEncoder(min_genre_artists=5).fit(train)
    x_train, x_val = encoder.transform(train), encoder.transform(val)
    joblib.dump(encoder, RUN / 'models' / 'metadata_encoder.joblib')
    write_json(RUN / 'feature_names.json', encoder.feature_names_)
    print(f'Train {len(train):,}; validation {len(val):,}; {x_train.shape[1]:,} encoded features; CPU with 4 threads.', flush=True)
    y_train, y_val = train.popularity.to_numpy(), val.popularity.to_numpy()
    val_artists = val.artist_id.to_numpy()
    predictions = val[['track_id', 'artist_id', 'split_group_id', 'popularity']].copy()
    selected, trials, chosen = [], [], {}

    def record_selected(name, prediction, training_prediction, parameters, elapsed):
        prediction = bounded_predictions(prediction)
        predictions[name] = prediction
        row = {'model': name, **metrics(y_val, prediction, val_artists),
            'train_mae': metrics(y_train, bounded_predictions(training_prediction), train.artist_id.to_numpy())['mae'],
            'fit_seconds': elapsed}
        selected.append(row)
        chosen[name] = parameters
        pd.DataFrame(selected).to_csv(RUN / 'validation_metrics.csv', index=False)
        predictions.to_csv(RUN / 'validation_predictions.csv', index=False)
        print(f'{name}: validation MAE {row["mae"]:.4f}; RMSE {row["rmse"]:.4f}; artist-macro MAE {row["artist_macro_mae"]:.4f}', flush=True)

    for name, value in [('training_median', float(np.median(y_train))), ('training_mean', float(np.mean(y_train)))]:
        record_selected(name, np.full(len(val), value), np.full(len(train), value), {'constant': value}, 0.)

    sparse_train, sparse_val = sparse.csr_matrix(x_train), sparse.csr_matrix(x_val)
    for family, settings in [('metadata_ridge', RIDGE_CONFIGS), ('metadata_tree', TREE_CONFIGS)]:
        best = None
        for index, parameters in enumerate(settings):
            print(f'Training {family} configuration {index + 1}/3...', flush=True)
            start = time.perf_counter()
            if family == 'metadata_ridge':
                model = Ridge(**parameters, solver='lsqr', tol=1e-6, max_iter=5000)
                training_input, validation_input = sparse_train, sparse_val
            else:
                model = HistGradientBoostingRegressor(**parameters, **config['tree_fixed'], random_state=SEED)
                training_input, validation_input = x_train, x_val
            model.fit(training_input, y_train)
            prediction = bounded_predictions(model.predict(validation_input))
            elapsed = time.perf_counter()-start
            result = metrics(y_val, prediction, val_artists)
            trials.append({'family': family, 'config_index': index, 'config': json.dumps(parameters), **result, 'fit_seconds': elapsed})
            pd.DataFrame(trials).to_csv(RUN / 'tuning_results.csv', index=False)
            print(f'  validation MAE {result["mae"]:.4f}; {elapsed:.1f}s', flush=True)
            if best is None or result['mae'] < best[0]:
                best = (result['mae'], model, prediction, parameters, elapsed, index)
        _, model, prediction, parameters, elapsed, index = best
        artifact = RUN / 'models' / f'{family}.joblib'
        joblib.dump(model, artifact, compress=3)
        np.testing.assert_allclose(prediction, bounded_predictions(joblib.load(artifact).predict(validation_input)), rtol=0, atol=1e-6)
        record_selected(family, prediction, model.predict(training_input), {'config_index': index, **parameters}, elapsed)

    best = None
    for index, parameters in enumerate(MLP_CONFIGS):
        name = f'mlp_config_{index}_seed_{SEED}'
        prediction, training_prediction, details, elapsed = fit_mlp(x_train, y_train, x_val, y_val, parameters, SEED, name)
        result = metrics(y_val, prediction, val_artists)
        trials.append({'family': 'metadata_mlp', 'config_index': index, 'config': json.dumps(parameters), **result, 'fit_seconds': elapsed, 'best_epoch': details['best_epoch'], 'epochs_run': details['epochs_run']})
        pd.DataFrame(trials).to_csv(RUN / 'tuning_results.csv', index=False)
        if best is None or result['mae'] < best[0]:
            best = (result['mae'], prediction, training_prediction, parameters, details, elapsed, name, index)
    _, prediction, training_prediction, parameters, details, elapsed, name, index = best
    record_selected('metadata_mlp', prediction, training_prediction, {'config_index': index, 'checkpoint': f'models/{name}.pt', **details}, elapsed)
    seed_results = [{'seed': SEED, **metrics(y_val, prediction, val_artists), 'best_epoch': details['best_epoch']}]
    for seed in [231, 232]:
        name = f'mlp_selected_seed_{seed}'
        prediction, _, details, _ = fit_mlp(x_train, y_train, x_val, y_val, parameters, seed, name)
        predictions[f'metadata_mlp_seed_{seed}'] = prediction
        seed_results.append({'seed': seed, **metrics(y_val, prediction, val_artists), 'best_epoch': details['best_epoch']})
    pd.DataFrame(seed_results).to_csv(RUN / 'mlp_seed_metrics.csv', index=False)
    predictions.to_csv(RUN / 'validation_predictions.csv', index=False)
    write_json(RUN / 'selected_configs.json', chosen)

    intervals = {}
    for family in ['metadata_ridge', 'metadata_tree', 'metadata_mlp']:
        intervals[family + '_vs_training_median'] = paired_artist_bootstrap(y_val, predictions.training_median, predictions[family], val_artists)
    intervals['metadata_mlp_vs_metadata_tree'] = paired_artist_bootstrap(y_val, predictions.metadata_tree, predictions.metadata_mlp, val_artists)
    write_json(RUN / 'paired_validation_bootstrap.json', intervals)
    quantiles = np.unique(np.quantile(train.log1p_followers, [0.2, 0.4, 0.6, 0.8]))
    bins = np.concatenate(([-np.inf], quantiles, [np.inf]))
    labels = [f'follower_bin_{i+1}' for i in range(len(bins)-1)]
    follower_bins = pd.cut(val.log1p_followers, bins=bins, labels=labels, include_lowest=True)
    subgroup_rows = []
    for bin_name in labels:
        mask = follower_bins.eq(bin_name).to_numpy()
        for model in [row['model'] for row in selected]:
            if mask.any():
                subgroup_rows.append({'follower_bin': bin_name, 'model': model, **metrics(y_val[mask], predictions[model].to_numpy()[mask], val_artists[mask])})
    pd.DataFrame(subgroup_rows).to_csv(RUN / 'validation_follower_bins.csv', index=False)
    write_json(RUN / 'follower_bin_edges.json', {'training_log1p_followers_quantiles': quantiles.tolist(), 'endpoints': ['negative_infinity', 'positive_infinity'], 'labels': labels})
    artifact_hashes = {str(p.relative_to(RUN)): sha256(p) for p in sorted(RUN.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'}
    write_json(RUN / 'artifact_hashes.json', artifact_hashes)
    print('\nCompleted. Validation-only comparison:', flush=True)
    print(pd.DataFrame(selected).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
