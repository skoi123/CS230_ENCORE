"""Compare supplied content summaries with metadata on the locked ENCORE cohort."""
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import train_metadata_baselines as trainer
from baseline_utils import metrics, paired_artist_bootstrap
from content_utils import ContentEncoder, mask_unavailable
from prepare_data import sha256

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs' / 'content_baselines_v1'
METADATA_RUN = ROOT / 'runs' / 'metadata_baselines_v1'
FAMILIES = ['audio_only', 'lyrics_only', 'content_only', 'metadata_availability', 'metadata_audio', 'metadata_content']
REPEATED_FAMILIES = ['content_only', 'metadata_availability', 'metadata_audio', 'metadata_content']


def main():
    (RUN / 'models').mkdir(parents=True, exist_ok=True)
    (RUN / 'sources').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, val, provenance = trainer.load_development()
    expected = json.loads((METADATA_RUN / 'artifact_hashes.json').read_text())
    for name in ['models/metadata_encoder.joblib', 'validation_predictions.csv', 'validation_metrics.csv']:
        if sha256(METADATA_RUN / name) != expected[name]:
            raise ValueError('Metadata baseline artifact changed: ' + name)
    prep = provenance['model_inputs']
    raw_audio = ROOT / prep['precomputed_audio_source']
    if sha256(raw_audio) != provenance['provenance']['source_sha256'][str(raw_audio.relative_to(ROOT))]:
        raise ValueError('Audio source changed')
    spotify_source = prep['spotify_descriptors']
    lyric_columns = prep['precomputed_lyric_features']
    wanted = set(train.track_id) | set(val.track_id)
    columns = ['track_id', 'has_audio_features', 'has_lyric_features'] + spotify_source + lyric_columns
    chunks = []
    for chunk in pd.read_csv(ROOT / 'data/processed/single_artist_tracks.csv.gz', usecols=columns, chunksize=10000):
        chunks.append(chunk.loc[chunk.track_id.isin(wanted)])
    content = pd.concat(chunks, ignore_index=True).rename(columns={c: 'spotify__' + c for c in spotify_source})
    print('Reading and joining 207 audio summaries by track_id...', flush=True)
    audio_source = prep['precomputed_audio_columns']
    audio = pd.read_csv(raw_audio, usecols=['track_id'] + audio_source, dtype={c: np.float32 for c in audio_source})
    if not audio.track_id.is_unique:
        raise ValueError('Duplicate audio keys')
    audio = audio.loc[audio.track_id.isin(wanted)].rename(columns={c: 'audio__' + c for c in audio_source})
    audio_columns = ['audio__' + c for c in audio_source]
    descriptor_columns = ['spotify__' + c for c in spotify_source]
    content = content.merge(audio, on='track_id', how='left', validate='one_to_one')
    del audio, chunks
    content = mask_unavailable(content, audio_columns, lyric_columns)
    train = train.merge(content, on='track_id', how='left', validate='one_to_one')
    val = val.merge(content, on='track_id', how='left', validate='one_to_one')
    numeric_columns = descriptor_columns + audio_columns + lyric_columns
    encoder = ContentEncoder(numeric_columns).fit(train)
    joblib.dump(encoder, RUN / 'models/content_encoder.joblib')
    content_train, content_val = encoder.transform(train), encoder.transform(val)
    metadata_encoder = joblib.load(METADATA_RUN / 'models/metadata_encoder.joblib')
    metadata_train, metadata_val = metadata_encoder.transform(train), metadata_encoder.transform(val)
    joblib.dump(metadata_encoder, RUN / 'models/metadata_encoder.joblib')
    masks = ['has_audio_features', 'has_lyric_features']
    mask_train, mask_val = train[masks].to_numpy(dtype=np.float32), val[masks].to_numpy(dtype=np.float32)
    n_audio = len(descriptor_columns) + len(audio_columns)

    def features(family, values, metadata_values, mask_values):
        if family == 'audio_only': return np.concatenate([values[:, :n_audio], mask_values[:, :1]], axis=1)
        if family == 'lyrics_only': return np.concatenate([values[:, n_audio:], mask_values[:, 1:]], axis=1)
        if family == 'content_only': return np.concatenate([values, mask_values], axis=1)
        if family == 'metadata_availability': return np.concatenate([metadata_values, mask_values], axis=1)
        if family == 'metadata_audio': return np.concatenate([metadata_values, values[:, :n_audio], mask_values[:, :1]], axis=1)
        if family == 'metadata_content': return np.concatenate([metadata_values, values, mask_values], axis=1)
        raise ValueError(family)

    base = pd.read_csv(METADATA_RUN / 'validation_predictions.csv')
    predictions = val[['track_id', 'artist_id', 'split_group_id', 'popularity', 'has_audio_features', 'has_lyric_features']].merge(base.drop(columns=['artist_id', 'split_group_id', 'popularity']), on='track_id', validate='one_to_one')
    np.testing.assert_allclose(predictions.popularity, base.set_index('track_id').loc[predictions.track_id, 'popularity'], rtol=0, atol=0)
    if predictions.track_id.tolist() != val.track_id.tolist():
        raise ValueError('Prediction row order changed')
    config = {
        'experiment': 'content_baselines_v1', 'seed': 230, 'manifest_sha256': provenance['manifest_sha256'],
        'processed_table_sha256': provenance['processed_table_sha256'],
        'audio_source_sha256': sha256(raw_audio), 'metadata_run': 'metadata_baselines_v1',
        'families': FAMILIES, 'configs_per_family': trainer.MLP_CONFIGS,
        'same_trainer_as_metadata': True, 'device': 'cpu', 'threads': 4,
        'training': {'loss': 'MSE on train-standardized targets', 'optimizer': 'AdamW', 'batch_size': 512, 'max_epochs': 60, 'patience': 8, 'patience_min_delta_mae': 0.005},
        'primary_seed': 230, 'additional_seeds': [231, 232], 'repeated_families': REPEATED_FAMILIES,
        'audio_inputs': descriptor_columns + audio_columns, 'lyric_inputs': lyric_columns,
        'audio_semantics': '13 Spotify descriptors plus 207 static supplied summaries; no waveform or MERT.',
        'lyric_semantics': 'Six supplied stylometric summaries; no text embeddings.',
        'preprocessing': 'Fixed signed log1p on content values, train-only median imputation/standardization, z-scores clipped to [-10,10]; explicit modality availability flags.',
        'metadata_preprocessing': 'Reuse frozen metadata-baseline encoder.',
        'selection': 'Lowest validation track MAE among three presets, primary seed 230; checkpoint selection uses validation MAE.',
        'complete_case_analysis': 'Evaluate the same fitted models on the identical validation subset with finite audio and lyric summaries; no retraining on that subset.',
        'test_status': 'No test prediction, metrics or selection.',
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__},
    }
    sources = [Path(__file__), ROOT / 'scripts/content_utils.py', ROOT / 'scripts/train_metadata_baselines.py', ROOT / 'scripts/baseline_utils.py']
    for path in sources: shutil.copy2(path, RUN / 'sources' / path.name)
    config['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    trainer.write_json(RUN / 'experiment_config.json', config)
    trainer.write_json(RUN / 'feature_names.json', {'content_numeric': numeric_columns, 'metadata': metadata_encoder.feature_names_, 'availability_flags': masks})
    train[['track_id', 'artist_id']].to_csv(RUN / 'training_ids.csv', index=False)
    # Reuse the exact metadata trainer without changing its source or old artifacts.
    # This process writes its new model checkpoints/curves under the content run.
    trainer.RUN = RUN
    y_train, y_val, artists = train.popularity.to_numpy(), val.popularity.to_numpy(), val.artist_id.to_numpy()
    rows, trials, chosen, seed_rows = [], [], {}, []
    for name in ['metadata_ridge', 'metadata_tree', 'metadata_mlp']:
        rows.append({'model': name, **metrics(y_val, predictions[name], artists)})
    print(f'Training {len(train):,} tracks; evaluating {len(val):,}; supplied content dimensions {len(numeric_columns)} + masks.', flush=True)
    for family in FAMILIES:
        x_train = features(family, content_train, metadata_train, mask_train)
        x_val = features(family, content_val, metadata_val, mask_val)
        best = None
        for index, params in enumerate(trainer.MLP_CONFIGS):
            name = f'{family}_config_{index}_seed_230'
            prediction, train_prediction, details, elapsed = trainer.fit_mlp(x_train, y_train, x_val, y_val, params, 230, name)
            result = metrics(y_val, prediction, artists)
            trials.append({'family': family, 'config_index': index, 'parameters': json.dumps(params), **result, 'fit_seconds': elapsed, 'best_epoch': details['best_epoch'], 'epochs_run': details['epochs_run']})
            pd.DataFrame(trials).to_csv(RUN / 'tuning_results.csv', index=False)
            if best is None or result['mae'] < best[0]:
                best = (result['mae'], prediction, train_prediction, details, name, index)
        _, prediction, train_prediction, details, name, index = best
        predictions[family] = prediction
        rows.append({'model': family, **metrics(y_val, prediction, artists), 'train_mae': float(np.mean(np.abs(y_train-train_prediction)))})
        chosen[family] = {'checkpoint': f'models/{name}.pt', 'config_index': index, **details}
        seed_rows.append({'model': family, 'seed': 230, **metrics(y_val, prediction, artists)})
        if family in REPEATED_FAMILIES:
            for seed in [231, 232]:
                name = f'{family}_selected_seed_{seed}'
                prediction, _, _, _ = trainer.fit_mlp(x_train, y_train, x_val, y_val, details['config'], seed, name)
                predictions[f'{family}_seed_{seed}'] = prediction
                seed_rows.append({'model': family, 'seed': seed, **metrics(y_val, prediction, artists)})
        pd.DataFrame(rows).to_csv(RUN / 'validation_metrics.csv', index=False)
        pd.DataFrame(seed_rows).to_csv(RUN / 'seed_metrics.csv', index=False)
        predictions.to_csv(RUN / 'validation_predictions.csv', index=False)
        trainer.write_json(RUN / 'selected_configs.json', chosen)
        print(f'Completed {family}: primary validation MAE {rows[-1]["mae"]:.4f}', flush=True)

    complete = (val.has_audio_features & val.has_lyric_features).to_numpy()
    subset_rows = []
    for scope, mask in [('complete_audio_lyric_summaries', complete), ('missing_audio_or_lyric_summaries', ~complete)]:
        for row in rows:
            if mask.any(): subset_rows.append({'scope': scope, 'model': row['model'], **metrics(y_val[mask], predictions[row['model']].to_numpy()[mask], artists[mask])})
    pd.DataFrame(subset_rows).to_csv(RUN / 'validation_subset_metrics.csv', index=False)
    comparisons = [('metadata_mlp', 'metadata_content'), ('metadata_mlp', 'metadata_audio'), ('metadata_availability', 'metadata_content'), ('metadata_audio', 'metadata_content')]
    intervals = {candidate + '_vs_' + reference: paired_artist_bootstrap(y_val, predictions[reference], predictions[candidate], artists) for reference, candidate in comparisons}
    trainer.write_json(RUN / 'paired_validation_bootstrap.json', intervals)
    trainer.write_json(RUN / 'run_summary.json', {'training_tracks': len(train), 'validation_tracks': len(val), 'validation_complete_summary_tracks': int(complete.sum()), 'elapsed_seconds': time.perf_counter()-start, 'test_evaluated': False})
    trainer.write_json(RUN / 'artifact_hashes.json', {str(p.relative_to(RUN)): sha256(p) for p in sorted(RUN.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
