"""Assemble every model input for train, validation and test in one fixed row order.

Row order matches the original development bundle (`training_data.npz`): training
rows sorted by track ID, then validation rows sorted by track ID. Test rows,
sorted by track ID, are appended after them. Test labels are kept in a separate
file that only the locked final evaluation opens.

Inputs
- metadata/content encoders fitted on training rows (runs/*_baselines_v1)
- MERT shards: the development cache (SageMaker T4) and the test cache (local)
- semantic lyric vectors from extract_lyrics_local.py
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import joblib
import numpy as np
import pandas as pd

from content_utils import mask_unavailable

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'data/encore_bundle'
SPLITS = ('train', 'validation', 'test')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_frame():
    processed = ROOT/'data/processed'
    prep = json.loads((processed/'preparation_metadata.json').read_text())
    if sha(processed/'split_manifest.csv') != prep['manifest_sha256']:
        raise ValueError('Split manifest changed')
    inputs = prep['model_inputs']
    columns = (['track_id', 'artist_id', 'album_id', 'split_group_id', 'split', 'popularity', 'followers',
                'log1p_followers', 'release_year', 'genres_json', 'has_audio_features', 'has_lyric_features']
               + inputs['spotify_descriptors'] + inputs['precomputed_lyric_features'])
    frame = pd.read_csv(processed/'single_artist_tracks.csv.gz', usecols=columns)
    frame = pd.concat([frame[frame.split.eq(s)].sort_values('track_id') for s in SPLITS], ignore_index=True)
    frame = frame.rename(columns={c: 'spotify__'+c for c in inputs['spotify_descriptors']})
    audio_cols = inputs['precomputed_audio_columns']
    audio = pd.read_csv(ROOT/inputs['precomputed_audio_source'], usecols=['track_id']+audio_cols,
                        dtype={c: np.float32 for c in audio_cols})
    audio = audio[audio.track_id.isin(frame.track_id)].rename(columns={c: 'audio__'+c for c in audio_cols})
    frame = frame.merge(audio, on='track_id', how='left', validate='one_to_one')
    frame = mask_unavailable(frame, ['audio__'+c for c in audio_cols], inputs['precomputed_lyric_features'])
    for split in SPLITS:
        part = frame[frame.split.eq(split)]
        if not part.track_id.is_monotonic_increasing:
            raise ValueError('Row order changed')
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i+1:]:
            if set(frame.artist_id[frame.split.eq(left)]) & set(frame.artist_id[frame.split.eq(right)]):
                raise ValueError(f'Artist overlap between {left} and {right}')
    return frame


def encode(frame, metadata_encoder, content_encoder):
    x_meta = metadata_encoder.transform(frame)
    x_content = content_encoder.transform(frame)
    flags = frame[['has_audio_features', 'has_lyric_features']].to_numpy(dtype=np.float32)
    return x_meta, np.concatenate([x_meta, x_content, flags], axis=1)


def read_shards(folder, lookup, values, available, *, split_sha, model_revision, seen=None):
    """Copy verified shards into the memmap. Returns per-track extraction records."""
    folder = Path(folder)
    summary = json.loads((folder/'extraction_summary.json').read_text())
    if summary['status'] != 'completed':
        raise ValueError(f'{folder}: extraction not completed')
    if summary.get('split_manifest_sha256') != split_sha:
        raise ValueError(f'{folder}: split manifest mismatch')
    if summary.get('model_revision') != model_revision:
        raise ValueError(f'{folder}: MERT model revision mismatch')
    seen = set() if seen is None else seen
    records = []
    for shard in summary['shards']:
        name = Path(shard['shard'])
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Unsafe shard path')
        raw = (folder/shard['shard']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != shard['sha256']:
            raise ValueError('Shard hash mismatch: '+shard['shard'])
        for record in shard['records']:
            track = record['track_id']
            if track not in lookup or track in seen:
                raise ValueError('Unknown or duplicate extraction record: '+track)
            if record['status'] not in ('success', 'failed', 'unavailable_url'):
                raise ValueError('Unknown extraction status: '+record['status'])
            seen.add(track)
        good = [r['track_id'] for r in shard['records'] if r['status'] == 'success']
        with np.load(io.BytesIO(raw), allow_pickle=False) as d:
            means = d['layer_chunk_means']
            if d['track_ids'].tolist() != good or means.shape != (len(good), 6, 13, 768) or not np.isfinite(means).all():
                raise ValueError('Invalid shard: '+shard['shard'])
            rows = np.asarray([lookup[t] for t in good], dtype=np.int64)
            if available[rows].any():
                raise ValueError('Track extracted twice')
            values[rows] = means.astype(np.float16)
            available[rows] = True
        records.extend(dict(r, source=os.path.relpath(folder, ROOT), device=summary['device']) for r in shard['records'])
    return summary, records


def validate_features(features, mert):
    """Check alignment and modality masks without reading the entire audio memmap."""
    n = len(features['track_ids'])
    for key, value in features.items():
        if value.ndim == 0 or len(value) != n:
            raise ValueError('Feature row count mismatch: '+key)
    if len(set(features['track_ids'])) != n:
        raise ValueError('Duplicate feature track IDs')
    if mert.shape != (n, 6, 13, 768) or features['lyric_vectors'].shape != (n, 384):
        raise ValueError('Invalid audio or lyric shape')
    for key in ('x_metadata', 'x_summaries', 'lyric_vectors'):
        if features[key].ndim != 2 or not np.isfinite(features[key]).all():
            raise ValueError('Invalid feature matrix: '+key)
    for key in ('mert_available', 'lyric_available', 'lyric_low_risk', 'lyric_shared_with_training'):
        if features[key].shape != (n,) or features[key].dtype != np.bool_:
            raise ValueError('Invalid modality mask: '+key)
    if np.any(features['lyric_low_risk'] & ~features['lyric_available']):
        raise ValueError('Low-risk lyrics must be available')
    split = features['split']
    if not np.isin(split, SPLITS).all() or any(not np.any(split == s) for s in SPLITS):
        raise ValueError('Invalid or empty split')
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i+1:]:
            if set(features['artist_ids'][split == left]) & set(features['artist_ids'][split == right]):
                raise ValueError('Artist overlap between '+left+' and '+right)
    y = features['y_development']
    if not np.isnan(y[split == 'test']).all() or not np.isfinite(y[split != 'test']).all():
        raise ValueError('Invalid development labels or exposed test labels')


def write_bundle(args, destination):
    """Write only to a fresh staging directory; publication happens in build()."""
    frame = load_frame()
    split_sha = sha(ROOT/'data/processed/split_manifest.csv')
    model_revision = json.loads((ROOT/'configs/mert_model.json').read_text())['model_revision']
    metadata_encoder = joblib.load(ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib')
    content_encoder = joblib.load(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib')
    x_meta, x_summaries = encode(frame, metadata_encoder, content_encoder)
    ids = frame.track_id.to_numpy('<U22')
    lookup = {t: i for i, t in enumerate(ids)}

    lyrics = np.load(ROOT/'data/processed/semantic_lyrics_all_v1/embeddings.npz', allow_pickle=False)
    from download_lyric_model import REVISION
    lyric_summary = json.loads((ROOT/'data/processed/semantic_lyrics_all_v1/extraction_summary.json').read_text())
    if (lyric_summary.get('status') != 'completed' or
            lyric_summary.get('split_manifest_sha256') != split_sha or
            lyric_summary.get('model_revision') != REVISION or
            lyric_summary.get('embeddings_sha256') != sha(ROOT/'data/processed/semantic_lyrics_all_v1/embeddings.npz')):
        raise ValueError('Lyric provenance mismatch')
    if len(set(lyrics['track_ids'])) != len(ids) or set(lyrics['track_ids']) != set(ids):
        raise ValueError('Lyric track IDs do not match the cohort')
    order = pd.Series(np.arange(len(lyrics['track_ids'])), index=lyrics['track_ids']).loc[ids].to_numpy()
    np.testing.assert_array_equal(lyrics['track_ids'][order], ids)
    np.testing.assert_array_equal(lyrics['artist_ids'][order], frame.artist_id.to_numpy())
    np.testing.assert_array_equal(lyrics['split'][order], frame.split.to_numpy())

    values = np.lib.format.open_memmap(destination/'mert.npy', mode='w+', dtype=np.float16, shape=(len(ids), 6, 13, 768))
    values[:] = 0
    available = np.zeros(len(ids), dtype=bool)
    sources = {}
    seen = set()
    for folder in args.mert:
        summary, records = read_shards(ROOT/folder, lookup, values, available,
                                       split_sha=split_sha, model_revision=model_revision, seen=seen)
        sources[str(folder)] = {k: summary[k] for k in ('device', 'precision', 'model_revision', 'success', 'failed',
                                                    'input_manifest_sha256', 'split_manifest_sha256') if k in summary}
    values.flush()
    if seen != set(ids):
        raise ValueError('MERT extraction records do not cover the full cohort (failed downloads must be recorded)')
    split = frame.split.to_numpy('<U10')
    np.savez(destination/'features.npz', track_ids=ids, artist_ids=frame.artist_id.to_numpy('<U22'),
             album_ids=frame.album_id.fillna('').to_numpy('<U22'), split=split,
             x_metadata=x_meta.astype(np.float32), x_summaries=x_summaries.astype(np.float32),
             followers=frame.followers.to_numpy(np.float64), release_year=frame.release_year.to_numpy(np.float64),
             genres_missing=frame.genres_json.eq('[]').to_numpy(),
             mert_available=available,
             lyric_vectors=lyrics['vectors'][order], lyric_available=lyrics['available'][order],
             lyric_low_risk=lyrics['low_risk'][order], lyric_shared_with_training=lyrics['shared_with_training'][order],
             y_development=np.where(split == 'test', np.nan, frame.popularity.to_numpy(np.float32)).astype(np.float32))
    # Test labels live apart so development code cannot read them by accident.
    test = split == 'test'
    np.savez(destination/'test_labels.npz', track_ids=ids[test], y=frame.popularity.to_numpy(np.float32)[test])
    with np.load(destination/'features.npz', allow_pickle=False) as features:
        validate_features(features, values)
    del values
    manifest = {
        'rows': {s: int((split == s).sum()) for s in SPLITS},
        'mert_available': {s: int(available[split == s].sum()) for s in SPLITS},
        'lyric_low_risk': {s: int(lyrics['low_risk'][order][split == s].sum()) for s in SPLITS},
        'metadata_dim': int(x_meta.shape[1]), 'summaries_dim': int(x_summaries.shape[1]),
        'mert_sources': sources,
        'features_sha256': sha(destination/'features.npz'),
        'mert_sha256': sha(destination/'mert.npy'),
        'split_manifest_sha256': split_sha,
        'lyric_model_revision': REVISION,
        'metadata_encoder_sha256': sha(ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib'),
        'content_encoder_sha256': sha(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib'),
        'lyrics_sha256': sha(ROOT/'data/processed/semantic_lyrics_all_v1/embeddings.npz'),
    }
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


def build(args):
    if Path(args.output).is_symlink():
        raise ValueError('Bundle destination must not be a symlink')
    destination = Path(args.output).resolve()
    if destination.exists() and not args.replace:
        raise FileExistsError('Bundle already exists; choose a fresh --output or explicitly use --replace.')
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError('Bundle destination must be a directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.'+destination.name+'-build-', dir=destination.parent))
    backup = None
    try:
        write_bundle(args, staging)
        if destination.exists():
            if not args.replace:
                raise FileExistsError('Bundle destination appeared while building')
            backup = destination.with_name(destination.name+'.backup-'+uuid.uuid4().hex[:12])
            destination.rename(backup)
        try:
            staging.rename(destination)
        except BaseException:
            if backup is not None:
                backup.rename(destination)
            raise
        if backup is not None:
            print('Previous bundle preserved at', backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_bundle():
    """Development-facing view. Test labels are not loaded here."""
    features = dict(np.load(BUNDLE/'features.npz', allow_pickle=False))
    features['mert'] = np.load(BUNDLE/'mert.npy', mmap_mode='r')
    return features


def load_test_labels(track_ids):
    labels = np.load(BUNDLE/'test_labels.npz', allow_pickle=False)
    np.testing.assert_array_equal(labels['track_ids'], track_ids)
    return labels['y']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mert', nargs='+', required=True, help='Folders with MERT shards + extraction_summary.json')
    p.add_argument('--output', type=Path, default=BUNDLE, help='Fresh bundle directory')
    p.add_argument('--replace', action='store_true', help='Replace only after a successful build; retain a backup')
    build(p.parse_args())
