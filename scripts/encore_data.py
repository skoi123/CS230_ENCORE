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
from pathlib import Path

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
    if set(frame.artist_id[frame.split.eq('train')]) & set(frame.artist_id[frame.split.ne('train')]):
        raise ValueError('Artist overlap between training and held-out rows')
    return frame


def encode(frame, metadata_encoder, content_encoder):
    x_meta = metadata_encoder.transform(frame)
    x_content = content_encoder.transform(frame)
    flags = frame[['has_audio_features', 'has_lyric_features']].to_numpy(dtype=np.float32)
    return x_meta, np.concatenate([x_meta, x_content, flags], axis=1)


def read_shards(folder, lookup, values, available, expect_device=None):
    """Copy verified shards into the memmap. Returns per-track extraction records."""
    folder = Path(folder)
    summary = json.loads((folder/'extraction_summary.json').read_text())
    if summary['status'] != 'completed':
        raise ValueError(f'{folder}: extraction not completed')
    if expect_device and summary['device'] != expect_device:
        raise ValueError(f'{folder}: unexpected device {summary["device"]}')
    records = []
    for shard in summary['shards']:
        raw = (folder/shard['shard']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != shard['sha256']:
            raise ValueError('Shard hash mismatch: '+shard['shard'])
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
        records.extend(dict(r, source=str(folder.relative_to(ROOT)), device=summary['device']) for r in shard['records'])
    return summary, records


def build(args):
    BUNDLE.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    metadata_encoder = joblib.load(ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib')
    content_encoder = joblib.load(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib')
    x_meta, x_summaries = encode(frame, metadata_encoder, content_encoder)
    ids = frame.track_id.to_numpy('<U22')
    lookup = {t: i for i, t in enumerate(ids)}

    lyrics = np.load(ROOT/'data/processed/semantic_lyrics_all_v1/embeddings.npz', allow_pickle=False)
    order = pd.Series(np.arange(len(lyrics['track_ids'])), index=lyrics['track_ids']).loc[ids].to_numpy()
    np.testing.assert_array_equal(lyrics['track_ids'][order], ids)

    values = np.lib.format.open_memmap(BUNDLE/'mert.npy', mode='w+', dtype=np.float16, shape=(len(ids), 6, 13, 768))
    available = np.zeros(len(ids), dtype=bool)
    sources = {}
    for folder in args.mert:
        summary, records = read_shards(ROOT/folder, lookup, values, available)
        sources[folder] = {k: summary[k] for k in ('device', 'precision', 'model_revision', 'success', 'failed',
                                                    'input_manifest_sha256', 'split_manifest_sha256') if k in summary}
    values.flush()
    split = frame.split.to_numpy('<U10')
    np.savez(BUNDLE/'features.npz', track_ids=ids, artist_ids=frame.artist_id.to_numpy('<U22'),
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
    np.savez(BUNDLE/'test_labels.npz', track_ids=ids[test], y=frame.popularity.to_numpy(np.float32)[test])
    manifest = {
        'rows': {s: int((split == s).sum()) for s in SPLITS},
        'mert_available': {s: int(available[split == s].sum()) for s in SPLITS},
        'lyric_low_risk': {s: int(lyrics['low_risk'][order][split == s].sum()) for s in SPLITS},
        'metadata_dim': int(x_meta.shape[1]), 'summaries_dim': int(x_summaries.shape[1]),
        'mert_sources': sources,
        'features_sha256': sha(BUNDLE/'features.npz'),
        'metadata_encoder_sha256': sha(ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib'),
        'content_encoder_sha256': sha(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib'),
        'lyrics_sha256': sha(ROOT/'data/processed/semantic_lyrics_all_v1/embeddings.npz'),
    }
    (BUNDLE/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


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
    build(p.parse_args())
