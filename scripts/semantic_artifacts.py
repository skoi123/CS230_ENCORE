"""Validate frozen lyric artifacts against reviewed, label-free extraction inputs."""
import gzip
import hashlib
import io
import json

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_embeddings(raw, summary, expected_ids, config):
    """Also used by supervised workers before exposing embeddings to training."""
    for key in ('model', 'model_revision', 'model_file_sha256', 'input_sha256', 'split_manifest_sha256'):
        if summary[key] != config[key]:
            raise ValueError('Semantic provenance differs: '+key)
    if (summary['status'] != 'completed' or summary['test_scored'] or
            summary['trainable_parameters'] != 0 or summary['dimension'] != 384 or
            summary['frozen_parameters'] != 117653760 or sha(raw) != summary['embeddings_sha256']):
        raise ValueError('Unexpected semantic extraction result')
    if summary['precision'] == 'float16 autocast' and summary['float16_reference_min_cosine'] < .999:
        raise ValueError('Precision reference failed')
    data = dict(np.load(io.BytesIO(raw), allow_pickle=False))
    if set(data) != set(expected_ids) | {'vectors', 'chunk_counts', 'cap_flags'}:
        raise ValueError('Unexpected semantic fields')
    for key, value in expected_ids.items():
        np.testing.assert_array_equal(data[key], value, err_msg='Semantic identity differs: '+key)
    n = len(data['track_ids']); available = data['available']
    if (len(set(data['track_ids'])) != n or set(data['split']) != {'train', 'validation'} or
            set(data['artist_ids'][data['split'] == 'train']) & set(data['artist_ids'][data['split'] == 'validation'])):
        raise ValueError('Invalid development membership')
    if any(data[k].dtype != bool for k in ('available', 'low_risk', 'shared_with_training')):
        raise ValueError('Expected boolean availability')
    if np.any(data['low_risk'] & ~available):
        raise ValueError('Low-risk text without available text')
    vectors = data['vectors']; counts = data['chunk_counts']; caps = data['cap_flags']
    if vectors.shape != (n, 384) or vectors.dtype != np.float16 or not np.isfinite(vectors).all():
        raise ValueError('Invalid semantic vectors')
    if counts.shape != (n,) or counts.dtype.kind not in 'iu' or caps.shape != (n, 2) or caps.dtype != bool:
        raise ValueError('Invalid semantic coverage')
    if np.any(vectors[~available] != 0) or np.any(counts[~available] != 0) or np.any(caps[~available]):
        raise ValueError('Missing text has nonzero features')
    if np.any(counts[available] < 1) or np.any(counts[available] > 16):
        raise ValueError('Unexpected chunk counts')
    if not np.allclose(np.linalg.norm(vectors[available].astype(np.float32), axis=1), 1, atol=.005):
        raise ValueError('Vectors are not normalized')
    if summary['tracks'] != n or summary['available'] != int(available.sum()) or summary['low_risk'] != int(data['low_risk'].sum()):
        raise ValueError('Semantic counts differ')
    return data


def validate_shards(files, data, summary, text_gzip):
    """Independently verify exact-text deduplication and per-track vector mapping."""
    if sha(text_gzip) != summary['input_sha256']['texts.jsonl.gz']:
        raise ValueError('Text input changed')
    records = [json.loads(line) for line in gzip.decompress(text_gzip).decode().splitlines()]
    track_hash = {}; unique = set()
    for record in records:
        digest = sha(record['text'].encode())
        if digest != record['encoding_sha256'] or record['track_id'] in track_hash:
            raise ValueError('Invalid exact text hash or duplicate track')
        track_hash[record['track_id']] = digest; unique.add(digest)
    if set(track_hash) != set(data['track_ids'][data['available']]):
        raise ValueError('Text membership differs')
    mapped = {}; ordered = []; cap_counts = np.zeros(2, dtype=int)
    for index, receipt in enumerate(summary['shards']):
        name = 'lyric-shard-%05d.npz' % index
        if receipt['shard'] != name or sha(files[name]) != receipt['sha256'] or json.loads(files[name+'.json']) != receipt:
            raise ValueError('Invalid shard receipt')
        if receipt['model_revision'] != summary['model_revision'] or receipt['text_manifest_sha256'] != sha(text_gzip):
            raise ValueError('Shard provenance differs')
        shard = dict(np.load(io.BytesIO(files[name]), allow_pickle=False))
        if set(shard) != {'encoding_sha256', 'vectors', 'chunk_counts', 'cap_flags'}:
            raise ValueError('Unexpected shard fields')
        keys = shard['encoding_sha256'].tolist(); n = len(keys)
        if n != receipt['unique_texts'] or n > 256 or n < 1 or shard['vectors'].shape != (n, 384) or shard['chunk_counts'].shape != (n,) or shard['cap_flags'].shape != (n, 2):
            raise ValueError('Invalid shard dimensions')
        if shard['vectors'].dtype != np.float16 or shard['cap_flags'].dtype != bool or shard['chunk_counts'].dtype.kind not in 'iu':
            raise ValueError('Invalid shard dtypes')
        for i, key in enumerate(keys):
            if key in mapped:
                raise ValueError('Duplicate exact text')
            mapped[key] = (shard['vectors'][i], shard['chunk_counts'][i], shard['cap_flags'][i])
        cap_counts += shard['cap_flags'].sum(axis=0); ordered.extend(keys)
    if ordered != sorted(unique) or len(unique) != summary['unique_exact_texts']:
        raise ValueError('Exact-text coverage differs')
    for i, track in enumerate(data['track_ids']):
        if track in track_hash:
            v, count, caps = mapped[track_hash[track]]
            np.testing.assert_array_equal(v, data['vectors'][i])
            np.testing.assert_array_equal(caps, data['cap_flags'][i])
            if count != data['chunk_counts'][i]:
                raise ValueError('Chunk mapping differs')
    if cap_counts.tolist() != [summary['character_capped_unique_texts'], summary['chunk_capped_unique_texts']]:
        raise ValueError('Cap counts differ')
    return len(mapped)
