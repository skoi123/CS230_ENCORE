"""Local frozen multilingual lyric extraction for train, validation and test.

Same text cleaning, risk flags and encoder policy as audit_semantic_lyrics.py and
aws/extract_semantic_lyrics_worker.py (128-token chunks, at most 16 uniformly
selected, token-count-weighted mean of normalized chunk vectors, renormalized).
The AWS job never produced verified output, so this replaces it and also covers
the test split. Risk rules that depend on other rows (the many-training-titles
flag and the seen-in-training flag) use training rows only. No popularity
targets are read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from semantic_lyric_encoder import chunk_text, encode_chunks, load_encoder

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ['many_training_titles_flag', 'very_short_character_flag', 'very_long_character_flag',
         'replacement_character_flag', 'chapter_title_flag', 'markup_or_url_flag']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_frame():
    columns = ['track_id', 'artist_id', 'split', 'track_name', 'has_lyric_text', 'lyrics_clean', 'lyric_words']
    frame = pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz', usecols=columns)
    frame = pd.concat([frame[frame.split.eq(s)].sort_values('track_id') for s in ('train', 'validation', 'test')],
                      ignore_index=True)
    text = frame.lyrics_clean.fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    available = frame.has_lyric_text.to_numpy() & text.ne('').to_numpy()
    hashes = text.str.casefold().map(lambda t: hashlib.sha256(t.encode()).hexdigest())
    train = frame.split.eq('train').to_numpy()
    titles = frame.track_name.fillna('').str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    groups = pd.DataFrame({'h': hashes[train & available], 't': titles[train & available]}).groupby('h').t.nunique()
    many = set(groups.index[groups.ge(5)])
    out = frame[['track_id', 'artist_id', 'split']].copy()
    out['available'] = available
    out['text_seen_in_training'] = hashes.isin(set(hashes[train & available])) & available
    out['many_training_titles_flag'] = hashes.isin(many) & available
    out['very_short_character_flag'] = text.str.count(r'[^\W\d_]').lt(80) & available
    out['very_long_character_flag'] = text.str.len().gt(40000) & available
    out['replacement_character_flag'] = text.str.contains('�', regex=False) & available
    out['chapter_title_flag'] = titles.str.contains(
        r'\b(?:chapter|chapitre|kapitel|cap[ií]tulo|audiobook|h[oö]rbuch)\b', regex=True) & available
    out['markup_or_url_flag'] = text.str.contains(r'https?://|<[^>]+>', regex=True) & available
    out['low_risk'] = available & ~out[FLAGS].any(axis=1)
    return out, text


def check_against_audit(frame):
    """The development part must reproduce the recorded audit counts exactly."""
    audit = json.loads((ROOT/'reports/semantic_lyrics_audit/summary.json').read_text())['by_split']
    for split in ('train', 'validation'):
        part = frame[frame.split.eq(split)]
        got = {'tracks': len(part), 'available': int(part.available.sum()), 'low_risk': int(part.low_risk.sum()),
               'flags': {f: int(part[f].sum()) for f in FLAGS}}
        want = {k: audit[split][k] for k in got}
        if got != want:
            raise ValueError(f'{split} differs from recorded audit: {got} vs {want}')
        if split == 'validation' and int(part.text_seen_in_training.sum()) != audit[split]['shared_with_training']:
            raise ValueError('Validation shared-with-training count differs')


def main(args):
    started = time.perf_counter()
    frame, text = build_frame()
    check_against_audit(frame)
    keys_by_row = np.array([hashlib.sha256(t.encode()).hexdigest() if a else '' for t, a in zip(text, frame.available)])
    unique = {}
    for key, value, ok in zip(keys_by_row, text, frame.available):
        if ok:
            unique.setdefault(key, value)
    keys = sorted(unique)
    model_dir = ROOT/'data/external/lyrics_minilm'
    manifest = json.loads((model_dir/'download_manifest.json').read_text())
    tokenizer, model = load_encoder(model_dir, args.device)
    torch.set_num_threads(args.threads)
    vectors = np.zeros((len(keys), 384), dtype=np.float32)
    counts = np.zeros(len(keys), dtype=np.int32)
    caps = np.zeros((len(keys), 2), dtype=bool)
    pending, owners, weights = [], [], []

    def flush():
        if pending:
            values = encode_chunks(model, tokenizer, pending, args.device, False)
            np.add.at(vectors, np.asarray(owners), values*np.asarray(weights, dtype=np.float32)[:, None])
            pending.clear(); owners.clear(); weights.clear()

    for index, key in enumerate(keys):
        chunks, coverage = chunk_text(tokenizer, unique[key])
        counts[index] = len(chunks)
        caps[index] = [coverage['character_cap'], coverage['chunk_cap']]
        for chunk in chunks:
            pending.append(chunk); owners.append(index); weights.append(sum(chunk['attention_mask']))
            if len(pending) == args.batch:
                flush()
        if index % 5000 == 0:
            print(json.dumps({'unique_done': index, 'total': len(keys), 'elapsed': round(time.perf_counter()-started)}), flush=True)
    flush()
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(vectors).all():
        raise ValueError('Nonfinite lyric vectors')
    lookup = {k: i for i, k in enumerate(keys)}
    rows = np.array([lookup.get(k, -1) for k in keys_by_row])
    per_track = np.zeros((len(frame), 384), dtype=np.float16)
    per_track[rows >= 0] = vectors[rows[rows >= 0]].astype(np.float16)
    out = ROOT/'data/processed/semantic_lyrics_all_v1'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'embeddings.npz', track_ids=frame.track_id.to_numpy('<U22'),
                        artist_ids=frame.artist_id.to_numpy('<U22'), split=frame.split.to_numpy('<U10'),
                        available=frame.available.to_numpy(), low_risk=frame.low_risk.to_numpy(),
                        shared_with_training=frame.text_seen_in_training.to_numpy(), vectors=per_track,
                        chunk_counts=np.where(rows >= 0, counts[rows.clip(0)], 0).astype(np.int32))
    frame.to_csv(out/'quality_by_track.csv.gz', index=False)
    summary = {'status': 'completed', 'device': args.device, 'precision': 'float32',
               'model': manifest['model'], 'model_revision': manifest['revision'], 'model_file_sha256': manifest['file_sha256'],
               'split_manifest_sha256': sha(ROOT/'data/processed/split_manifest.csv'),
               'unique_exact_texts': len(keys), 'chunk_capped_unique_texts': int(caps[:, 1].sum()),
               'character_capped_unique_texts': int(caps[:, 0].sum()),
               'by_split': {s: {'tracks': int(frame.split.eq(s).sum()),
                                'available': int(frame.available[frame.split.eq(s)].sum()),
                                'low_risk': int(frame.low_risk[frame.split.eq(s)].sum()),
                                'shared_with_training': int(frame.text_seen_in_training[frame.split.eq(s)].sum())}
                            for s in ('train', 'validation', 'test')},
               'development_counts_match_recorded_audit': True,
               'embeddings_sha256': sha(out/'embeddings.npz'), 'elapsed_seconds': time.perf_counter()-started,
               'labels_read': False}
    (out/'extraction_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'model_file_sha256'}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch', type=int, default=64)
    main(p.parse_args())
