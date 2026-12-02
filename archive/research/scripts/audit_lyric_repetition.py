"""Review repeated lyric text on development rows, without changing the split.

No test rows, labels, or lyric excerpts are written to these audit tables.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/content_feasibility'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ['track_id', 'artist_id', 'artist_name', 'track_name', 'album_id', 'split', 'has_lyric_text', 'lyric_words', 'lyrics_clean']
    chunks = []
    for chunk in pd.read_csv(ROOT / 'data/processed/single_artist_tracks.csv.gz', usecols=columns, chunksize=10000):
        chunks.append(chunk.loc[chunk.split.ne('test') & chunk.has_lyric_text & chunk.lyric_words.ge(20)].copy())
    data = pd.concat(chunks, ignore_index=True)
    normalized = data.lyrics_clean.fillna('').str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    data['lyric_group_sha256'] = normalized.map(lambda text: hashlib.sha256(text.encode('utf-8')).hexdigest())
    data['normalized_title'] = data.track_name.fillna('').str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    groups = data.groupby('lyric_group_sha256').agg(tracks=('track_id', 'size'),
        artists=('artist_id', 'nunique'), titles=('normalized_title', 'nunique'),
        albums=('album_id', 'nunique'), splits=('split', 'nunique'), words=('lyric_words', 'first'))
    groups = groups.loc[groups.tracks.ge(2)].sort_values(['tracks', 'artists'], ascending=False)
    groups['multiple_distinct_titles_review_flag'] = groups.titles.ge(5)
    groups['shared_between_train_and_validation'] = groups.splits.eq(2)
    groups.reset_index().to_csv(OUT / 'repeated_lyric_groups.csv', index=False)
    repeated = data.loc[data.lyric_group_sha256.isin(groups.index)].drop(columns=['lyrics_clean', 'normalized_title'])
    repeated.sort_values(['lyric_group_sha256', 'track_id']).to_csv(OUT / 'repeated_lyric_tracks.csv', index=False)
    cross = groups.index[groups.shared_between_train_and_validation]
    summary = {
        'scope': 'Training and validation text only; at least 20 whitespace-delimited words; no test rows or popularity targets.',
        'normalized_text_rule': 'Casefold and collapse whitespace; preserve words and section labels.',
        'repeated_text_groups': len(groups), 'tracks_in_repeated_groups': len(repeated),
        'cross_artist_repeated_text_groups': int(groups.artists.gt(1).sum()),
        'groups_with_at_least_five_distinct_titles': int(groups.multiple_distinct_titles_review_flag.sum()),
        'groups_shared_between_training_and_validation': len(cross),
        'validation_tracks_with_text_also_in_training': int(((data.split.eq('validation')) & data.lyric_group_sha256.isin(cross)).sum()),
        'warning': 'Repeated text can reflect covers, alternate releases, common lyrics, or incorrect lyric assignment. It does not establish identical recordings or target leakage. Review before interpreting semantic embeddings; consider a sensitivity evaluation excluding shared text.',
        'cohort_changed': False,
    }
    (OUT / 'lyric_repetition_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
