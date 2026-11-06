"""Build ENCORE's initial single-artist cohort and locked artist-group split.

Run: python scripts/prepare_data.py
No network requests, learned preprocessing, model fitting, or test-set analysis.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'single_artist_v1'
SEED = 230
DESCRIPTORS = [
    'acousticness', 'danceability', 'duration_ms', 'energy', 'instrumentalness',
    'key', 'liveness', 'loudness', 'mode', 'speechiness', 'tempo',
    'time_signature', 'valence',
]
LYRIC_FEATURES = [
    'mean_syllables_word', 'mean_words_sentence', 'n_sentences', 'n_words',
    'sentence_similarity', 'vocabulary_wealth',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_list(value):
    result = ast.literal_eval(value)
    require(isinstance(result, list) and all(isinstance(x, str) for x in result), 'Invalid list-valued field')
    return result


def normalize_title(value):
    return re.sub(r'\s+', ' ', str(value).casefold()).strip()


def preview_asset(value):
    if pd.isna(value) or not str(value).strip():
        return ''
    parsed = urlsplit(str(value).strip())
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, '', ''))


def lyric_status(value):
    if pd.isna(value) or not str(value).strip():
        return 'blank'
    text = str(value).strip()
    if text == '-99':
        return 'sentinel_minus_99'
    marker = text.casefold().strip('()[] .!\r\n\t')
    if marker in {'instrumental', 'instrumental with a vocal stutter', 'this music does not contain words'}:
        return 'instrumental_marker'
    return 'text_present'


class UnionFind:
    """Stable component IDs: the smallest artist ID is always the representative."""
    def __init__(self, values):
        self.parent = {x: x for x in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a


def recording_groups(frame):
    """Lock every shared asset together, including uncertain cross-artist cases."""
    uf = UnionFind(frame.artist_id.unique())
    valid = frame[frame.preview_asset.ne('')]
    shared = valid[valid.preview_asset.duplicated(keep=False)]
    for _, group in shared.groupby('preview_asset', sort=True):
        artists = sorted(group.artist_id.unique())
        for artist in artists[1:]:
            uf.union(artists[0], artist)
    return frame.artist_id.map(lambda artist: 'artist_component:' + uf.find(artist))


def choose_representatives(frame):
    """Operational deduplication, without target- or availability-based selection."""
    selected = frame.sort_values('track_id').copy()
    selected['representative_track_id'] = selected.track_id
    valid = selected.preview_asset.ne('') & selected.normalized_title.ne('') & selected.duration_ms.notna()
    keys = ['artist_id', 'preview_asset', 'normalized_title', 'duration_ms']
    selected.loc[valid, 'representative_track_id'] = (
        selected.loc[valid].groupby(keys, sort=False).track_id.transform('min')
    )
    selected['keep_for_model'] = selected.track_id.eq(selected.representative_track_id)
    return selected


def assign_splits(groups, seed=SEED):
    unique = np.array(sorted(set(groups)), dtype=object)
    require(len(unique) >= 7, 'Too few independent groups for a 70/15/15 split')
    np.random.default_rng(seed).shuffle(unique)
    n_train, n_val = int(0.70 * len(unique)), int(0.15 * len(unique))
    mapping = {}
    for split, values in [('train', unique[:n_train]), ('validation', unique[n_train:n_train+n_val]), ('test', unique[n_train+n_val:])]:
        mapping.update({group: split for group in values})
    return mapping


def split_checks(frame):
    checks = {}
    for column in ['track_id', 'artist_id', 'split_group_id', 'preview_asset', 'representative_track_id']:
        values = frame[frame[column].notna() & frame[column].ne('')]
        violations = int(values.groupby(column).split.nunique().gt(1).sum())
        checks[column + '_cross_split_violations'] = violations
        require(violations == 0, f'Cross-split overlap in {column}')
    require(frame.track_id.is_unique, 'Repeated track ID in cohort')
    require(frame.split.isin(['train', 'validation', 'test']).all(), 'Missing split assignment')
    return checks


def write_csv(frame, path):
    compression = {'method': 'gzip', 'compresslevel': 1, 'mtime': 0} if str(path).endswith('.gz') else None
    frame.to_csv(path, index=False, compression=compression)


def main(seed=SEED, rebuild=False):
    source = ROOT / 'SpotGenTrack' / 'Data Sources'
    features = ROOT / 'SpotGenTrack' / 'Features Extracted'
    output = ROOT / 'data' / 'processed'
    reports = ROOT / 'reports'
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(exist_ok=True)
    source_paths = [source / f'spotify_{kind}.csv' for kind in ['tracks', 'artists', 'albums']]
    source_paths += [features / 'lyrics_features.csv', features / 'low_level_audio_features.csv']
    provenance = {
        'pipeline_version': VERSION, 'seed': seed,
        'split_fractions_of_components': [0.70, 0.15, 0.15],
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
        'preparation_script_sha256': sha256(Path(__file__)),
        'numpy_version': np.__version__, 'pandas_version': pd.__version__,
    }
    lock_path = output / 'preparation_metadata.json'
    if lock_path.exists() and not rebuild:
        previous = json.loads(lock_path.read_text())
        require(previous['provenance'] == provenance,
                'Inputs, code, seed, or library versions changed. Review and use --rebuild to intentionally replace this cohort.')

    print('Reading raw tables and validating joins...', flush=True)
    tracks = pd.read_csv(source_paths[0], usecols=['id', 'artists_id', 'album_id', 'name', 'popularity', 'lyrics', 'preview_url'] + DESCRIPTORS)
    artists = pd.read_csv(source_paths[1], usecols=['id', 'name', 'followers', 'genres'])
    albums = pd.read_csv(source_paths[2], usecols=['id', 'release_date', 'release_date_precision', 'album_type'])
    for name, frame in [('tracks', tracks), ('artists', artists), ('albums', albums)]:
        require(frame.id.notna().all() and frame.id.is_unique, f'Invalid {name} primary key')
    credits = tracks.artists_id.map(parse_list)
    require(credits.map(lambda x: len(x) > 0 and len(set(x)) == len(x)).all(), 'Invalid artist credits')
    require(credits.explode().isin(artists.id).all(), 'Unmatched artist credit')
    require(tracks.album_id.isin(albums.id).all(), 'Unmatched album ID')
    require(tracks.popularity.notna().all() and tracks.popularity.between(0, 100).all(), 'Invalid target')
    cohort = tracks[credits.map(len).eq(1)].copy().rename(columns={'id': 'track_id', 'name': 'track_name', 'lyrics': 'lyrics_raw'})
    cohort['artist_id'] = credits.loc[cohort.index].str[0]
    cohort = cohort.drop(columns='artists_id')
    cohort = cohort.merge(artists.rename(columns={'id': 'artist_id', 'name': 'artist_name'}), on='artist_id', how='left', validate='many_to_one')
    cohort = cohort.merge(albums.rename(columns={'id': 'album_id'}), on='album_id', how='left', validate='many_to_one')
    require(cohort.followers.notna().all() and cohort.followers.ge(0).all(), 'Invalid follower count')
    cohort['log1p_followers'] = np.log1p(cohort.followers)
    cohort['genres_json'] = cohort.genres.map(parse_list).map(json.dumps)
    cohort['genres_missing'] = cohort.genres.map(parse_list).map(len).eq(0)
    cohort = cohort.drop(columns='genres')
    cohort['release_year'] = pd.to_numeric(cohort.release_date.astype(str).str.extract(r'^(\d{4})(?:-|$)', expand=False), errors='coerce').astype('Int64')
    cohort['release_year_missing'] = cohort.release_year.isna()
    cohort['release_after_publication_year'] = cohort.release_year.gt(2019).fillna(False)
    cohort['lyrics_status'] = cohort.lyrics_raw.map(lyric_status)
    cohort['has_lyric_text'] = cohort.lyrics_status.eq('text_present')
    cohort['lyrics_clean'] = cohort.lyrics_raw.fillna('').str.replace('\r\n', '\n', regex=False).str.strip().where(cohort.has_lyric_text, '')
    cohort['lyric_characters'] = cohort.lyrics_clean.str.len()
    cohort['lyric_words'] = cohort.lyrics_clean.str.split().str.len()
    cohort['short_lyric_text_flag'] = cohort.has_lyric_text & cohort.lyric_characters.le(20)
    cohort['language_status'] = 'not_assessed'
    cohort['preview_asset'] = cohort.preview_url.map(preview_asset)
    cohort['has_preview_url'] = cohort.preview_asset.ne('')
    cohort['preview_status'] = 'not_checked'
    cohort['normalized_title'] = cohort.track_name.map(normalize_title)
    cohort['duration_over_10_minutes_flag'] = cohort.duration_ms.gt(600000)

    print('Checking feature coverage and missing-value sentinels...', flush=True)
    lyric = pd.read_csv(features / 'lyrics_features.csv', usecols=['track_id'] + LYRIC_FEATURES)
    require(lyric.track_id.is_unique and lyric.track_id.isin(tracks.id).all(), 'Invalid lyric feature keys')
    lyric['lyric_features_row_present'] = True
    lyric['lyric_features_all_minus_one'] = lyric[LYRIC_FEATURES].eq(-1).all(axis=1)
    lyric[LYRIC_FEATURES] = lyric[LYRIC_FEATURES].mask(lyric[LYRIC_FEATURES].eq(-1))
    lyric['has_lyric_features'] = np.isfinite(lyric[LYRIC_FEATURES]).all(axis=1)
    lyric = lyric.rename(columns={c: 'lyric_' + c for c in LYRIC_FEATURES})
    cohort = cohort.merge(lyric, on='track_id', how='left', validate='one_to_one')
    for c in ['lyric_features_row_present', 'lyric_features_all_minus_one', 'has_lyric_features']:
        cohort[c] = cohort[c].eq(True)
    audio = pd.read_csv(features / 'low_level_audio_features.csv')
    require(audio.track_id.is_unique and audio.track_id.isin(tracks.id).all(), 'Invalid audio feature keys')
    audio_columns = [c for c in audio.columns if c not in ['track_id', 'Unnamed: 0']]
    audio_valid = np.isfinite(audio[audio_columns]).all(axis=1) & ~audio[audio_columns].eq(-1).all(axis=1)
    cohort['audio_features_row_present'] = cohort.track_id.isin(audio.track_id)
    cohort['has_audio_features'] = cohort.track_id.isin(audio.loc[audio_valid, 'track_id'])
    del audio
    cohort['has_spotify_descriptors'] = np.isfinite(cohort[DESCRIPTORS]).all(axis=1)

    print('Grouping shared audio assets, selecting representatives, and assigning splits...', flush=True)
    cohort['split_group_id'] = recording_groups(cohort)
    cohort = choose_representatives(cohort)
    cohort['split'] = cohort.split_group_id.map(assign_splits(cohort.split_group_id, seed))
    before_checks = split_checks(cohort)
    shared = cohort.has_preview_url & cohort.preview_asset.duplicated(keep=False)
    shared_stats = cohort[shared].groupby('preview_asset').agg(
        candidate_tracks=('track_id', 'size'), candidate_artists=('artist_id', 'nunique'),
        candidate_titles=('normalized_title', 'nunique'),
        duration_min_ms=('duration_ms', 'min'), duration_max_ms=('duration_ms', 'max'),
    )
    candidate_columns = ['track_id', 'artist_id', 'artist_name', 'album_id', 'track_name', 'duration_ms', 'preview_asset', 'representative_track_id', 'keep_for_model', 'split_group_id', 'split']
    candidates = cohort.loc[shared, candidate_columns].merge(shared_stats, left_on='preview_asset', right_index=True, validate='many_to_one')
    candidates['review_reason'] = np.where(candidates.candidate_artists.gt(1), 'shared_asset_across_artists', np.where(candidates.candidate_titles.gt(1) | candidates.duration_max_ms.ne(candidates.duration_min_ms), 'shared_asset_title_or_duration_differs', 'matching_artist_asset_title_duration'))
    duplicate_map = cohort.loc[~cohort.keep_for_model, ['track_id', 'representative_track_id', 'artist_id', 'preview_asset', 'split']].copy()
    duplicate_map['reason'] = 'same_artist_preview_asset_normalized_title_exact_duration'
    kept = cohort[cohort.keep_for_model].drop(columns='keep_for_model').sort_values('track_id').reset_index(drop=True)
    after_checks = split_checks(kept)
    manifest_columns = ['track_id', 'artist_id', 'album_id', 'split_group_id', 'preview_asset', 'representative_track_id', 'split']
    manifest = kept[manifest_columns]
    manifest_path = output / 'split_manifest.csv'
    if manifest_path.exists() and not rebuild:
        old_manifest = pd.read_csv(manifest_path).fillna('')
        require(manifest.fillna('').equals(old_manifest), 'Saved split would change; review before --rebuild')
    collaborations = tracks.loc[credits.map(len).gt(1), ['id']].rename(columns={'id': 'track_id'})
    collaborations['reason'] = 'multiple_credited_artists'
    exclusions = pd.concat([collaborations, duplicate_map[['track_id', 'reason']]], ignore_index=True).sort_values('track_id')
    require(len(kept) + len(exclusions) == len(tracks), 'Cohort accounting mismatch')
    require(not set(kept.track_id) & set(exclusions.track_id), 'Included/excluded overlap')
    require(kept.representative_track_id.eq(kept.track_id).all(), 'Nonrepresentative in retained cohort')
    require(set(duplicate_map.representative_track_id) <= set(kept.track_id), 'Removed representative')

    print('Writing joined table, split manifest and audit outputs...', flush=True)
    write_csv(kept, output / 'single_artist_tracks.csv.gz')
    write_csv(manifest, manifest_path)
    write_csv(exclusions, output / 'excluded_tracks.csv')
    write_csv(duplicate_map, output / 'duplicate_map.csv')
    write_csv(candidates.sort_values(['preview_asset', 'track_id']), reports / 'recording_candidates.csv')
    title_candidates = cohort[cohort.duplicated(['artist_id', 'normalized_title'], keep=False)]
    write_csv(title_candidates[candidate_columns].sort_values(['artist_id', 'track_name', 'track_id']), reports / 'same_title_candidates.csv')
    split_counts = kept.groupby('split').agg(tracks=('track_id', 'size'), artists=('artist_id', 'nunique'), components=('split_group_id', 'nunique')).reindex(['train', 'validation', 'test'])
    split_counts['track_fraction'] = split_counts.tracks / len(kept)
    split_counts['artist_fraction'] = split_counts.artists / kept.artist_id.nunique()
    write_csv(split_counts.reset_index(), reports / 'split_counts.csv')
    audit = {
        'cohort_version': VERSION, 'raw_tracks': len(tracks),
        'collaborations_excluded': len(collaborations), 'single_artist_before_deduplication': len(cohort),
        'duplicate_releases_removed_by_operational_rule': len(duplicate_map),
        'retained_tracks': len(kept), 'retained_artists': kept.artist_id.nunique(),
        'independent_split_components': kept.split_group_id.nunique(),
        'shared_preview_groups_before_deduplication': len(shared_stats),
        'cross_artist_shared_preview_groups': int(shared_stats.candidate_artists.gt(1).sum()),
        'retained_tracks_with_shared_preview': int((kept.has_preview_url & kept.preview_asset.duplicated(keep=False)).sum()),
        'lyric_status_counts': kept.lyrics_status.value_counts().to_dict(),
        'modality_counts': {c: int(kept[c].sum()) for c in ['has_lyric_text', 'has_lyric_features', 'has_audio_features', 'has_preview_url', 'has_spotify_descriptors']},
        'quality_flags': {c: int(kept[c].sum()) for c in ['genres_missing', 'short_lyric_text_flag', 'duration_over_10_minutes_flag', 'release_year_missing', 'release_after_publication_year']},
        'split_counts': split_counts.reset_index().to_dict(orient='records'),
        'checks_before_deduplication': before_checks, 'checks_after_deduplication': after_checks,
        'limitations': ['No audio fetched or fingerprinted; matching metadata is an operational deduplication rule, not proof of full-recording identity.', 'All known shared preview assets are confined to one split; unobserved duplicate recordings may remain.', 'No language filter or general lyric boilerplate removal yet.', 'Preview URL presence is not live audio availability.', 'Shared titles alone do not cause deletion.', 'Release year used; collection date and true release age unknown.', 'No model training or test target summaries produced.'],
    }
    (reports / 'preparation_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    metadata = {
        'provenance': provenance, 'python_version': platform.python_version(),
        'manifest_sha256': sha256(manifest_path),
        'processed_table_sha256': sha256(output / 'single_artist_tracks.csv.gz'),
        'deduplication': 'same artist + nonempty preview asset + normalized title + exact duration; retain lexicographically smallest track ID, without consulting target or feature availability',
        'split_rule': 'seeded permutation of sorted artist components joined by any shared preview asset; floor(70%) train, floor(15%) validation, remainder test',
        'model_inputs': {
            'metadata_numeric': ['log1p_followers', 'release_year'],
            'metadata_genres': 'genres_json (fit vocabulary on training artists only)',
            'spotify_descriptors': DESCRIPTORS,
            'precomputed_lyric_features': ['lyric_' + c for c in LYRIC_FEATURES],
            'precomputed_audio_source': 'SpotGenTrack/Features Extracted/low_level_audio_features.csv',
            'precomputed_audio_columns': audio_columns,
            'audio_join': 'Join by track_id with validate=one_to_one; never by row position; exclude Unnamed: 0.',
            'neural_lyrics': 'lyrics_clean; mask when has_lyric_text is false',
            'neural_audio': 'preview_url requires live feasibility check and decode before encoding',
        },
        'target': 'popularity',
        'forbidden_predictors': ['artist_popularity', 'track_id', 'artist_id', 'album_id', 'artist_name', 'track_name', 'playlist', 'split', 'split_group_id', 'preview_asset', 'representative_track_id'],
        'preprocessing': 'No learned scaling, imputation or vocabulary fitting has been performed. Fit these on training data only.',
    }
    lock_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--rebuild', action='store_true', help='Intentionally replace a previously frozen cohort after reviewing changes')
    args = parser.parse_args()
    main(args.seed, args.rebuild)
