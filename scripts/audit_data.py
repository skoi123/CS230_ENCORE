"""Reproduce ENCORE's raw-data audit; does not filter data or create model splits.

Run from any directory: python scripts/audit_data.py
Requires pandas. Outputs reports/data_audit.json.
"""
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse_artists(value):
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) and x for x in parsed):
        raise ValueError(f"Invalid artist list: {value!r}")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"Repeated artist credit: {value!r}")
    return parsed


def main():
    source = ROOT / 'SpotGenTrack' / 'Data Sources'
    tracks = pd.read_csv(source / 'spotify_tracks.csv', low_memory=False)
    artists = pd.read_csv(source / 'spotify_artists.csv', low_memory=False)
    albums = pd.read_csv(source / 'spotify_albums.csv', low_memory=False)
    credits = tracks.artists_id.map(parse_artists)
    single = tracks.loc[credits.map(len).eq(1)].copy()
    single['artist_id'] = credits.loc[single.index].map(lambda x: x[0])
    artist_sizes = single.groupby('artist_id').size()
    album_sizes = single.groupby(['artist_id', 'album_id']).size()
    # Union all credited artists; every track belongs to its artist component.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in credits:
        root = find(group[0])
        for artist in group[1:]:
            parent[find(artist)] = root
    component_tracks = Counter(find(group[0]) for group in credits)
    all_credits = credits.explode()
    lyrics = tracks.lyrics.fillna('').astype(str).str.strip()
    preview = tracks.preview_url.fillna('').astype(str).str.strip()
    # The query string does not identify the audio asset itself.
    preview_asset = preview.str.split('?').str[0]
    preview_sizes = preview_asset[preview_asset.ne('')].value_counts()
    norm_name = tracks.name.fillna('').str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    name_key = pd.DataFrame({'artists': credits.map(lambda x: '|'.join(sorted(x))), 'name': norm_name})
    name_sizes = name_key.loc[norm_name.ne('')].value_counts()
    single_join = single.merge(artists[['id', 'followers', 'genres']], left_on='artist_id', right_on='id', how='left', validate='many_to_one', indicator=True)
    album_join = tracks[['album_id']].merge(albums[['id', 'release_date', 'release_date_precision']], left_on='album_id', right_on='id', how='left', validate='many_to_one', indicator=True)
    audit = {
        'scope': 'Original unfiltered CSVs; repeated-recording signals are candidates, not verified identities.',
        'rows': {'tracks': len(tracks), 'artists': len(artists), 'albums': len(albums)},
        'duplicate_ids': {name: int(df.id.duplicated().sum()) for name, df in [('tracks', tracks), ('artists', artists), ('albums', albums)]},
        'artist_structure': {
            'single_artist_tracks': len(single),
            'collaboration_tracks': int(credits.map(len).gt(1).sum()),
            'single_artist_unique_artists': len(artist_sizes),
            'artists_with_at_least_two_single_artist_tracks': int(artist_sizes.ge(2).sum()),
            'tracks_from_those_artists': int(artist_sizes[artist_sizes.ge(2)].sum()),
            'single_artist_same_album_groups_at_least_two': int(album_sizes.ge(2).sum()),
            'tracks_in_those_album_groups': int(album_sizes[album_sizes.ge(2)].sum()),
            'largest_artist_connected_component_tracks': max(component_tracks.values()),
        },
        'joins': {
            'credited_artist_ids_missing_from_artist_table': int((~all_credits.isin(artists.id)).sum()),
            'single_artist_tracks_unmatched': int(single_join['_merge'].ne('both').sum()),
            'tracks_with_unmatched_album': int(album_join['_merge'].ne('both').sum()),
            'single_artist_tracks_missing_followers': int(single_join.followers.isna().sum()),
            'single_artist_tracks_negative_followers': int(single_join.followers.lt(0).sum()),
            'single_artist_tracks_empty_genres': int(single_join.genres.fillna('[]').eq('[]').sum()),
        },
        'target': {'missing': int(tracks.popularity.isna().sum()), 'outside_0_100': int((tracks.popularity.lt(0) | tracks.popularity.gt(100)).sum()), 'summary': tracks.popularity.describe().to_dict()},
        'content': {
            'blank_lyrics': int(lyrics.eq('').sum()),
            'lyrics_at_most_20_characters': int(lyrics.str.len().le(20).sum()),
            'common_short_lyric_values': lyrics[lyrics.str.len().le(80)].value_counts().head(15).to_dict(),
            'blank_preview_urls': int(preview.eq('').sum()),
            'preview_network_availability': 'Not tested; URL presence does not establish availability.',
            'language': 'Not inferred; no English-only filter applied.',
        },
        'recording_duplicate_signals': {
            'repeated_preview_asset_groups': int(preview_sizes.ge(2).sum()),
            'tracks_in_repeated_preview_asset_groups': int(preview_sizes[preview_sizes.ge(2)].sum()),
            'repeated_exact_normalized_name_and_credits_groups': int(name_sizes.ge(2).sum()),
            'tracks_in_those_name_groups': int(name_sizes[name_sizes.ge(2)].sum()),
            'isrc_available': 'isrc' in tracks.columns,
        },
        'release_dates': {
            'precision_counts': albums.release_date_precision.value_counts(dropna=False).to_dict(),
            'missing': int(albums.release_date.isna().sum()),
            'warning': 'Publication date is not the verified label snapshot date; use release year rather than claiming known song age.',
        },
        'precomputed_features': {},
    }
    track_ids = set(tracks.id)
    for path in sorted((ROOT / 'SpotGenTrack' / 'Features Extracted').glob('*.csv')):
        features = pd.read_csv(path, low_memory=False)
        numeric = features.select_dtypes(include='number').drop(columns=['Unnamed: 0'], errors='ignore')
        audit['precomputed_features'][path.name] = {
            'rows': len(features), 'numeric_feature_columns': len(numeric.columns),
            'duplicate_track_ids': int(features.track_id.duplicated().sum()),
            'unknown_track_ids': int((~features.track_id.isin(track_ids)).sum()),
            'tracks_without_feature_row': len(track_ids - set(features.track_id)),
            'rows_with_numeric_nan': int(numeric.isna().any(axis=1).sum()),
            'rows_all_numeric_minus_one': int(numeric.eq(-1).all(axis=1).sum()),
            'columns_with_minus_one': numeric.eq(-1).sum()[lambda s: s.gt(0)].to_dict(),
        }
    expected = {
        'single_artist_tracks': 77845, 'collaboration_tracks': 24094,
        'single_artist_unique_artists': 33591,
        'artists_with_at_least_two_single_artist_tracks': 12553,
        'tracks_from_those_artists': 56807, 'tracks_in_those_album_groups': 27516,
        'largest_artist_connected_component_tracks': 34045,
    }
    audit['prior_count_comparison'] = {k: {'expected': v, 'observed': audit['artist_structure'][k], 'matches': audit['artist_structure'][k] == v} for k, v in expected.items()}
    output = ROOT / 'reports' / 'data_audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
