"""Recover missing fields from strict duplicate-release matches, into a sidecar.

This never overwrites the locked cohort or past experiment artifacts. Copies are
observed source values, not independent verification of lyric/audio alignment.
Run: python scripts/recover_observed_values.py
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import LYRIC_FEATURES, lyric_status, normalize_title, preview_asset, sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/observed_recovery_v1'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((ROOT / 'data/processed/preparation_metadata.json').read_text())
    source = ROOT / 'SpotGenTrack/Data Sources'
    features = ROOT / 'SpotGenTrack/Features Extracted'
    for relative in ['SpotGenTrack/Data Sources/spotify_tracks.csv', 'SpotGenTrack/Features Extracted/lyrics_features.csv']:
        if sha256(ROOT / relative) != metadata['provenance']['source_sha256'][relative]:
            raise ValueError('Source changed: ' + relative)
    columns = ['id', 'artists_id', 'name', 'duration_ms', 'preview_url', 'lyrics']
    raw = pd.read_csv(source / 'spotify_tracks.csv', usecols=columns).set_index('id')
    raw['artist_key'] = raw.artists_id.map(ast.literal_eval).map(lambda x: '|'.join(sorted(x)))
    raw['asset'] = raw.preview_url.map(preview_asset)
    raw['normalized_title'] = raw.name.map(normalize_title)
    raw['has_text'] = raw.lyrics.map(lyric_status).eq('text_present')
    stats = pd.read_csv(features / 'lyrics_features.csv', usecols=['track_id'] + LYRIC_FEATURES).set_index('track_id')
    stats_valid = np.isfinite(stats[LYRIC_FEATURES]).all(axis=1) & ~stats[LYRIC_FEATURES].eq(-1).any(axis=1)
    donor_map = pd.read_csv(ROOT / 'data/processed/duplicate_map.csv')
    manifest = pd.read_csv(ROOT / 'data/processed/split_manifest.csv').set_index('track_id')
    patches, conflicts = [], []
    for target, group in donor_map.groupby('representative_track_id'):
        # Independently recheck the exact duplicate rule before copying anything.
        donor_ids = group.track_id.tolist()
        fields = ['artist_key', 'asset', 'normalized_title', 'duration_ms']
        expected = raw.loc[target, fields]
        for donor in donor_ids:
            if not raw.loc[donor, fields].equals(expected) or not expected['asset']:
                raise ValueError('Duplicate-match invariant failed')
        if not raw.loc[target, 'has_text']:
            candidates = [d for d in donor_ids if raw.loc[d, 'has_text']]
            texts = {str(raw.loc[d, 'lyrics']).replace('\r\n', '\n').strip() for d in candidates}
            if len(texts) == 1:
                donor = min(candidates)
                text = next(iter(texts))
                values = {'lyrics_raw': str(raw.loc[donor, 'lyrics']), 'lyrics_clean': text,
                    'lyrics_status': 'text_present', 'has_lyric_text': True,
                    'lyric_characters': len(text), 'lyric_words': len(text.split()),
                    'short_lyric_text_flag': len(text) <= 20}
                for field, value in values.items():
                    patches.append({'track_id': target, 'split': manifest.loc[target, 'split'], 'field': field,
                        'value_json': json.dumps(value, ensure_ascii=False), 'source_track_id': donor,
                        'recovery_group': 'raw_lyric_text', 'source_file': 'spotify_tracks.csv'})
            elif len(texts) > 1:
                conflicts.append({'track_id': target, 'field_group': 'raw_lyric_text', 'reason': 'donors_disagree'})
        target_valid = target in stats.index and bool(stats_valid.loc[target])
        if not target_valid:
            candidates = [d for d in donor_ids if d in stats.index and stats_valid.loc[d]]
            if candidates:
                vectors = stats.loc[candidates, LYRIC_FEATURES].to_numpy()
                if np.allclose(vectors, vectors[0], rtol=0, atol=1e-12):
                    donor = min(candidates)
                    values = {'lyric_' + field: float(stats.loc[donor, field]) for field in LYRIC_FEATURES}
                    values.update({'lyric_features_row_present': True, 'lyric_features_all_minus_one': False, 'has_lyric_features': True})
                    for field, value in values.items():
                        patches.append({'track_id': target, 'split': manifest.loc[target, 'split'], 'field': field,
                            'value_json': json.dumps(value), 'source_track_id': donor,
                            'recovery_group': 'lyric_feature_row', 'source_file': 'lyrics_features.csv'})
                else:
                    conflicts.append({'track_id': target, 'field_group': 'lyric_feature_row', 'reason': 'donors_disagree'})
    table = pd.DataFrame(patches)
    if not table.empty:
        table['matching_rule'] = 'same artist credits, preview asset, normalized title and exact duration'
        table['verification_status'] = 'observed duplicate-release value; lyric alignment not independently verified'
        assert not table.duplicated(['track_id', 'field']).any()
        assert set(table.track_id) <= set(manifest.index)
        table.to_csv(OUT / 'observed_field_patches.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(conflicts, columns=['track_id', 'field_group', 'reason']).to_csv(OUT / 'conflicts.csv', index=False)
    groups = table.groupby('recovery_group').track_id.nunique().to_dict() if len(table) else {}
    by_split = table[['track_id', 'split', 'recovery_group']].drop_duplicates().groupby(['split', 'recovery_group']).size().reset_index(name='tracks').to_dict(orient='records') if len(table) else []
    summary = {'manifest_sha256': metadata['manifest_sha256'], 'script_sha256': sha256(Path(__file__)),
        'recovered_field_groups': groups, 'unique_target_tracks': table.track_id.nunique() if len(table) else 0,
        'by_split': by_split, 'donor_conflicts': len(conflicts), 'original_cohort_overwritten': False,
        'historical_followers_or_targets_updated': False,
        'interpretation': 'Sidecar contains values observed on exact duplicate-release candidates. This is not independent verification of lyrics and not evidence that all missing fields are recoverable.'}
    external_path = ROOT / 'data/external/recovery_sources/SPD_all_lang_no_dup.csv'
    if external_path.exists():
        external = pd.read_csv(external_path, usecols=['spotify_id', 'lyrics'])
        if not external.spotify_id.is_unique: raise ValueError('External source has ambiguous IDs')
        present = external.lyrics.fillna('').astype(str).str.strip().ne('')
        available = set(external.loc[present, 'spotify_id'])
        missing_development = {x for x in manifest.index if manifest.loc[x, 'split'] != 'test' and not raw.loc[x, 'has_text']}
        summary['alternate_cleaned_spd_audit'] = {'source_sha256': sha256(external_path),
            'source_rows': len(external), 'missing_development_lyric_texts_covered': len(missing_development & available),
            'warning': 'Alternative-source texts are often shorter than original texts; full-song coverage and alignment are not independently verified. No automatic replacements made.'}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
