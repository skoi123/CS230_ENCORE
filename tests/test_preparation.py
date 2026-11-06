"""Focused checks for leakage, deduplication, and missing-value failure modes."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_data import assign_splits, choose_representatives, lyric_status, preview_asset, recording_groups, split_checks


class PreparationTests(unittest.TestCase):
    def test_shared_audio_transitively_links_artists(self):
        frame = pd.DataFrame({'artist_id': ['a', 'b', 'b', 'c', 'd', 'e'], 'preview_asset': ['x', 'x', 'y', 'y', '', '']})
        groups = recording_groups(frame)
        self.assertEqual(groups.iloc[:4].nunique(), 1)
        self.assertNotEqual(groups.iloc[4], groups.iloc[5])

    def test_deduplication_is_target_independent_and_preserves_versions(self):
        frame = pd.DataFrame({
            'track_id': ['z', 'a', 'b', 'c', 'd', 'e'], 'artist_id': ['artist'] * 6,
            'preview_asset': ['asset', 'asset', 'asset', 'asset', '', ''],
            'normalized_title': ['song', 'song', 'song', 'song live', 'song', 'song'],
            'duration_ms': [100, 100, 200, 100, 100, 100],
            'popularity': [99, 0, 50, 50, 50, 50],
        })
        result = choose_representatives(frame).set_index('track_id')
        self.assertEqual(result.loc['z', 'representative_track_id'], 'a')
        self.assertEqual(set(result.index[result.keep_for_model]), {'a', 'b', 'c', 'd', 'e'})
        changed = frame.sample(frac=1, random_state=99).copy()
        changed.popularity = 100 - changed.popularity
        pd.testing.assert_frame_equal(result.drop(columns='popularity'), choose_representatives(changed).set_index('track_id').drop(columns='popularity'))

    def test_split_does_not_depend_on_input_order(self):
        groups = [f'g{i:03}' for i in range(100)]
        self.assertEqual(assign_splits(groups), assign_splits(list(reversed(groups))))
        counts = pd.Series(assign_splits(groups)).value_counts().to_dict()
        self.assertEqual(counts, {'train': 70, 'validation': 15, 'test': 15})

    def test_overlaps_fail(self):
        frame = pd.DataFrame({'track_id': ['t1', 't2'], 'artist_id': ['a', 'a'], 'split_group_id': ['g', 'g'], 'preview_asset': ['x', 'y'], 'representative_track_id': ['t1', 't2'], 'split': ['train', 'test']})
        with self.assertRaisesRegex(ValueError, 'artist_id'):
            split_checks(frame)

    def test_missing_lyrics_and_asset_normalization(self):
        self.assertEqual(lyric_status('-99'), 'sentinel_minus_99')
        self.assertEqual(lyric_status(None), 'blank')
        self.assertEqual(lyric_status(' (Instrumental) '), 'instrumental_marker')
        self.assertEqual(lyric_status('Oh yeah'), 'text_present')
        self.assertEqual(preview_asset('https://p.scdn.co/mp3-preview/abc?cid=1#fragment'), 'https://p.scdn.co/mp3-preview/abc')


if __name__ == '__main__':
    unittest.main()
