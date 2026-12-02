import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from baseline_utils import MetadataEncoder, metrics, paired_artist_bootstrap


class BaselineTests(unittest.TestCase):
    def test_final_encoder_setup_uses_training_rows_only(self):
        from fit_preprocessing import fit_encoders
        frame = pd.DataFrame({
            'artist_id': ['a', 'b', 'c'], 'split': ['train', 'train', 'validation'],
            'log1p_followers': [1., 3., 1000.], 'release_year': [2000., 2002., 9999.],
            'genres_json': ['[]']*3, 'feature': [1., 2., 1e20],
        })
        metadata, content = fit_encoders(frame, ['feature'])
        np.testing.assert_allclose(metadata.means_, [2., 2001.])
        np.testing.assert_allclose(content.means_, [np.log1p([1., 2.]).mean()])
        changed = frame.copy()
        changed.loc[2, ['log1p_followers', 'release_year', 'feature']] = -999.
        new_metadata, new_content = fit_encoders(changed, ['feature'])
        np.testing.assert_array_equal(metadata.means_, new_metadata.means_)
        np.testing.assert_array_equal(content.means_, new_content.means_)

    def test_train_only_preprocessing_and_unseen_genres(self):
        train = pd.DataFrame({'artist_id': ['a', 'a', 'b'], 'split': ['train']*3,
            'log1p_followers': [1., 1., 4.], 'release_year': [2000., 2001., np.nan],
            'genres_json': ['["rare"]', '["rare"]', '["common"]']})
        enc = MetadataEncoder(min_genre_artists=2).fit(train)
        self.assertEqual(enc.genres_, [])  # repeated tracks cannot inflate artist count
        means = enc.means_.copy()
        validation = train.iloc[:1].copy()
        validation['split'] = 'validation'
        validation['genres_json'] = '["unseen"]'
        validation['log1p_followers'] = 5000.
        result = enc.transform(validation)
        self.assertEqual(result[0, 5], 1)
        np.testing.assert_array_equal(enc.means_, means)
        with self.assertRaises(ValueError):
            MetadataEncoder().fit(validation)

    def test_artist_macro_metric_differs_from_track_average(self):
        result = metrics([0., 0., 0.], [0., 0., 9.], ['a', 'a', 'b'])
        self.assertEqual(result['mae'], 3.)
        self.assertEqual(result['artist_macro_mae'], 4.5)
        constant = metrics([1., 2.], [1., 1.], ['a', 'b'])
        self.assertTrue(np.isnan(constant['spearman']))

    def test_identical_paired_predictions_have_zero_interval(self):
        result = paired_artist_bootstrap([1., 3., 10.], [2., 2., 9.], [2., 2., 9.], ['a', 'a', 'b'], repeats=200)
        self.assertEqual(result['delta_mae'], 0.)
        self.assertEqual(result['delta_mae_95pct'], [0., 0.])

    def test_cluster_bootstrap_repeats_tracks_as_a_block(self):
        # Only one cluster: all replicates must retain its unequal track errors.
        result = paired_artist_bootstrap([0., 0., 0.], [1., 1., 7.], [0., 0., 0.], ['a']*3, repeats=200)
        self.assertEqual(result['delta_mae_95pct'], [3., 3.])


if __name__ == '__main__':
    unittest.main()
