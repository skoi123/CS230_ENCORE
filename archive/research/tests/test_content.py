import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from content_utils import ContentEncoder, mask_unavailable


class ContentTests(unittest.TestCase):
    def test_train_only_and_validation_extremes(self):
        training = pd.DataFrame({'split': ['train']*3, 'feature': [-100., 0., 100.], 'empty': [np.nan]*3})
        encoder = ContentEncoder(['feature', 'empty']).fit(training)
        original = encoder.means_.copy()
        validation = pd.DataFrame({'split': ['validation'], 'feature': [1e100], 'empty': [np.nan]})
        result = encoder.transform(validation)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result[0, 0], 10.)
        self.assertEqual(result[0, 1], 0.)
        np.testing.assert_array_equal(original, encoder.means_)
        with self.assertRaises(ValueError):
            ContentEncoder(['feature']).fit(validation)

    def test_missing_modalities_mask_values(self):
        frame = pd.DataFrame({'has_audio_features': [False, True], 'has_lyric_features': [True, False], 'audio': [123., 5.], 'lyric': [7., -1.]})
        masked = mask_unavailable(frame, ['audio'], ['lyric'])
        self.assertTrue(np.isnan(masked.loc[0, 'audio']))
        self.assertTrue(np.isnan(masked.loc[1, 'lyric']))
        self.assertEqual(masked.loc[1, 'audio'], 5.)
        self.assertEqual(frame.loc[0, 'audio'], 123.)


if __name__ == '__main__':
    unittest.main()
