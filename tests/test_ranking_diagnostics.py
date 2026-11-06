import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_development_robustness import pairwise_scores


class RankingTests(unittest.TestCase):
    def test_label_ties_excluded_and_prediction_ties_get_half_credit(self):
        frame = pd.DataFrame({'artist_id':['a']*3,'popularity':[1,1,2],
                              'constant':[1.,1.,1.], 'ordered':[1.,1.,2.]})
        rows,_ = pairwise_scores(frame,['constant','ordered'],['artist_id'],'same_artist')
        self.assertEqual(rows[0]['possible_pairs'],3)
        self.assertEqual(rows[0]['target_tied_pairs_excluded'],1)
        self.assertEqual(rows[0]['non_tied_pairs'],2)
        self.assertEqual(rows[0]['pair_accuracy'],0.5)
        self.assertEqual(rows[1]['pair_accuracy'],1.)

    def test_artist_macro_weights_artists_equally(self):
        frame = pd.DataFrame({'artist_id':['a','a','a','b','b'],
            'popularity':[1,2,3,1,2], 'score':[3.,2.,1.,1.,2.]})
        rows,_ = pairwise_scores(frame,['score'],['artist_id'],'same_artist')
        self.assertEqual(rows[0]['pair_accuracy'],0.25)
        self.assertEqual(rows[0]['artist_macro_pair_accuracy'],0.5)


if __name__ == '__main__': unittest.main()
