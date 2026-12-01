"""End-to-end smoke test of the local trainer on a tiny synthetic bundle."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts')); sys.path.insert(0, str(ROOT/'scripts/aws'))
import encore_data  # noqa: E402
import encore_train  # noqa: E402


def synthetic_bundle(folder, n=240, seed=0):
    rng = np.random.default_rng(seed)
    artists = np.array([f'a{i//3:03d}' for i in range(n)])
    split = np.where(np.arange(n) < 150, 'train', np.where(np.arange(n) < 195, 'validation', 'test'))
    meta = rng.normal(size=(n, 12)).astype(np.float32)
    summ = np.concatenate([meta, rng.normal(size=(n, 8)).astype(np.float32)], 1)
    mert = np.lib.format.open_memmap(folder/'mert.npy', mode='w+', dtype=np.float16, shape=(n, 6, 13, 768))
    mert[:] = rng.normal(size=(n, 6, 13, 768)).astype(np.float16); mert.flush()
    y = np.clip(50+10*meta[:, 0]+3*np.asarray(mert[:, :, -1, 0], np.float32).mean(1)+rng.normal(size=n), 0, 100)
    np.savez(folder/'features.npz', track_ids=np.array([f't{i:04d}' for i in range(n)]), artist_ids=artists,
             album_ids=np.array(['']*n), split=split, x_metadata=meta, x_summaries=summ,
             followers=np.exp(meta[:, 0]), release_year=np.full(n, 2015.), genres_missing=np.zeros(n, bool),
             mert_available=rng.random(n) > .1, lyric_vectors=rng.normal(size=(n, 384)).astype(np.float16),
             lyric_available=rng.random(n) > .3, lyric_low_risk=rng.random(n) > .5,
             lyric_shared_with_training=np.zeros(n, bool),
             y_development=np.where(split == 'test', np.nan, y).astype(np.float32))


class TrainerSmokeTest(unittest.TestCase):
    def test_all_family_kinds_fit_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); synthetic_bundle(tmp)
            old_bundle, old_root = encore_data.BUNDLE, encore_train.ROOT
            encore_data.BUNDLE = tmp; encore_train.ROOT = tmp
            try:
                runs = ['metadata_reference', 'hitmusicnet', 'summaries_mert_reference', 'metadata_multimodal_concat',
                        'residual_metadata_full@lam=0.3', 'residual_summaries_full@loss=mse',
                        'residual_metadata_nogate@pool=fixed', 'residual_metadata_audio_noadv', 'pair_pairwise']
                args = types.SimpleNamespace(runs=runs, seeds=[230], split='artist', random_seed=230, device='cpu',
                                             threads=1, out='smoke', save_content=True)
                encore_train.main(args)
                rows = [json.loads(x) for x in (tmp/'runs/smoke/metrics.jsonl').read_text().splitlines()]
                self.assertEqual([r['run'] for r in rows], runs)
                for r in rows:
                    if r['run'] != 'pair_pairwise':
                        self.assertTrue(np.isfinite(r['validation']['mae']))
                self.assertIn('gate_by_follower_bucket', rows[4])
                diag = np.load(tmp/'runs/smoke/diagnostics.npz')
                self.assertEqual(diag['residual_metadata_full__lam-0.3_seed230__content_val'].shape, (45, 256))
                preds = np.load(tmp/'runs/smoke/predictions.npz')
                self.assertEqual(len(preds['val']), 45)
                # Resuming skips completed runs.
                encore_train.main(args)
                self.assertEqual(len((tmp/'runs/smoke/metrics.jsonl').read_text().splitlines()), len(runs))
                # Lock, then score the synthetic test split once.
                import final_evaluation as fe
                labels = np.load(tmp/'features.npz')
                split = labels['split']
                np.savez(tmp/'test_labels.npz', track_ids=labels['track_ids'][split == 'test'],
                         y=np.full((split == 'test').sum(), 50, np.float32))
                old_fe_root = fe.ROOT; fe.ROOT = tmp
                try:
                    out = tmp/'runs/smoke'
                    lock_args = types.SimpleNamespace(runs=['metadata_reference', 'residual_metadata_full@lam=0.3'],
                                                      seeds=[230], reference='metadata_reference', primary=None,
                                                      rationale='test', device='cpu')
                    fe.lock(lock_args, out)
                    with self.assertRaises(SystemExit):
                        fe.lock(lock_args, out)
                    fe.score_test(lock_args, out)
                    result = json.loads((out/'test_metrics.json').read_text())
                    self.assertEqual(result['tracks'], 45)
                    self.assertIn('residual_metadata_full@lam=0.3', result['bootstrap_vs_reference'])
                    with self.assertRaises(SystemExit):
                        fe.score_test(lock_args, out)
                finally:
                    fe.ROOT = old_fe_root
            finally:
                encore_data.BUNDLE, encore_train.ROOT = old_bundle, old_root


if __name__ == '__main__':
    unittest.main()
