"""Bundle publication and provenance checks use tiny artificial artifacts only."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import encore_data as data
from constant_baseline import evaluate


class BundleTests(unittest.TestCase):
    def test_complete_assembly_and_failed_rebuild(self):
        from download_lyric_model import REVISION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root/'data/processed'; lyrics = processed/'semantic_lyrics_all_v1'
            lyrics.mkdir(parents=True); (root/'configs').mkdir()
            (processed/'split_manifest.csv').write_text('fixed split')
            split_sha = data.sha(processed/'split_manifest.csv')
            (root/'configs/mert_model.json').write_text(json.dumps(dict(model_revision='model')))
            frame = pd.DataFrame(dict(track_id=['a','b','c'], artist_id=['x','y','z'], album_id=['','',''],
                                      split=['train','validation','test'], popularity=[1.,2.,3.],
                                      followers=[1.,2.,3.], release_year=[2010.,2011.,2012.], genres_json=['[]']*3))
            np.savez(lyrics/'embeddings.npz', track_ids=frame.track_id.to_numpy(dtype=str),
                     artist_ids=frame.artist_id.to_numpy(dtype=str), split=frame.split.to_numpy(dtype=str),
                     vectors=np.zeros((3,384)), available=np.ones(3,bool), low_risk=np.ones(3,bool),
                     shared_with_training=np.zeros(3,bool))
            (lyrics/'extraction_summary.json').write_text(json.dumps(dict(status='completed',
                split_manifest_sha256=split_sha, model_revision=REVISION, embeddings_sha256=data.sha(lyrics/'embeddings.npz'))))
            for path in ['metadata_baselines_v1/models/metadata_encoder.joblib', 'content_baselines_v1/models/content_encoder.joblib']:
                target = root/'runs'/path; target.parent.mkdir(parents=True); target.write_bytes(b'fake encoder')
            folder = root/'audio'; folder.mkdir()
            np.savez(folder/'shard.npz', track_ids=np.array(['a','b']), layer_chunk_means=np.ones((2,6,13,768)))
            summary = dict(status='completed',device='cpu',split_manifest_sha256=split_sha,model_revision='model',
                shards=[dict(shard='shard.npz',sha256=data.sha(folder/'shard.npz'),records=[
                    dict(track_id='a',status='success'),dict(track_id='b',status='success'),dict(track_id='c',status='unavailable_url')])])
            summary_path = folder/'extraction_summary.json'; summary_path.write_text(json.dumps(summary))
            output = root/'bundle'
            args = types.SimpleNamespace(output=output, replace=False, mert=['audio'])
            with patch.object(data, 'ROOT', root), patch.object(data,'load_frame',return_value=frame), \
                 patch.object(data.joblib,'load',return_value=None), \
                 patch.object(data,'encode',return_value=(np.zeros((3,2)),np.zeros((3,4)))):
                data.build(args)
                before = {p.name: data.sha(p) for p in output.iterdir()}
                with np.load(output/'features.npz') as features:
                    self.assertEqual(features['mert_available'].tolist(), [True,True,False])
                    self.assertTrue(np.isnan(features['y_development'][-1]))
                self.assertFalse(np.load(output/'mert.npy')[-1].any())
                summary['split_manifest_sha256'] = 'wrong'; summary_path.write_text(json.dumps(summary))
                args.replace = True
                with self.assertRaisesRegex(ValueError, 'split manifest mismatch'):
                    data.build(args)
                self.assertEqual(before, {p.name:data.sha(p) for p in output.iterdir()})

    def test_existing_bundle_refused_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(output=Path(tmp), replace=False)
            with patch.object(data, 'write_bundle') as writer:
                with self.assertRaises(FileExistsError):
                    data.build(args)
                writer.assert_not_called()

    def test_failed_build_preserves_previous_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'bundle'; output.mkdir()
            (output/'mert.npy').write_bytes(b'original')
            def fail(args, staging):
                (staging/'mert.npy').write_bytes(b'incomplete')
                raise ValueError('corrupt final shard')
            with patch.object(data, 'write_bundle', side_effect=fail):
                with self.assertRaisesRegex(ValueError, 'corrupt'):
                    data.build(types.SimpleNamespace(output=output, replace=True))
            self.assertEqual((output/'mert.npy').read_bytes(), b'original')
            self.assertEqual(list(Path(tmp).iterdir()), [output])

    def test_successful_replacement_keeps_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'bundle'; output.mkdir(); (output/'old').write_text('saved')
            def write(args, staging):
                (staging/'new').write_text('complete')
            with patch.object(data, 'write_bundle', side_effect=write):
                data.build(types.SimpleNamespace(output=output, replace=True))
            self.assertEqual((output/'new').read_text(), 'complete')
            backups = list(Path(tmp).glob('bundle.backup-*'))
            self.assertEqual(len(backups), 1)
            self.assertEqual((backups[0]/'old').read_text(), 'saved')

    def test_shard_provenance_and_duplicate_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); raw = io.BytesIO()
            np.savez(raw, track_ids=np.array(['a']), layer_chunk_means=np.zeros((1, 6, 13, 768)))
            payload = raw.getvalue(); (folder/'shard.npz').write_bytes(payload)
            summary = dict(status='completed', device='cpu', split_manifest_sha256='split', model_revision='model',
                           shards=[dict(shard='shard.npz', sha256=hashlib.sha256(payload).hexdigest(),
                                        records=[dict(track_id='a', status='success')])])
            (folder/'extraction_summary.json').write_text(json.dumps(summary))
            values = np.zeros((1, 6, 13, 768)); available = np.zeros(1, bool)
            for split, revision in [('wrong', 'model'), ('split', 'wrong')]:
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    data.read_shards(folder, {'a': 0}, values, available, split_sha=split, model_revision=revision)
            self.assertFalse(available.any())
            seen = set()
            data.read_shards(folder, {'a': 0}, values, available, split_sha='split', model_revision='model', seen=seen)
            self.assertTrue(available.all())
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                data.read_shards(folder, {'a': 0}, values, available, split_sha='split', model_revision='model', seen=seen)

    def test_feature_alignment_and_hidden_labels(self):
        f = dict(track_ids=np.array(['a','b','c']), artist_ids=np.array(['x','y','z']),
                 split=np.array(['train','validation','test']), y_development=np.array([1.,2.,np.nan]),
                 x_metadata=np.zeros((3, 2)), x_summaries=np.zeros((3, 4)), lyric_vectors=np.zeros((3,384)),
                 **{k: np.ones(3, bool) for k in ('mert_available','lyric_available','lyric_low_risk','lyric_shared_with_training')})
        mert = np.zeros((3,6,13,768))
        data.validate_features(f, mert)
        f['x_metadata'] = np.zeros((2,2))
        with self.assertRaisesRegex(ValueError, 'row count'):
            data.validate_features(f, mert)
        f['x_metadata'] = np.zeros((3,2)); f['y_development'][-1] = 4.
        with self.assertRaisesRegex(ValueError, 'exposed test'):
            data.validate_features(f, mert)
        f['y_development'][-1] = np.nan; f['artist_ids'][-1] = 'y'
        with self.assertRaisesRegex(ValueError, 'Artist overlap'):
            data.validate_features(f, mert)

    def test_median_baseline_ignores_heldout_labels_when_fitting(self):
        f = dict(split=np.array(['train','train','validation','test']),
                 y_development=np.array([2., 6., 10., np.nan]), artist_ids=np.array(['a','a','b','c']))
        first = evaluate(f)
        f['y_development'][2:] = [100., -1000.]
        second = evaluate(f)
        self.assertEqual(first['constant'], 4.)
        self.assertEqual(first['constant'], second['constant'])
        self.assertEqual(first['validation']['mae'], 6.)


if __name__ == '__main__':
    unittest.main()
