import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('mert_training_worker',ROOT/'scripts/aws/train_mert_heads_worker.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class MertCacheValidationTests(unittest.TestCase):
    def fixture(self, folder, cross_split=False):
        m.CACHE=folder/'cache';m.CACHE.mkdir()
        m.OUT=folder/'model';m.OUT.mkdir()
        records=[{'track_id':'train1','status':'success','audio_sha256':'a'*64},
                 {'track_id':'val1','status':'success','audio_sha256':('a' if cross_split else 'b')*64},
                 {'track_id':'train2','status':'failed','error':'unavailable'}]
        name='shard-000000-1234567890abcdef.npz'
        np.savez_compressed(m.CACHE/name,track_ids=np.array(['train1','val1']),
            layer_chunk_means=np.ones((2,6,13,768),dtype=np.float16),
            chunk_offsets_seconds=np.arange(6,dtype=np.float32)*5)
        shard={'shard':name,'sha256':hashlib.sha256((m.CACHE/name).read_bytes()).hexdigest(),
               'input_manifest_sha256':'input','records':records}
        summary={'status':'completed','device':'cuda','input_manifest_sha256':'input',
                 'split_manifest_sha256':'split','model_revision':'revision','success':2,
                 'records':records,'shards':[shard]}
        raw=json.dumps(summary).encode();(m.CACHE/'extraction_summary.json').write_bytes(raw)
        config={'cache_summary_sha256':hashlib.sha256(raw).hexdigest(),
                'extraction_input_manifest_sha256':'input','split_manifest_sha256':'split','model_revision':'revision'}
        data={'track_ids':np.array(['train1','val1','train2']),
              'split':np.array(['train','validation','train']),
              'artist_ids':np.array(['a','b','a']),'mert_available':np.array([True,True,False])}
        return data,config,name

    def test_valid_cache_keeps_missing_track_with_explicit_mask(self):
        with tempfile.TemporaryDirectory() as d:
            data,c,_=self.fixture(Path(d));raw,mask,train,val=m.validate_and_assemble(data,c)
            self.assertEqual(raw.shape,(3,6,13,768))
            np.testing.assert_array_equal(mask,[True,True,False])
            self.assertTrue((raw[2]==0).all())
            self.assertEqual((len(train),len(val)),(2,1))

    def test_tampered_shard_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as d:
            data,c,name=self.fixture(Path(d));(m.CACHE/name).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):m.validate_and_assemble(data,c)

    def test_cross_split_identical_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            data,c,_=self.fixture(Path(d),cross_split=True)
            with self.assertRaisesRegex(ValueError,'cross train/validation'):m.validate_and_assemble(data,c)


if __name__=='__main__':unittest.main()
