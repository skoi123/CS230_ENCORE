import copy
import gzip
import io
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from semantic_artifacts import sha,validate_embeddings,validate_shards


def packed(**fields):
    stream=io.BytesIO();np.savez_compressed(stream,**fields);return stream.getvalue()


class ArtifactTests(unittest.TestCase):
    def fixture(self):
        ids=dict(track_ids=np.array(['t1','t2','v1','v2']),artist_ids=np.array(['a','a','b','b']),
            split=np.array(['train','train','validation','validation']),available=np.array([True,True,True,False]),
            low_risk=np.array([True,False,True,False]),shared_with_training=np.array([True,True,True,False]),
            normalized_text_sha256=np.array(['n1','n2','n1','']))
        texts=['one','two','one'];tracks=['t1','t2','v1']
        records=[dict(track_id=t,text=s,encoding_sha256=sha(s.encode())) for t,s in zip(tracks,texts)]
        manifest=gzip.compress(('\n'.join(map(json.dumps,records))+'\n').encode())
        keys=sorted(set(r['encoding_sha256'] for r in records))
        vectors=np.zeros((4,384),np.float16);vectors[:3,0]=1
        data=dict(ids,vectors=vectors,chunk_counts=np.array([1,1,1,0],np.int32),cap_flags=np.zeros((4,2),bool))
        raw=packed(**data)
        config=dict(model='pinned-model',model_revision='revision',model_file_sha256={'weights':'digest'},
            input_sha256={'texts.jsonl.gz':sha(manifest)},split_manifest_sha256='split')
        shard=packed(encoding_sha256=np.array(keys),vectors=np.tile(vectors[0],(2,1)),chunk_counts=np.ones(2,np.int32),cap_flags=np.zeros((2,2),bool))
        receipt=dict(shard='lyric-shard-00000.npz',sha256=sha(shard),unique_texts=2,model_revision='revision',text_manifest_sha256=sha(manifest))
        summary=dict(config,status='completed',test_scored=False,trainable_parameters=0,frozen_parameters=117653760,
            dimension=384,precision='float16 autocast',float16_reference_min_cosine=.9999,tracks=4,available=3,low_risk=2,
            embeddings_sha256=sha(raw),unique_exact_texts=2,shards=[receipt],character_capped_unique_texts=0,chunk_capped_unique_texts=0)
        files={'lyric-shard-00000.npz':shard,'lyric-shard-00000.npz.json':json.dumps(receipt).encode()}
        return ids,config,summary,raw,files,manifest,data

    def test_complete_mapping_and_shard_integrity(self):
        ids,config,summary,raw,files,manifest,_=self.fixture()
        data=validate_embeddings(raw,summary,ids,config)
        self.assertEqual(validate_shards(files,data,summary,manifest),2)
        changed=dict(files);changed['lyric-shard-00000.npz']+=b'corruption'
        with self.assertRaises(ValueError):validate_shards(changed,data,summary,manifest)

    def test_missing_text_and_cross_partition_ids_are_rejected(self):
        ids,config,summary,raw,files,manifest,data=self.fixture()
        changed=copy.deepcopy(data);changed['vectors'][3,0]=1
        raw=packed(**changed);summary['embeddings_sha256']=sha(raw)
        with self.assertRaises(ValueError):validate_embeddings(raw,summary,ids,config)
        changed=copy.deepcopy(data);changed['artist_ids'][2]='a'
        ids['artist_ids'][2]='a';raw=packed(**changed);summary['embeddings_sha256']=sha(raw)
        with self.assertRaises(ValueError):validate_embeddings(raw,summary,ids,config)

    def test_wrong_track_vector_mapping_is_rejected(self):
        ids,config,summary,raw,files,manifest,data=self.fixture()
        data['vectors'][0]=np.roll(data['vectors'][0],1)
        with self.assertRaises(AssertionError):validate_shards(files,data,summary,manifest)


if __name__=='__main__':unittest.main()
