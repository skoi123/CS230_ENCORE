"""Label-free frozen multilingual lyric extraction; chunk-capped and hash checked."""
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from download_lyric_model import download
from semantic_lyric_encoder import chunk_text,encode_chunks,load_encoder
OUT=Path('/opt/ml/model');CODE=Path('/opt/ml/input/data/code');DATA=Path('/opt/ml/input/data/text')


def main():
    import boto3
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    config=json.loads((CODE/'training_config.json').read_text())
    for name,expected in config['input_sha256'].items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=expected:raise ValueError('Input changed: '+name)
    ids=dict(np.load(DATA/'development_ids.npz',allow_pickle=False))
    if set(ids['split'])!={'train','validation'}:raise ValueError('Unexpected partition')
    records=[json.loads(line) for line in gzip.open(DATA/'texts.jsonl.gz','rt',encoding='utf-8')]
    lookup={t:i for i,t in enumerate(ids['track_ids'].tolist())}
    if len(lookup)!=len(ids['track_ids']) or {r['track_id'] for r in records}!=set(ids['track_ids'][ids['available']]):
        raise ValueError('Text membership differs')
    unique={};track_hash={}
    for r in records:
        digest=hashlib.sha256(r['text'].encode()).hexdigest()
        if digest!=r['encoding_sha256']:raise ValueError('Encoding hash mismatch')
        if r['track_id'] in track_hash:raise ValueError('Duplicate track')
        unique.setdefault(digest,r['text']);track_hash[r['track_id']]=digest
    keys=sorted(unique);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    model_dir=Path('/tmp/lyric-model');manifest=download(model_dir)
    if manifest['file_sha256']!=config['model_file_sha256']:raise ValueError('Pinned model files differ')
    tokenizer,model=load_encoder(model_dir,'cuda')
    pilot=[]
    for key in keys[:8]:
        chunks,_=chunk_text(tokenizer,unique[key]);pilot.extend(chunks[:2])
    fp32=encode_chunks(model,tokenizer,pilot,'cuda',False)
    fp16=encode_chunks(model,tokenizer,pilot,'cuda',True)
    cosine=np.sum(fp32*fp16,axis=1)/(np.linalg.norm(fp32,axis=1)*np.linalg.norm(fp16,axis=1))
    use_fp16=bool(cosine.min()>=.999)
    s3=boto3.client('s3',region_name='us-west-2')
    def upload(name):s3.upload_file(str(OUT/name),config['bucket'],config['output_prefix']+'/'+name,ExtraArgs={'ServerSideEncryption':'AES256'})
    shards=[];all_vectors=[];all_counts=[];all_caps=[]
    for first in range(0,len(keys),256):
        if time.perf_counter()-start>config['worker_seconds']-120:raise RuntimeError('Extraction runtime budget reached')
        batch_keys=keys[first:first+256];sums=np.zeros((len(batch_keys),384),dtype=np.float64)
        counts=np.zeros(len(batch_keys),dtype=np.int32);caps=np.zeros((len(batch_keys),2),dtype=bool)
        pending=[];owners=[];weights=[]
        def flush():
            if not pending:return
            values=encode_chunks(model,tokenizer,pending,'cuda',use_fp16)
            np.add.at(sums,np.asarray(owners),values*np.asarray(weights)[:,None])
            pending.clear();owners.clear();weights.clear()
        for index,key in enumerate(batch_keys):
            chunks,coverage=chunk_text(tokenizer,unique[key]);counts[index]=len(chunks)
            caps[index]=[coverage['character_cap'],coverage['chunk_cap']]
            for chunk in chunks:
                pending.append(chunk);owners.append(index);weights.append(sum(chunk['attention_mask']))
                if len(pending)==64:flush()
        flush();vectors=(sums/np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-12)).astype(np.float16)
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors.astype(np.float32),axis=1),1,atol=.005):
            raise ValueError('Invalid semantic vectors')
        name=f'lyric-shard-{first//256:05d}.npz'
        np.savez_compressed(OUT/name,encoding_sha256=np.asarray(batch_keys),vectors=vectors,chunk_counts=counts,cap_flags=caps)
        receipt=dict(shard=name,sha256=hashlib.sha256((OUT/name).read_bytes()).hexdigest(),
            unique_texts=len(batch_keys),model_revision=config['model_revision'],text_manifest_sha256=config['input_sha256']['texts.jsonl.gz'])
        (OUT/(name+'.json')).write_text(json.dumps(receipt,indent=2));upload(name);upload(name+'.json');shards.append(receipt)
        all_vectors.append(vectors);all_counts.append(counts);all_caps.append(caps)
        if first%2048==0:print(json.dumps({'unique_texts_completed':first+len(batch_keys),'total_unique':len(keys),'elapsed':time.perf_counter()-start}),flush=True)
    matrix=np.concatenate(all_vectors);counts=np.concatenate(all_counts);caps=np.concatenate(all_caps)
    hash_index={key:i for i,key in enumerate(keys)}
    per_track=np.zeros((len(lookup),384),dtype=np.float16);track_counts=np.zeros(len(lookup),dtype=np.int32)
    per_caps=np.zeros((len(lookup),2),dtype=bool)
    for track,key in track_hash.items():
        row=lookup[track];i=hash_index[key];per_track[row]=matrix[i];track_counts[row]=counts[i];per_caps[row]=caps[i]
    np.savez_compressed(OUT/'embeddings.npz',**ids,vectors=per_track,chunk_counts=track_counts,cap_flags=per_caps)
    summary=dict(status='completed',scope='Development text only; no popularity targets provided to encoder.',
        tracks=len(lookup),available=int(ids['available'].sum()),low_risk=int(ids['low_risk'].sum()),unique_exact_texts=len(keys),
        model=config['model'],model_revision=config['model_revision'],model_file_sha256=config['model_file_sha256'],
        frozen_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=0,
        gpu_name=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),
        dimension=384,precision='float16 autocast' if use_fp16 else 'float32 reference fallback',
        float16_reference_min_cosine=float(cosine.min()),
        chunk_policy='128-token chunks with tokenizer special tokens; max16 uniformly selected chunks; first200000 characters cap; normalized chunk vectors pooled by valid-token count and normalized again.',
        chunk_capped_unique_texts=int(caps[:,1].sum()),character_capped_unique_texts=int(caps[:,0].sum()),
        input_sha256=config['input_sha256'],split_manifest_sha256=config['split_manifest_sha256'],shards=shards,
        embeddings_sha256=hashlib.sha256((OUT/'embeddings.npz').read_bytes()).hexdigest(),elapsed_seconds=time.perf_counter()-start,
        test_scored=False)
    (OUT/'extraction_summary.json').write_text(json.dumps(summary,indent=2));upload('embeddings.npz');upload('extraction_summary.json')


if __name__=='__main__':main()
