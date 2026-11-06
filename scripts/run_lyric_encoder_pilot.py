"""Local frozen semantic-encoder smoke/reference check on training texts only."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from semantic_lyric_encoder import chunk_text,encode_chunks,load_encoder
ROOT=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(4);start=time.perf_counter()
    sample=pd.read_csv(ROOT/'data/processed/semantic_lyrics_v1/private_review_sample.csv')
    sample=sample.loc[sample.split.eq('train')].head(8)
    device='cpu';tokenizer,model=load_encoder(ROOT/'data/external/lyrics_minilm',device)
    load_seconds=time.perf_counter()-start
    chunks=[];coverage=[]
    for text in sample.text_excerpt.fillna(''):
        block,info=chunk_text(tokenizer,text);chunks.extend(block);coverage.append(info)
    start=time.perf_counter();vectors=encode_chunks(model,tokenizer,chunks,device)
    np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    single=encode_chunks(model,tokenizer,[chunks[0]],device)
    difference=float(np.max(np.abs(single[0]-vectors[0])))
    if difference>1e-5:raise ValueError('Batch-padding changed embedding')
    out=ROOT/'runs/semantic_lyric_pilot_v1';out.mkdir(exist_ok=True)
    summary=dict(status='passed',device=device,sample_tracks=len(sample),chunks=len(chunks),dimension=384,
        frozen_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        model_load_seconds=load_seconds,inference_seconds=time.perf_counter()-start,
        batch_padding_max_abs_difference=difference,scope='Eight training-only 500-character excerpts; smoke test, not whole-lyric throughput estimate.',
        model_revision=json.loads((ROOT/'data/external/lyrics_minilm/download_manifest.json').read_text())['revision'],
        test_scored=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
