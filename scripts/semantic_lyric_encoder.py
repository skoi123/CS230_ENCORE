"""Pinned multilingual sentence encoder with explicit long-lyric chunk coverage."""
import numpy as np
import torch


def chunk_text(tokenizer,text,max_chunks=16,max_characters=200000):
    clipped=len(text)>max_characters
    encoded=tokenizer(text[:max_characters],truncation=True,max_length=128,stride=0,
        return_overflowing_tokens=True,return_attention_mask=True,padding=False)
    total=len(encoded['input_ids'])
    chosen=np.linspace(0,total-1,min(max_chunks,total)).round().astype(int).tolist()
    keys=[k for k in ('input_ids','attention_mask','token_type_ids') if k in encoded]
    chunks=[{k:encoded[k][i] for k in keys} for i in chosen]
    return chunks,dict(total_chunks=total,selected_chunks=len(chunks),character_cap=clipped,chunk_cap=total>max_chunks)


def masked_mean(hidden,attention_mask):
    weights=attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden*weights).sum(dim=1)/weights.sum(dim=1).clamp_min(1e-9)


def encode_chunks(model,tokenizer,chunks,device,fp16=False):
    inputs={k:v.to(device) for k,v in tokenizer.pad(chunks,padding=True,return_tensors='pt').items()}
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16,enabled=fp16):
        hidden=model(**inputs).last_hidden_state.float()
        output=torch.nn.functional.normalize(masked_mean(hidden,inputs['attention_mask']),dim=1)
    return output.cpu().numpy()


def load_encoder(folder,device):
    from transformers import AutoModel,AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_fast=True)
    model,info=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
                                       use_safetensors=True,output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):
        raise ValueError('Unexpected pretrained weight identity: '+str(info))
    model.eval().requires_grad_(False).to(device)
    return tokenizer,model
