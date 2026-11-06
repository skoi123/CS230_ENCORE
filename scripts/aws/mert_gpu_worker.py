"""Bounded MERT CUDA benchmark. Public audio inputs only; no AWS credentials.

The launch bundle supplies manifest.json with pinned model hashes and 12 training
clips. CPU mode exists for local verification, never as a silent GPU fallback.
"""
import argparse
import base64
import contextlib
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

RATE, WINDOW = 24000, 120000


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def fetch(url, path, expected, cap):
    if path.exists() and digest(path) == expected: return
    partial = path.with_suffix(path.suffix+'.partial')
    size = 0
    with requests.get(url, stream=True, timeout=(10,45)) as response:
        response.raise_for_status()
        with partial.open('wb') as handle:
            for block in response.iter_content(1024*1024):
                size += len(block)
                if size > cap: raise ValueError('Download exceeds cap')
                handle.write(block)
    if digest(partial) != expected: raise ValueError('Downloaded hash mismatch: '+path.name)
    partial.replace(path)


def main(args):
    started = time.perf_counter()
    manifest = json.loads(Path(args.manifest).read_text())
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    model_dir, audio_dir = Path(args.model_dir), Path(args.audio_dir)
    model_dir.mkdir(parents=True, exist_ok=True); audio_dir.mkdir(parents=True, exist_ok=True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing a paid CPU fallback')
    torch.set_num_threads(4); torch.manual_seed(230)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tracks = manifest['tracks'][:args.limit] if args.limit else manifest['tracks']
    if not tracks: raise ValueError('Empty benchmark manifest')
    for name, expected in manifest['model_files_sha256'].items():
        url = f'https://huggingface.co/m-a-p/MERT-v1-95M/resolve/{manifest["model_revision"]}/{name}'
        fetch(url, model_dir/name, expected, 450*1024*1024)
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_config(config, trust_remote_code=True)
    weights = torch.load(model_dir/'pytorch_model.bin', map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True); del weights
    model.eval().requires_grad_(False).to(args.device)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    if processor.sampling_rate != RATE: raise ValueError('Unexpected model sample rate')

    def prepare(track):
        if urlsplit(track['preview_url']).hostname != 'p.scdn.co': raise ValueError('Unexpected audio hostname')
        path = audio_dir/(track['track_id']+'.mp3')
        fetch(track['preview_url'],path,track['audio_sha256'],2*1024*1024)
        info = sf.info(str(path))
        if not (0 < info.duration <= 65 and 0 < info.channels <= 8): raise ValueError('Unexpected audio metadata')
        samples, rate = sf.read(str(path),dtype='float32',always_2d=True)
        mono = samples.mean(axis=1)
        divisor = math.gcd(rate,RATE)
        waveform = resample_poly(mono,RATE//divisor,rate//divisor).astype(np.float32)
        remainder = len(waveform)%WINDOW
        if 0 < remainder < RATE//10: waveform = waveform[:-remainder]
        if len(waveform) != 6*WINDOW or not np.isfinite(waveform).all():
            raise ValueError('Benchmark requires a finite 30-second preview')
        return waveform.reshape(6,WINDOW)

    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool: clips = list(pool.map(prepare,tracks))
    audio_prepare_seconds = time.perf_counter()-begin
    windows = np.concatenate(clips)
    inputs = processor(list(windows),sampling_rate=RATE,return_tensors='pt')

    def synchronize():
        if args.device == 'cuda': torch.cuda.synchronize()

    def run(batch_size, precision):
        all_means = []
        for start in range(0,len(windows),batch_size):
            if time.perf_counter()-started > args.max_seconds: raise TimeoutError('Worker time limit reached')
            batch = {k:v[start:start+batch_size].to(args.device) for k,v in inputs.items()}
            context = torch.autocast('cuda',dtype=torch.float16) if precision == 'float16' else contextlib.nullcontext()
            with torch.inference_mode(),context:
                result = model(**batch,output_hidden_states=True)
                means = torch.stack([h.float().mean(dim=1) for h in result.hidden_states],dim=1)
            all_means.append(means.cpu().numpy())
        synchronize()
        return np.concatenate(all_means)

    # One-window warmup before any reported timings.
    with torch.inference_mode(): model(**{k:v[:1].to(args.device) for k,v in inputs.items()},output_hidden_states=True)
    synchronize()
    combinations = [(1,'float32')]
    if args.device == 'cuda': combinations += [(b,'float16') for b in args.batches]
    records, baseline, winning, winning_means = [], None, None, None
    for batch_size,precision in combinations:
        if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
        timings, candidate = [], None
        try:
            for _ in range(args.repeats):
                synchronize(); begin = time.perf_counter()
                candidate = run(batch_size,precision)
                timings.append(time.perf_counter()-begin)
            if not np.isfinite(candidate).all(): raise ValueError('Nonfinite embeddings')
            if baseline is None: baseline = candidate.copy()
            a,b = baseline.astype(float),candidate.astype(float)
            cosine = np.sum(a*b,axis=2)/(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2))
            minimum_cosine = float(cosine.min())
            if minimum_cosine < 0.999: raise ValueError('Precision/batching changes embeddings excessively')
            elapsed = float(np.median(timings))
            record = {'batch_size_windows':batch_size,'precision':precision,'median_seconds':elapsed,
                'clips_per_second':len(tracks)/elapsed,'minimum_cosine_vs_float32':minimum_cosine,
                'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/1024**3 if args.device == 'cuda' else None,
                'peak_cuda_reserved_gib':torch.cuda.max_memory_reserved()/1024**3 if args.device == 'cuda' else None}
            if winning is None or elapsed < winning['median_seconds']: winning,winning_means = record,candidate.copy()
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            record = {'batch_size_windows':batch_size,'precision':precision,'error':'CUDA out of memory'}
        except (RuntimeError,ValueError) as error:
            if baseline is None: raise
            record = {'batch_size_windows':batch_size,'precision':precision,'error':type(error).__name__+': '+str(error)[:200]}
            if args.device == 'cuda': torch.cuda.empty_cache()
        records.append(record)
    reference = np.frombuffer(base64.b64decode(manifest['reference_first_window_last_layer_fp16']),dtype='<f2').astype(float)
    first = baseline[0,-1].astype(float)
    reference_cosine = float(np.dot(first,reference)/(np.linalg.norm(first)*np.linalg.norm(reference)))
    if reference_cosine < 0.999: raise ValueError('GPU result disagrees with local pilot reference')
    cache_bytes = 0
    for index,track in enumerate(tracks):
        path = output/(track['track_id']+'.npz')
        np.savez_compressed(path,layer_chunk_means=winning_means[index*6:(index+1)*6].astype(np.float16),
            chunk_offsets_seconds=np.arange(6,dtype=np.float32)*5)
        cache_bytes += path.stat().st_size
    hours = manifest['development_tracks']/winning['clips_per_second']/3600
    report = {'status':'success','device':args.device,'gpu_name':torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
        'tracks':len(tracks),'windows':len(windows),'model_revision':manifest['model_revision'],
        'manifest_sha256':manifest['split_manifest_sha256'],'audio_prepare_seconds':audio_prepare_seconds,
        'precision_and_batch_benchmarks':records,'selected':winning,'local_reference_cosine':reference_cosine,
        'estimated_development_inference_hours':hours,
        'estimated_development_compute_usd_inference_only':hours*manifest['planning_instance_usd_per_hour'] if args.device == 'cuda' else None,
        'cached_embedding_bytes':cache_bytes,'elapsed_worker_seconds':time.perf_counter()-started,
        'versions':{'torch':torch.__version__,'transformers':__import__('transformers').__version__,'numpy':np.__version__},
        'scope':'Frozen extraction only. No labels, training, or test evaluation.',
        'projection_limits':'Inference-only extrapolation; excludes bulk downloads, failures, setup and other full-run overhead.'}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--model-dir',default='model')
    parser.add_argument('--audio-dir',default='audio')
    parser.add_argument('--output',default='results')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--batches',type=int,nargs='+',default=[1,4,8])
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--max-seconds',type=int,default=3600)
    arguments = parser.parse_args()
    main(arguments)
