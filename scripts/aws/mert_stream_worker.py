"""Bounded streaming MERT extraction with immutable per-shard checkpoints."""
import argparse
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import numpy as np
import requests
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
from mert_gpu_worker import fetch


def prepare(track, attempts=2):
    """No imputed audio: record unusable URLs/decodes as failed observations."""
    parsed = urlsplit(str(track.get('preview_url', '')))
    if parsed.scheme != 'https' or parsed.hostname != 'p.scdn.co':
        return {'track_id': track['track_id'], 'status': 'unavailable_url'}
    for attempt in range(attempts):
        try:
            body = bytearray()
            with requests.get(track['preview_url'], stream=True, timeout=(5, 12)) as r:
                r.raise_for_status()
                for block in r.iter_content(65536):
                    body.extend(block)
                    if len(body) > 2*1024*1024:
                        raise ValueError('audio_too_large')
            digest = hashlib.sha256(body).hexdigest()
            if track.get('audio_sha256') and digest != track['audio_sha256']:
                raise ValueError('known_audio_hash_changed')
            # File-backed decode avoids libsndfile virtual-I/O callback crashes
            # observed with concurrent BytesIO MP3 readers on the local Mac.
            with tempfile.NamedTemporaryFile(suffix='.mp3') as audio_file:
                audio_file.write(body)
                audio_file.flush()
                info = sf.info(audio_file.name)
                if not (29.9 <= info.duration <= 30.1 and 0 < info.channels <= 8):
                    raise ValueError('requires_30_second_preview')
                wave, rate = sf.read(audio_file.name, dtype='float32', always_2d=True)
            wave = wave.mean(axis=1)
            divisor = math.gcd(rate, 24000)
            wave = resample_poly(wave, 24000//divisor, rate//divisor).astype(np.float32)
            if 0 < len(wave)%120000 < 2400:
                wave = wave[:len(wave)-len(wave)%120000]
            if len(wave) != 720000 or not np.isfinite(wave).all():
                raise ValueError('invalid_30_second_waveform')
            return {'track_id': track['track_id'], 'status': 'success',
                    'audio_sha256': digest, 'duration_seconds': info.duration,
                    'wave': wave.reshape(6, 120000)}
        except (requests.RequestException, ValueError, RuntimeError) as error:
            if attempt+1 == attempts:
                return {'track_id': track['track_id'], 'status': 'failed',
                        'error': type(error).__name__+': '+str(error)[:180]}
            time.sleep(.5)


def main(a):
    started = time.perf_counter()
    manifest_bytes = Path(a.manifest).read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    tracks = manifest['tracks'][:a.limit] if a.limit else manifest['tracks']
    if len({t['track_id'] for t in tracks}) != len(tracks):
        raise ValueError('Duplicate input track ID')
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    if a.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS unavailable; refusing CPU fallback')
    if a.s3_output and a.device != 'cuda':
        raise ValueError('CPU smoke results must remain local')
    s3 = None
    if a.s3_output:
        import boto3
        uri = urlsplit(a.s3_output)
        if uri.scheme != 's3' or not uri.path.startswith('/encore-benchmark/outputs/'):
            raise ValueError('Unexpected checkpoint destination')
        s3 = boto3.client('s3', region_name='us-west-2')
        bucket, prefix = uri.netloc, uri.path.strip('/')
    model_dir = Path(a.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest['model_files_sha256'].items():
        fetch(f'https://huggingface.co/m-a-p/MERT-v1-95M/resolve/{manifest["model_revision"]}/{name}',
              model_dir/name, expected, 450*1024*1024)
    torch.set_num_threads(4)
    torch.manual_seed(230)
    if a.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_config(config, trust_remote_code=True)
    weights = torch.load(model_dir/'pytorch_model.bin', weights_only=True, map_location='cpu')
    model.load_state_dict(weights, strict=True)
    del weights
    model.eval().requires_grad_(False).to(a.device)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    if processor.sampling_rate != 24000:
        raise ValueError('Unexpected MERT sample rate')
    records, shard_records, ids, layers = [], [], [], []
    infer_seconds, prepare_seconds, checkpoint_seconds = 0., 0., 0.
    timed_out = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(tracks), a.shard_size):
            if time.perf_counter()-started > a.max_seconds:
                timed_out = True
                break
            chunk = tracks[start:start+a.shard_size]
            shard_id = hashlib.sha256(json.dumps([t['track_id'] for t in chunk]).encode()).hexdigest()[:16]
            shard_name = f'shard-{start:06d}-{shard_id}.npz'
            checkpoint_path = output/(shard_name+'.json')
            # A local restart may reuse only a verified shard from this exact manifest.
            if checkpoint_path.exists():
                checkpoint = json.loads(checkpoint_path.read_text())
                raw = (output/shard_name).read_bytes()
                if (checkpoint['input_manifest_sha256'] != manifest_sha or
                    hashlib.sha256(raw).hexdigest() != checkpoint['sha256']):
                    raise ValueError('Existing checkpoint mismatch')
                with np.load(io.BytesIO(raw), allow_pickle=False) as cache:
                    ids.extend(cache['track_ids'].tolist())
                    layers.extend(cache['layer_chunk_means'].astype(np.float32).mean(axis=1).astype(np.float16))
                records.extend(checkpoint['records'])
                shard_records.append(checkpoint)
                continue
            t = time.perf_counter()
            prepared = list(pool.map(prepare, chunk))
            prepare_seconds += time.perf_counter()-t
            good = [r for r in prepared if r['status'] == 'success']
            means = np.empty((0, 6, 13, 768), dtype=np.float16)
            if good:
                wave = np.concatenate([r['wave'] for r in good])
                inputs = processor(list(wave), sampling_rate=24000, return_tensors='pt')
                inferred = []
                if a.device == 'cuda': torch.cuda.synchronize()
                t = time.perf_counter()
                for j in range(0, len(wave), a.batch_size):
                    batch = {k: v[j:j+a.batch_size].to(a.device) for k, v in inputs.items()}
                    if a.device == 'cuda' or (a.device == 'mps' and a.half):
                        ctx = torch.autocast(a.device, dtype=torch.float16)
                    else:
                        ctx = contextlib.nullcontext()
                    with torch.inference_mode(), ctx:
                        states = model(**batch, output_hidden_states=True).hidden_states
                        m = torch.stack([h.float().mean(dim=1) for h in states], dim=1)
                    inferred.append(m.cpu().numpy())
                if a.device == 'cuda': torch.cuda.synchronize()
                infer_seconds += time.perf_counter()-t
                means = np.concatenate(inferred).reshape(len(good), 6, 13, 768).astype(np.float16)
                if not np.isfinite(means).all():
                    raise ValueError('Nonfinite MERT features')
            chunk_records = [{k:v for k,v in r.items() if k != 'wave'} for r in prepared]
            shard_ids = [r['track_id'] for r in good]
            buffer = io.BytesIO()
            np.savez_compressed(buffer, track_ids=np.asarray(shard_ids, dtype='<U22'),
                                layer_chunk_means=means, chunk_offsets_seconds=np.arange(6, dtype=np.float32)*5)
            raw = buffer.getvalue()
            checkpoint = {'shard': shard_name, 'sha256': hashlib.sha256(raw).hexdigest(),
                          'input_manifest_sha256': manifest_sha, 'records': chunk_records}
            (output/shard_name).write_bytes(raw)
            checkpoint_path.write_text(json.dumps(checkpoint))
            t = time.perf_counter()
            if s3:
                # Data first, then receipt. A receipt marks a fully committed shard.
                for name in (shard_name, shard_name+'.json'):
                    s3.put_object(Bucket=bucket, Key=prefix+'/'+name,
                                  Body=(output/name).read_bytes(), ServerSideEncryption='AES256')
            checkpoint_seconds += time.perf_counter()-t
            records.extend(chunk_records)
            shard_records.append(checkpoint)
            ids.extend(shard_ids)
            layers.extend(means.astype(np.float32).mean(axis=1).astype(np.float16))
            print(json.dumps({'attempted': len(records), 'success': len(ids),
                              'elapsed_seconds': time.perf_counter()-started}), flush=True)
    # Small final artifact; full segment/layer shards remain separately checkpointed.
    layer_array = np.asarray(layers, dtype=np.float16).reshape(-1, 13, 768)
    np.savez_compressed(output/'pooled_features.npz', track_ids=np.asarray(ids, dtype='<U22'),
                        layer_means=layer_array)
    summary = {
        'status': 'partial_timeout' if timed_out else 'completed', 'device': a.device,
        'gpu_name': torch.cuda.get_device_name(0) if a.device == 'cuda' else None,
        'input_manifest_sha256': manifest_sha,
        'split_manifest_sha256': manifest['split_manifest_sha256'],
        'model_revision': manifest['model_revision'], 'requested': len(tracks),
        'attempted': len(records), 'success': len(ids), 'failed': len(records)-len(ids),
        'audio_prepare_seconds': prepare_seconds, 'inference_seconds': infer_seconds,
        'checkpoint_upload_seconds': checkpoint_seconds,
        'elapsed_seconds': time.perf_counter()-started,
        'batch_size_windows': a.batch_size, 'shard_size_tracks': a.shard_size,
        'precision': 'cuda_float16_autocast' if a.device == 'cuda' else a.device+('_float16_autocast' if a.half else '_float32'),
        'shards': shard_records, 'records': records,
        'scope': manifest.get('scope', 'Frozen audio extraction; no labels or test tracks supplied.'),
    }
    (output/'extraction_summary.json').write_text(json.dumps(summary, indent=2))
    if s3:
        for name in ('pooled_features.npz', 'extraction_summary.json'):
            s3.upload_file(str(output/name), bucket, prefix+'/'+name,
                           ExtraArgs={'ServerSideEncryption': 'AES256'})
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','shards')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model-dir', default='/tmp/encore-model')
    p.add_argument('--device', choices=['cuda','mps','cpu'], default='cuda')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--shard-size', type=int, default=16)
    p.add_argument('--max-seconds', type=int, default=2400)
    p.add_argument('--half', action='store_true', help='float16 autocast on MPS (CUDA always uses it)')
    p.add_argument('--s3-output')
    main(p.parse_args())
