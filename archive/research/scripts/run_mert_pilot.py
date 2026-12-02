"""Benchmark frozen MERT on six cached training clips; no popularity training.

Run in the isolated environment: .venv-mert/bin/python scripts/run_mert_pilot.py
The pinned, reviewed model files are under data/external/mert_pilot/.
"""
import hashlib
import json
import math
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.signal import resample_poly
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / '.runtime_deps'))
import soundfile as sf

MODEL = ROOT / 'data/external/mert_pilot'
OUT = ROOT / 'runs/mert_pilot_v1'
RATE = 24000
WINDOW = 5 * RATE


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


class MemoryMonitor:
    def __init__(self):
        self.peak_rss = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        process = psutil.Process()
        while not self.stop.is_set():
            self.peak_rss = max(self.peak_rss, process.memory_info().rss)
            self.stop.wait(0.02)


def sync(device):
    if device == 'mps': torch.mps.synchronize()


def decode(path):
    start = time.perf_counter()
    audio, source_rate = sf.read(str(path), dtype='float32', always_2d=True)
    mono = audio.mean(axis=1)
    decode_seconds = time.perf_counter()-start
    start = time.perf_counter()
    divisor = math.gcd(source_rate, RATE)
    resampled = resample_poly(mono, RATE//divisor, source_rate//divisor).astype(np.float32)
    # The preview encoder occasionally adds one final sample; ignore sub-0.1s tails.
    remainder = len(resampled) % WINDOW
    dropped = remainder if remainder < RATE//10 else 0
    if dropped: resampled = resampled[:-dropped]
    if len(resampled) % WINDOW:
        raise ValueError('Pilot expects complete 5-second windows; meaningful partial tail needs explicit masking')
    if not np.isfinite(resampled).all() or len(resampled) == 0:
        raise ValueError('Invalid audio input')
    return resampled, {'source_sample_rate': source_rate, 'source_duration_seconds': len(mono)/source_rate,
        'decode_seconds': decode_seconds, 'resample_seconds': time.perf_counter()-start,
        'resampled_samples': len(resampled), 'dropped_sub_0_1s_tail_samples': dropped}


def main():
    (OUT / 'embeddings').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(230)
    monitor = MemoryMonitor(); monitor.thread.start()
    revision = json.loads((MODEL / 'hub_metadata.json').read_text())['sha']
    sample = pd.read_csv(ROOT / 'reports/content_feasibility/preview_sample.csv').sample(n=6, random_state=230).sort_values('track_id').reset_index(drop=True)
    known = pd.read_csv(ROOT / 'reports/content_feasibility/preview_results.csv').set_index('track_id')
    manifest = pd.read_csv(ROOT / 'data/processed/split_manifest.csv')
    if not set(sample.track_id) <= set(manifest.loc[manifest.split.eq('train'), 'track_id']):
        raise ValueError('Pilot includes non-training track')
    sample[['track_id', 'artist_id', 'stratum']].to_csv(OUT / 'sample.csv', index=False)
    for track in sample.track_id:
        if digest(ROOT / 'data/audio_feasibility' / (track+'.mp3')) != known.loc[track, 'audio_file_sha256']:
            raise ValueError('Cached audio hash mismatch')
    print('Loading pinned MERT weights, frozen float32...', flush=True)
    start = time.perf_counter()
    config = AutoConfig.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_config(config, trust_remote_code=True)
    # Native PyTorch strict loading invokes the backwards-compatible weight-norm
    # hooks (old weight_g/weight_v names → current parametrizations). The older
    # Transformers loader otherwise misclassifies these keys before invoking hooks.
    weights = torch.load(MODEL / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    del weights
    model.eval().requires_grad_(False)
    load_seconds = time.perf_counter()-start
    processor = Wav2Vec2FeatureExtractor.from_pretrained(str(MODEL), local_files_only=True)
    if processor.sampling_rate != RATE: raise ValueError('Unexpected MERT sample rate')
    first_audio, _ = decode(ROOT / 'data/audio_feasibility' / (sample.track_id.iloc[0]+'.mp3'))
    first_input = processor(first_audio[:WINDOW], sampling_rate=RATE, return_tensors='pt')

    def infer(inputs, device):
        with torch.inference_mode():
            result = model(**{k:v.to(device) for k,v in inputs.items()}, output_hidden_states=True)
            means = torch.stack([layer[0].mean(dim=0) for layer in result.hidden_states])
            frames = result.last_hidden_state[0]
            sync(device)
            return means.cpu().numpy(), frames.cpu().numpy()

    # Warm up each backend, then time the same 5-second input.
    model.to('cpu'); infer(first_input, 'cpu')
    start = time.perf_counter(); cpu_means, _ = infer(first_input, 'cpu'); cpu_seconds = time.perf_counter()-start
    backend = {'cpu_warmed_5s_seconds': cpu_seconds}
    device, mps_driver_max = 'cpu', 0
    if torch.backends.mps.is_available():
        try:
            model.to('mps'); infer(first_input, 'mps')
            sync('mps'); start = time.perf_counter()
            mps_means, _ = infer(first_input, 'mps')
            backend['mps_warmed_5s_seconds'] = time.perf_counter()-start
            a, b = cpu_means.astype(float), mps_means.astype(float)
            backend['cpu_mps_layer_mean_cosine_min'] = float(np.min(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))))
            backend['cpu_mps_layer_mean_max_abs_difference'] = float(np.max(np.abs(a-b)))
            if backend['cpu_mps_layer_mean_cosine_min'] < 0.999:
                raise ValueError('Unexpected CPU/MPS embedding discrepancy')
            device = 'mps'
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            backend['mps_failure'] = type(exc).__name__ + ': ' + str(exc)[:300]
            model.to('cpu'); device = 'cpu'
    model.to(device)
    repeated_a, _ = infer(first_input, device)
    repeated_b, _ = infer(first_input, device)
    repeat_max = float(np.max(np.abs(repeated_a-repeated_b)))
    print('Backend benchmark:', json.dumps(backend), 'selected:', device, flush=True)
    rows = []
    for track in sample.track_id:
        total_start = time.perf_counter()
        audio_path = ROOT / 'data/audio_feasibility' / (track+'.mp3')
        audio, row = decode(audio_path)
        chunk_means, last_frames = [], []
        preprocessing_seconds, inference_seconds = 0., 0.
        for start_sample in range(0, len(audio), WINDOW):
            begin = time.perf_counter()
            inputs = processor(audio[start_sample:start_sample+WINDOW], sampling_rate=RATE, return_tensors='pt')
            preprocessing_seconds += time.perf_counter()-begin
            sync(device); begin = time.perf_counter()
            means, frames = infer(inputs, device)
            inference_seconds += time.perf_counter()-begin
            if means.shape != (13, 768) or frames.shape[1] != 768:
                raise ValueError('Unexpected MERT dimensions')
            if not np.isfinite(means).all() or not np.isfinite(frames).all():
                raise ValueError('Nonfinite embeddings')
            chunk_means.append(means); last_frames.append(frames)
            if device == 'mps': mps_driver_max = max(mps_driver_max, int(torch.mps.driver_allocated_memory()))
        means, frames = np.stack(chunk_means), np.concatenate(last_frames)
        path = OUT / 'embeddings' / (track+'.npz')
        begin = time.perf_counter()
        np.savez_compressed(path, layer_chunk_means=means.astype(np.float16),
            layer_clip_means=means.mean(axis=0).astype(np.float32),
            last_layer_frames=frames.astype(np.float16),
            last_layer_clip_mean=means[:, -1].mean(axis=0).astype(np.float32),
            chunk_offsets_seconds=np.arange(len(means), dtype=np.float32)*5)
        saving_seconds = time.perf_counter()-begin
        with np.load(path) as cached:
            np.testing.assert_allclose(cached['layer_chunk_means'].astype(np.float32), means, rtol=0.001, atol=0.004)
            if not np.isfinite(cached['last_layer_frames']).all(): raise ValueError('Invalid cached frames')
        row.update({'track_id': track, 'chunks': len(means), 'last_layer_frames': len(frames),
            'preprocessing_seconds': preprocessing_seconds, 'inference_seconds': inference_seconds,
            'saving_seconds': saving_seconds, 'total_seconds': time.perf_counter()-total_start,
            'chunk_means_float16_bytes': means.size*2, 'last_layer_frames_float16_bytes': frames.size*2,
            'clip_last_layer_float32_bytes': 768*4, 'actual_npz_bytes': path.stat().st_size,
            'audio_sha256': digest(audio_path), 'embedding_sha256': digest(path)})
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / 'extraction_results.csv', index=False)
        print(f'{track}: {row["chunks"]} chunks, {inference_seconds:.3f}s inference, {row["total_seconds"]:.3f}s total', flush=True)
    monitor.stop.set(); monitor.thread.join()
    table = pd.DataFrame(rows)
    n_development, n_all = int(manifest.split.ne('test').sum()), len(manifest)
    mean_time = float(table.total_seconds.mean())
    summary = {
        'model': 'm-a-p/MERT-v1-95M', 'revision': revision, 'model_load_seconds': load_seconds,
        'parameter_count': sum(p.numel() for p in model.parameters()), 'model_frozen': True,
        'checkpoint_loading': 'Native PyTorch strict state-dict load; all keys matched, including automatic legacy weight-norm name migration.',
        'device': device, 'dtype': 'float32 inference; float16 segment/frame caches',
        'audio_preprocessing': 'Stereo mean to mono, scipy resample_poly 44100→24000 Hz, non-overlapping 5s chunks, processor normalization per chunk; sub-0.1s final tails dropped.',
        'sample_tracks': len(table), 'sample_scope': 'Six of the existing stratified cached training clips; no labels used.',
        'backend_benchmark': backend, 'repeat_same_input_max_abs_difference': repeat_max,
        'mean_inference_seconds_per_30s_clip': float(table.inference_seconds.mean()),
        'mean_total_seconds_per_30s_clip': mean_time,
        'observed_process_peak_rss_gib': monitor.peak_rss/1024**3,
        'max_observed_mps_driver_allocation_gib': mps_driver_max/1024**3,
        'memory_note': 'RSS sampled every 20ms; MPS driver allocation sampled after forwards. Unified-memory quantities overlap and must not be added; not a guaranteed instantaneous peak.',
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'physical_memory_gib': psutil.virtual_memory().total/1024**3},
        'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'transformers': __import__('transformers').__version__, 'numpy': np.__version__, 'soundfile': sf.__version__},
        'estimated_sequential_extraction_hours_development': mean_time*n_development/3600,
        'estimated_sequential_extraction_hours_all': mean_time*n_all/3600,
        'estimated_chunk_means_float16_gib_all': float(table.chunk_means_float16_bytes.mean())*n_all/1024**3,
        'estimated_last_layer_frames_float16_gib_all': float(table.last_layer_frames_float16_bytes.mean())*n_all/1024**3,
        'estimated_single_clip_vector_float32_mib_all': 768*4*n_all/1024**2,
        'projection_note': 'Six-clip local extrapolation; excludes downloading, failures, thermal/load changes, batching improvements, one-time setup and full-run overhead. Not a GPU/cloud benchmark.',
        'cache_semantics': '13 layer means per 5s chunk retain coarse time structure; last-layer frames retain finer time detail. Chunking changes context versus a single full-clip forward.',
        'performance_claim': 'Extraction feasibility only; no popularity model fitted on MERT and no test prediction.',
        'model_files_sha256': {p.name:digest(p) for p in sorted(MODEL.iterdir()) if p.suffix in ['.py','.json','.bin']},
        'script_sha256': digest(Path(__file__)), 'manifest_sha256': digest(ROOT / 'data/processed/split_manifest.csv'),
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
