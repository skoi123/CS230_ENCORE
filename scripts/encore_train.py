"""Device-agnostic ENCORE trainer for the final study (CUDA, Apple MPS or CPU).

Reproduces the SageMaker multimodal worker's protocol: AdamW (lr 3e-4, wd 1e-3),
batch 512, at most 60 epochs, validation-MAE early stopping (patience 8,
min_delta 0.005) restoring the best checkpoint, predictions clipped to [0, 100].
Residual-fusion runs use Huber + lambda * adversarial CE unless --loss mse.

Experiments are named   <family>[@option=value,...]   e.g.
    residual_metadata_full@lam=0.3
    residual_summaries_full@loss=mse
    residual_metadata_full@pool=fixed
    hitmusicnet
Families include metadata/statistics MLPs, frozen content heads, residual fusion,
`hitmusicnet`, and matched within-artist objectives. See README.md for commands.

Splits: `artist` (locked artist-disjoint train/validation) or `random`
(development rows re-split uniformly at random with the same sizes; encoders
refitted on the new training rows) to measure the artist-leakage gap.

Only development rows are fitted or scored here. A derived audio cache may
normalize all feature rows with training statistics; no test labels are loaded.
Locked test scoring is a separate command in final_evaluation.py.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from artist_pairs import ArtistPairSampler, all_artist_pairs, pair_metrics, paired_loss  # noqa: E402
from encore_data import load_bundle  # noqa: E402
from hitmusicnet import HitMusicNet, pretrain_autoencoder  # noqa: E402
from mert_models import MertRegressor  # noqa: E402
from multimodal_models import MultimodalRegressor  # noqa: E402
from residual_fusion_models import ResidualFusionRegressor, follower_buckets, residual_fusion_loss, residual_spec  # noqa: E402
from evaluation_metrics import score  # noqa: E402

def MLP(d):
    return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(.2),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))


def parse(name):
    family, _, opts = name.partition('@')
    options = dict(lam=0.1, loss='huber', pool='learned')
    for item in filter(None, opts.split(',')):
        key, value = item.split('=')
        if key not in options:
            raise ValueError('Unknown model option: ' + key)
        options[key] = float(value) if key == 'lam' else value
    if not np.isfinite(options['lam']) or options['lam'] < 0:
        raise ValueError('lam must be finite and nonnegative')
    if options['loss'] not in ('huber', 'mse') or options['pool'] not in ('learned', 'fixed'):
        raise ValueError('Expected loss=huber|mse and pool=learned|fixed')
    return family, options


def make_model(family, options, meta_dim, summ_dim):
    if family.startswith('residual_'):
        spec = residual_spec(family)
        return ResidualFusionRegressor(summ_dim if spec['summaries'] else meta_dim, use_lyrics=spec['use_lyrics'],
                                       gated=spec['gated'], adversarial=spec['adversarial'],
                                       learn_pooling=options['pool'] == 'learned')
    if family == 'metadata_reference':
        return MLP(meta_dim)
    if family == 'summaries_reference':
        return MLP(summ_dim)
    if family == 'hitmusicnet':
        return HitMusicNet(summ_dim)
    if family.endswith('_mert_reference'):
        return MertRegressor(metadata_dim=summ_dim if family.startswith('summaries') else meta_dim,
                             learn_pooling=options['pool'] == 'learned')
    if family == 'mert_only':
        return MertRegressor(metadata_dim=0, learn_pooling=options['pool'] == 'learned')
    context = 0 if family.startswith('pair_') else summ_dim if family.startswith('summaries') else meta_dim
    return MultimodalRegressor(context, use_audio=family not in ('metadata_flags', 'metadata_lyrics'),
                               use_lyrics=('multimodal' in family or family == 'metadata_lyrics' or family.startswith('pair_')),
                               gated=family.endswith('_gated'), broad_lyrics=family.endswith('_broad'))


class Data:
    """Device-side tensors for everything except MERT, which streams from a memmap."""

    def __init__(self, bundle, rows, train_rows, val_rows, device, x_meta=None, x_summ=None):
        self.device = device
        self.rows = rows  # bundle row index for each local row
        self.mert = bundle['mert']
        self._file = open(self.mert.filename, 'rb', buffering=0) if getattr(self.mert, 'filename', None) else None
        self.audio_available = bundle['mert_available'][rows]
        x_meta = bundle['x_metadata'][rows] if x_meta is None else x_meta
        x_summ = bundle['x_summaries'][rows] if x_summ is None else x_summ
        self.contexts = {'x_metadata': torch.from_numpy(x_meta).to(device),
                         'x_summaries': torch.from_numpy(x_summ).to(device)}
        self.train, self.val = train_rows, val_rows
        # MERT normalization: per (layer, dim) over observed training windows.
        observed = np.sort(rows[train_rows][self.audio_available[train_rows]])
        total = np.zeros((13, 768)); squares = np.zeros((13, 768)); count = 0
        for c in np.unique(observed//self.CHUNK):
            chunk = self._read_chunk(c)
            sel = observed[observed//self.CHUNK == c]-c*self.CHUNK
            for start in range(0, len(sel), 256):
                block = chunk[sel[start:start+256]].astype(np.float64)
                total += block.sum(axis=(0, 1)); squares += (block*block).sum(axis=(0, 1)); count += len(block)*6
        mean = total/count; scale = np.sqrt(np.maximum(squares/count-mean**2, 1e-10))
        self.audio_mean = torch.from_numpy(mean.astype(np.float32)).to(device)
        self.audio_scale = torch.from_numpy(scale.astype(np.float32)).to(device)
        self._prenorm = False
        if self._file is not None:
            self._use_normalized_cache(bundle['mert_available'], mean.astype(np.float32), scale.astype(np.float32))
        lyrics = bundle['lyric_vectors'][rows].astype(np.float32)
        low = bundle['lyric_low_risk'][rows]; broad = bundle['lyric_available'][rows]
        fit = train_rows[low[train_rows]]
        lm = lyrics[fit].astype(np.float64).mean(0); ls = lyrics[fit].astype(np.float64).std(0).clip(1e-5)
        lyrics = np.clip((lyrics-lm)/ls, -10, 10).astype(np.float32); lyrics[~broad] = 0
        self.lyrics = torch.from_numpy(lyrics).to(device)
        self.low = torch.from_numpy(low).to(device); self.broad = torch.from_numpy(broad).to(device)
        self.audio_mask = torch.from_numpy(self.audio_available).to(device)

    CHUNK = 2048  # bundle rows per contiguous read (~245 MB of float16 MERT)

    def close(self):
        """Release the streaming descriptor without deleting any cached features."""
        handle = getattr(self, '_file', None)
        if handle is not None:
            handle.close()
            self._file = None

    def __del__(self):
        self.close()

    def _use_normalized_cache(self, available, mean, scale):
        """Normalize every bundle row once (train statistics, clamp to +-10, zero rows
        without audio) into an fp16 file next to mert.npy, then stream from it.
        Broadcast normalization on MPS cost ~0.3 s per 512-row batch; this removes it.
        The cache key covers the statistics and the raw file's size and mtime, so a
        rebuilt bundle or a different split gets its own cache. Values differ from
        on-the-fly normalization only by fp16 rounding (relative error <= 2^-11)."""
        raw = Path(self.mert.filename); st = raw.stat()
        key = hashlib.sha256(mean.tobytes()+scale.tobytes()+f'{st.st_size}-{st.st_mtime_ns}'.encode()).hexdigest()[:16]
        path = raw.with_name(f'mert_norm_{key}.npy')
        if not path.exists():
            tmp = path.with_suffix('.tmp.npy')
            out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=self.mert.shape)
            m, s = torch.from_numpy(mean), torch.from_numpy(scale)
            for c in range((len(self.mert)+self.CHUNK-1)//self.CHUNK):
                lo = c*self.CHUNK
                block = ((torch.from_numpy(self._read_chunk(c)).float()-m)/s).clamp_(-10, 10)
                block[~torch.from_numpy(available[lo:lo+len(block)])] = 0
                out[lo:lo+len(block)] = block.half().numpy()
            out.flush(); del out
            os.replace(tmp, path)
        self._file.close()
        self.mert = np.load(path, mmap_mode='r')
        self._file = open(path, 'rb', buffering=0)
        self._cache = {}
        self._prenorm = True

    def _read_chunk(self, c):
        """Rows [c*CHUNK, (c+1)*CHUNK) as an in-RAM array. A direct read is ~12x faster
        than page-faulting the memmap (3 GB/s vs 230 MB/s on the M3 SSD)."""
        stop = min((c+1)*self.CHUNK, len(self.mert))
        if self._file is None:
            return np.array(self.mert[c*self.CHUNK:stop])
        buf = np.empty((stop-c*self.CHUNK,)+self.mert.shape[1:], dtype=self.mert.dtype)
        self._file.seek(self.mert.offset+c*self.CHUNK*self.mert[0].nbytes)
        view = memoryview(buf).cast('B'); got = 0
        while got < len(view):
            n = self._file.readinto(view[got:])
            if not n:
                raise IOError('short read from mert.npy')
            got += n
        return buf

    def _raw(self, local):
        """float16 MERT rows. Batches inside one or two chunks come from a cached
        contiguous read; scattered batches (pair sampling) fall back to fancy indexing."""
        rows = self.rows[local]
        chunks = np.unique(rows//self.CHUNK)
        if len(chunks) > 2:
            order = np.argsort(rows)
            block = np.empty((len(local), 6, 13, 768), dtype=np.float16)
            block[order] = self.mert[rows[order]]
            return block
        cache = getattr(self, '_cache', {})
        for c in chunks:
            if c not in cache:
                cache = {k: v for k, v in cache.items() if k in chunks}
                cache[c] = self._read_chunk(c)
        self._cache = cache
        if len(chunks) == 1:
            return cache[chunks[0]][rows-chunks[0]*self.CHUNK]
        block = np.empty((len(local), 6, 13, 768), dtype=np.float16)
        for c in chunks:
            sel = rows//self.CHUNK == c
            block[sel] = cache[c][rows[sel]-c*self.CHUNK]
        return block

    def chunked_order(self, local, rng):
        """Shuffle chunk order, then rows within each chunk, so reads stay contiguous.
        Rows are stored in track-ID order, unrelated to labels or artists."""
        chunk_of = self.rows[local]//self.CHUNK
        groups = [local[chunk_of == c] for c in np.unique(chunk_of)]
        return np.concatenate([rng.permutation(groups[i]) for i in rng.permutation(len(groups))])

    def audio(self, local):
        """Normalized MERT block for local row indices (np array)."""
        block = self._raw(local)
        values = torch.from_numpy(block).to(self.device).float()
        if self._prenorm:
            return values
        values = ((values-self.audio_mean)/self.audio_scale).clamp(-10, 10)
        return values.masked_fill(~self.audio_mask[torch.as_tensor(local, device=self.device)][:, None, None, None], 0)


def uses_audio(family):
    return not (family in ('metadata_reference', 'summaries_reference', 'hitmusicnet', 'metadata_flags', 'metadata_lyrics'))


def make_forward(model, family, data):
    """forward(local_rows, parts=False) for any family, on the rows held by `data`."""
    device = data.device
    residual = family.startswith('residual_')
    summaries_ctx = family.startswith('summaries') or family == 'hitmusicnet' or (residual and residual_spec(family)['summaries'])
    context = data.contexts['x_summaries' if summaries_ctx else 'x_metadata']
    if family.startswith('pair_'):
        context = torch.empty((len(context), 0), device=device)
    audio_needed = uses_audio(family)

    def forward(local, parts=False):
        ix = torch.as_tensor(local, device=device)
        if family in ('metadata_reference', 'summaries_reference', 'hitmusicnet'):
            return model(context[ix]).flatten()
        audio = data.audio(local) if audio_needed else torch.zeros((len(local), 6, 13, 768), device=device)
        windows = data.audio_mask[ix][:, None].expand(-1, 6) if audio_needed else torch.zeros((len(local), 6), dtype=torch.bool, device=device)
        if family.endswith('_mert_reference') or family == 'mert_only':
            return model(audio, windows, context[ix] if family != 'mert_only' else None)
        return model(audio, windows, context[ix], data.lyrics[ix], data.low[ix], data.broad[ix], **({'return_parts': True} if parts else {}))
    return forward, context


def make_predict(model, forward, t_mean, t_scale):
    def predict(local, batch=1024):
        model.eval()
        with torch.inference_mode():
            return torch.cat([forward(local[i:i+batch]) for i in range(0, len(local), batch)]).cpu().numpy()*t_scale+t_mean
    return predict


def fit_one(name, seed, data, y, artists, buckets, out, save_content=False, epochs=60, log=print):
    family, options = parse(name)
    paired = family.startswith('pair_'); residual = family.startswith('residual_')
    device = data.device
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(family, options, data.contexts['x_metadata'].shape[1], data.contexts['x_summaries'].shape[1]).to(device)
    forward, context = make_forward(model, family, data)
    train, val = data.train, data.val
    t_mean = float(y[train].mean()); t_scale = float(y[train].std())
    target = torch.from_numpy(((y-t_mean)/t_scale).astype(np.float32)).to(device)
    buckets_t = torch.from_numpy(buckets).to(device)
    predict = make_predict(model, forward, t_mean, t_scale)

    if family == 'hitmusicnet':
        pretrain_autoencoder(model, context, torch.as_tensor(train), seed=seed, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    sampler = ArtistPairSampler(artists, np.isin(np.arange(len(y)), train)) if paired else None
    vpairs = all_artist_pairs(artists[val])
    best = -np.inf if paired else np.inf; reference = best; stale = 0; best_state = None; history = []
    started = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train(); loss_sum = 0.; seen = 0
        if paired:
            left, right = sampler.sample(len(train), rng)
            batches = list(zip(np.array_split(left, int(np.ceil(len(left)/512))), np.array_split(right, int(np.ceil(len(right)/512)))))
        else:
            order = data.chunked_order(train, rng)
            batches = [(order[i:i+512], None) for i in range(0, len(order), 512)]
        for left, right in batches:
            optimizer.zero_grad(set_to_none=True)
            if paired:
                scores = forward(np.concatenate([left, right])); l, r = scores.split(len(left))
                loss = paired_loss(l, r, target[torch.as_tensor(left, device=device)], target[torch.as_tensor(right, device=device)], family.removeprefix('pair_'))
            elif residual:
                ix = torch.as_tensor(left, device=device)
                parts = forward(left, parts=True)
                if options['loss'] == 'mse':
                    loss = nn.functional.mse_loss(parts['prediction'], target[ix])
                    if model.adversarial and options['lam'] > 0:
                        w = parts['present'].float()
                        ce = nn.functional.cross_entropy(parts['adversary_logits'], buckets_t[ix], reduction='none')
                        loss = loss + options['lam']*(ce*w).sum()/w.sum().clamp_min(1)
                else:
                    loss, _, _ = residual_fusion_loss(parts, target[ix], buckets_t[ix], options['lam'])
            else:
                ix = torch.as_tensor(left, device=device)
                loss = nn.functional.mse_loss(forward(left), target[ix])
            loss.backward(); optimizer.step()
            loss_sum += loss.item()*len(left); seen += len(left)
        p = predict(val)
        metric = (pair_metrics(y[val], p, artists[val], vpairs)['artist_macro_ranking_accuracy'] if paired
                  else float(np.abs(y[val]-np.clip(p, 0, 100)).mean()))
        if (metric > best) if paired else (metric < best):
            best = metric; best_epoch = epoch; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if (metric > reference+.0002) if paired else (metric < reference-.005):
            reference = metric; stale = 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, training_loss=loss_sum/seen, selection_metric=metric))
        if stale >= 8:
            break
    model.load_state_dict(best_state)
    preds = np.empty(len(y), np.float32)
    preds[train] = predict(train); preds[val] = predict(val)
    result = dict(run=name, family=family, seed=seed, best_epoch=best_epoch, epochs_run=epoch,
                  parameters=int(sum(p.numel() for p in model.parameters())), seconds=time.perf_counter()-started,
                  history=history, target_mean=t_mean, target_scale=t_scale)
    extras = {}
    if residual:
        model.eval()
        with torch.inference_mode():
            outs = [forward(val[i:i+1024], parts=True) for i in range(0, len(val), 1024)]
        extras['gate'] = torch.cat([o['gate'] for o in outs]).cpu().numpy()
        extras['correction'] = torch.cat([o['correction'] for o in outs]).cpu().numpy()*t_scale
        extras['present'] = torch.cat([o['present'] for o in outs]).cpu().numpy()
        if model.adversarial:
            guess = torch.cat([o['adversary_logits'].argmax(1) for o in outs]).cpu().numpy()
            pres = extras['present']
            result['adversary_accuracy'] = float((guess[pres] == buckets[val][pres]).mean())
        if save_content:
            with torch.inference_mode():
                for label, ix in (('train', train), ('val', val)):
                    extras['content_'+label] = torch.cat([forward(ix[i:i+1024], parts=True)['content'] for i in range(0, len(ix), 1024)]).cpu().numpy().astype(np.float16)
                    extras['content_present_'+label] = torch.cat([forward(ix[i:i+1024], parts=True)['present'] for i in range(0, len(ix), 1024)]).cpu().numpy()
    torch.save(dict(state_dict=best_state, **{k: v for k, v in result.items() if k != 'history'}), out/f'{safe(name)}_seed{seed}.pt')
    return model, preds, result, extras, predict


def safe(name):
    return name.replace('@', '__').replace('=', '-').replace(',', '_')


def random_split_data(bundle, seed, device):
    """Re-split development rows uniformly at random (same sizes) and refit encoders."""
    import pandas as pd
    from baseline_utils import MetadataEncoder
    from content_utils import ContentEncoder
    from encore_data import encode, load_frame
    frame = load_frame()
    dev = np.flatnonzero(frame.split.ne('test').to_numpy())
    n_train = int((frame.split == 'train').sum())
    perm = np.random.default_rng(seed).permutation(len(dev))
    new_split = np.array(['validation']*len(dev), dtype=object); new_split[perm[:n_train]] = 'train'
    frame = frame.iloc[dev].reset_index(drop=True); frame['split'] = new_split
    meta_enc = MetadataEncoder().fit(frame[frame.split.eq('train')])
    import joblib
    content_cols = joblib.load(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib').columns
    content_enc = ContentEncoder(content_cols).fit(frame[frame.split.eq('train')])
    x_meta, x_summ = encode(frame, meta_enc, content_enc)
    train = np.flatnonzero(new_split == 'train'); val = np.flatnonzero(new_split == 'validation')
    data = Data(bundle, dev, train, val, device, x_meta.astype(np.float32), x_summ.astype(np.float32))
    shared = len(set(frame.artist_id[train]) & set(frame.artist_id[val]))
    val_seen = float(frame.artist_id[val].isin(set(frame.artist_id[train])).mean())
    return data, frame.popularity.to_numpy(np.float64), frame.artist_id.to_numpy(), dict(
        shared_artists=shared, validation_tracks_with_seen_artist=val_seen)


def main(args):
    device = args.device
    if device == 'mps':
        assert torch.backends.mps.is_available()
    torch.set_num_threads(args.threads)
    out = ROOT/'runs'/args.out; out.mkdir(parents=True, exist_ok=True)
    if (out/'test_lock.json').exists():
        raise ValueError('This run is test-locked; choose a fresh --out directory for reproduction.')
    bundle = load_bundle()
    split_info = {}
    if args.split == 'artist':
        dev = np.flatnonzero(bundle['split'] != 'test')
        train = np.flatnonzero(bundle['split'][dev] == 'train'); val = np.flatnonzero(bundle['split'][dev] == 'validation')
        data = Data(bundle, dev, train, val, device)
        y = bundle['y_development'][dev].astype(np.float64); artists = bundle['artist_ids'][dev]
    else:
        data, y, artists, split_info = random_split_data(bundle, args.random_seed, device)
        train, val = data.train, data.val
    is_train = np.zeros(len(y), bool); is_train[train] = True
    buckets, edges = follower_buckets(data.contexts['x_metadata'][:, 0].cpu().numpy(), is_train)
    metrics_path = out/'metrics.jsonl'
    done = set()
    if metrics_path.exists():
        done = {(r['run'], r['seed']) for r in map(json.loads, metrics_path.read_text().splitlines())}
    pred_path = out/'predictions.npz'
    META = ('rows', 'y', 'artists', 'train', 'val', 'buckets')
    if done and not pred_path.exists():
        raise ValueError('Completed fits exist without predictions; restore the original artifacts before resuming.')
    if pred_path.exists():
        expected = dict(rows=data.rows, y=y, artists=artists, train=train, val=val, buckets=buckets)
        with np.load(pred_path, allow_pickle=True) as saved:
            for key, value in expected.items():
                if key == 'y':
                    np.testing.assert_allclose(saved[key], value, rtol=0, atol=0, equal_nan=True,
                                               err_msg='Resume data changed: '+key)
                else:
                    np.testing.assert_array_equal(saved[key], value, err_msg='Resume data changed: '+key)
    preds_all = {k: v for k, v in np.load(pred_path, allow_pickle=True).items() if k not in META} if pred_path.exists() else {}
    diag_path = out/'diagnostics.npz'
    diag_all = dict(np.load(diag_path)) if diag_path.exists() else {}
    (out/'config.json').write_text(json.dumps(dict(vars(args), follower_bucket_edges_standardized=edges.tolist(),
                                                   train_rows=len(train), validation_rows=len(val), **split_info), indent=2))
    vpairs = all_artist_pairs(artists[val])
    for name in args.runs:
        for seed in args.seeds:
            if (name, seed) in done:
                continue
            _, preds, result, extras, _ = fit_one(name, seed, data, y, artists, buckets, out,
                                                  save_content=(seed == args.seeds[0] and args.save_content))
            run_id = f'{safe(name)}_seed{seed}'
            clipped = np.clip(preds, 0, 100)
            row = dict(run=name, seed=seed, **{k: v for k, v in result.items() if k not in ('history', 'run', 'seed')})
            if parse(name)[0] != 'pair_pairwise':
                row['train'] = score(y[train], clipped[train], artists[train])
                row['validation'] = score(y[val], clipped[val], artists[val])
            row['validation_pairs'] = pair_metrics(y[val], preds[val], artists[val], vpairs)
            if 'gate' in extras:
                vb = buckets[val]
                row['gate_mean'] = float(extras['gate'].mean())
                row['gate_by_follower_bucket'] = [float(extras['gate'][vb == k].mean()) for k in range(5)]
                row['mean_abs_gated_correction'] = float(np.abs(extras['gate']*extras['correction']).mean())
            preds_all[run_id] = preds
            for k, v in extras.items():
                diag_all[f'{run_id}__{k}'] = v
            np.savez(pred_path, rows=data.rows, y=y, artists=artists, train=train, val=val, buckets=buckets, **preds_all)
            if diag_all:
                np.savez(diag_path, **diag_all)
            with metrics_path.open('a') as f:
                f.write(json.dumps(row)+'\n')
            v = row.get('validation', {})
            print(json.dumps(dict(run=name, seed=seed, val_mae=v.get('mae'), val_spearman=v.get('spearman'),
                                  pair_acc=row['validation_pairs']['ranking_accuracy'], epochs=result['epochs_run'],
                                  seconds=round(result['seconds']))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[230, 231, 232])
    p.add_argument('--split', choices=['artist', 'random'], default='artist')
    p.add_argument('--random-seed', type=int, default=230)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', default='encore_final_v1')
    p.add_argument('--save-content', action='store_true')
    main(p.parse_args())
