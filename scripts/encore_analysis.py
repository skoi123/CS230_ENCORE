"""Tables and figures for the final report from runs/encore_final_v1 (+ random split).

Everything here is computed from saved predictions/diagnostics; nothing is refitted
except the post-hoc linear follower probe on frozen content vectors.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from baseline_utils import paired_artist_bootstrap  # noqa: E402
from encore_train import safe  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
LABELS = {
    'metadata_reference': 'Metadata MLP', 'summaries_reference': 'Metadata + supplied stats MLP',
    'hitmusicnet': 'HitMusicNet-style (AE + MLP)', 'mert_only': 'MERT only',
    'metadata_mert_reference': 'Metadata + MERT', 'summaries_mert_reference': 'Metadata + stats + MERT',
    'metadata_lyrics': 'Metadata + lyrics', 'metadata_multimodal_concat': 'Metadata + MERT + lyrics (concat)',
    'metadata_multimodal_gated': 'Metadata + MERT + lyrics (softmax gate)',
    'summaries_multimodal_concat': 'Metadata + stats + MERT + lyrics (concat)',
}


def label(run):
    if run in LABELS:
        return LABELS[run]
    family, _, opts = run.partition('@')
    if family.startswith('residual_'):
        base = 'Residual fusion' + (' [stats ctx]' if '_summaries' in family else '')
        tags = {'full': '', 'noadv': ', no adversary', 'nogate': ', no gate'}[family.split('_')[-1]]
        if '_audio_' in family:
            tags += ', audio only'
        return base + tags + (' (' + opts.replace('lam=', '$\\lambda$=') + ')' if opts else '')
    return run


def load_runs(folder):
    rows = [json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
    flat = []
    for r in rows:
        v = r.get('validation') or {}
        flat.append(dict(run=r['run'], seed=r['seed'], mae=v.get('mae'), rmse=v.get('rmse'), spearman=v.get('spearman'),
                         artist_macro_mae=v.get('artist_macro_mae'), train_mae=(r.get('train') or {}).get('mae'),
                         pair_acc=r['validation_pairs']['ranking_accuracy'],
                         pair_macro=r['validation_pairs']['artist_macro_ranking_accuracy'],
                         gate_mean=r.get('gate_mean'), gate_by_bucket=r.get('gate_by_follower_bucket'),
                         adversary_acc=r.get('adversary_accuracy'), epochs=r['epochs_run'], params=r['parameters'],
                         seconds=r['seconds']))
    return pd.DataFrame(flat)


def summary_table(df):
    agg = df.groupby('run', sort=False).agg(
        seeds=('seed', 'size'), mae=('mae', 'mean'), mae_sd=('mae', 'std'), rmse=('rmse', 'mean'),
        spearman=('spearman', 'mean'), artist_macro_mae=('artist_macro_mae', 'mean'), train_mae=('train_mae', 'mean'),
        pair_acc=('pair_acc', 'mean'), params=('params', 'first'))
    agg['label'] = [label(r) for r in agg.index]
    return agg


def bootstraps(folder, df, comparisons, seed):
    pred = np.load(folder/'predictions.npz')
    y, artists, val = pred['y'], pred['artists'], pred['val']
    out = {}
    for reference, candidate in comparisons:
        a, b = f'{safe(reference)}_seed{seed}', f'{safe(candidate)}_seed{seed}'
        if a in pred and b in pred:
            out[f'{candidate} vs {reference}'] = paired_artist_bootstrap(
                y[val], np.clip(pred[a][val], 0, 100), np.clip(pred[b][val], 0, 100), artists[val])
    return out


def quintile_mae(folder, runs, seeds):
    pred = np.load(folder/'predictions.npz')
    y, val, buckets = pred['y'], pred['val'], pred['buckets']
    table = {}
    for run in runs:
        keys = [f'{safe(run)}_seed{s}' for s in seeds if f'{safe(run)}_seed{s}' in pred]
        if not keys:
            continue
        errs = np.mean([np.abs(y[val]-np.clip(pred[k][val], 0, 100)) for k in keys], axis=0)
        table[run] = [float(errs[buckets[val] == q].mean()) for q in range(5)]
    counts = [int((buckets[val] == q).sum()) for q in range(5)]
    return table, counts


def probe(folder, runs, seed):
    """Fresh multinomial logistic probe: follower quintile from frozen content h."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    diag = np.load(folder/'diagnostics.npz'); pred = np.load(folder/'predictions.npz')
    buckets, train, val = pred['buckets'], pred['train'], pred['val']
    results = {}
    for run in runs:
        key = f'{safe(run)}_seed{seed}'
        if f'{key}__content_train' not in diag:
            continue
        xt, pt = diag[f'{key}__content_train'].astype(np.float32), diag[f'{key}__content_present_train']
        xv, pv = diag[f'{key}__content_val'].astype(np.float32), diag[f'{key}__content_present_val']
        scaler = StandardScaler().fit(xt[pt])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(xt[pt]), buckets[train][pt])
        acc = float((clf.predict(scaler.transform(xv[pv])) == buckets[val][pv]).mean())
        majority = float(np.bincount(buckets[val][pv], minlength=5).max()/pv.sum())
        results[run] = dict(probe_accuracy=acc, majority_rate=majority, validation_songs=int(pv.sum()))
    return results


def fig_tsne(folder, runs, seed, path):
    from sklearn.manifold import TSNE
    diag = np.load(folder/'diagnostics.npz'); pred = np.load(folder/'predictions.npz')
    buckets = pred['buckets'][pred['val']]
    runs = [r for r in runs if f'{safe(r)}_seed{seed}__content_val' in diag]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2*len(runs), 3))
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(230)
    for ax, run in zip(axes, runs):
        key = f'{safe(run)}_seed{seed}'
        x = diag[f'{key}__content_val'].astype(np.float32); present = diag[f'{key}__content_present_val']
        idx = rng.choice(np.flatnonzero(present), size=min(3000, present.sum()), replace=False)
        emb = TSNE(n_components=2, init='pca', perplexity=30, random_state=230).fit_transform(x[idx])
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=buckets[idx], cmap='viridis', s=2, alpha=.6)
        ax.set_title(label(run), fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axes, label='Follower quintile (0 = fewest)', shrink=.8)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def fig_quintiles(table, counts, path):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for run, values in table.items():
        ax.plot(range(5), values, marker='o', label=label(run))
    ax.set_xticks(range(5)); ax.set_xticklabels([f'Q{q+1}\n(n={c})' for q, c in enumerate(counts)])
    ax.set_xlabel('Artist follower quintile (training edges)'); ax.set_ylabel('Validation MAE')
    ax.legend(fontsize=8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def fig_gates(df, runs, path):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for run in runs:
        part = df[df.run.eq(run) & df.gate_by_bucket.notna()]
        if len(part):
            values = np.mean(np.stack(part.gate_by_bucket.to_list()), axis=0)
            ax.plot(range(1, 6), values, marker='o', label=label(run))
    ax.set_xlabel('Artist follower quintile'); ax.set_ylabel('Mean gate g(m)')
    ax.set_xticks(range(1, 6))
    ax.legend(fontsize=8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def fig_pred_actual(folder, run, seed, path):
    pred = np.load(folder/'predictions.npz')
    key = f'{safe(run)}_seed{seed}'
    if key not in pred:
        return
    y, val = pred['y'][pred['val']], np.clip(pred[key][pred['val']], 0, 100)
    fig, ax = plt.subplots(figsize=(3.2, 3))
    ax.hexbin(y, val, gridsize=40, cmap='Blues', mincnt=1, bins='log')
    ax.plot([0, 100], [0, 100], 'k--', lw=.8)
    ax.set_xlabel('Observed popularity'); ax.set_ylabel('Predicted popularity'); ax.set_title(label(run), fontsize=8)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def fig_learning_curve(path):
    size = pd.read_csv(ROOT/'configs/learning_curve.csv')
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for family, name in (('metadata', 'Metadata MLP'), ('combined_mert', 'Metadata + stats + MERT')):
        part = size[size.family.eq(family)].sort_values('n_training_tracks')
        ax.errorbar(part.n_training_tracks, part.mae_mean, yerr=part.mae_sd, marker='o', capsize=2, label=name)
    ax.set_xlabel('Training tracks (artist-grouped subsets)'); ax.set_ylabel('Validation MAE'); ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def main(args):
    folder = ROOT/'runs'/args.out
    destination = args.output_dir
    figs = destination/'figures'; figs.mkdir(parents=True, exist_ok=True)
    df = load_runs(folder)
    table = summary_table(df)
    seed = int(df.seed.min())
    residual_runs = [r for r in table.index if r.startswith('residual_')]
    best_residual = table.loc[residual_runs, 'mae'].idxmin() if residual_runs else None
    comparisons = [('metadata_reference', r) for r in table.index if r != 'metadata_reference']
    comparisons += [('summaries_reference', r) for r in table.index if r.startswith(('summaries_', 'residual_summaries')) and r != 'summaries_reference']
    if best_residual:
        comparisons += [(c, best_residual) for c in ('summaries_multimodal_concat', 'metadata_multimodal_concat', 'summaries_mert_reference') if c in table.index]
    report = dict(summary=json.loads(table.reset_index().to_json(orient='records')),
                  bootstrap=bootstraps(folder, df, comparisons, seed), best_residual=best_residual)
    key_runs = [r for r in ['metadata_reference', 'summaries_reference', 'summaries_mert_reference', 'summaries_multimodal_concat', best_residual] if r in table.index]
    report['quintile_mae'], report['quintile_counts'] = quintile_mae(folder, key_runs, sorted(df.seed.unique()))
    report['probe'] = probe(folder, residual_runs, seed)
    report['gates'] = {r: np.mean(np.stack(df[df.run.eq(r) & df.gate_by_bucket.notna()].gate_by_bucket.to_list()), 0).tolist()
                       for r in residual_runs if df[df.run.eq(r)].gate_by_bucket.notna().any()}
    report['adversary_accuracy'] = df.groupby('run').adversary_acc.mean().dropna().to_dict()
    fig_quintiles(report['quintile_mae'], report['quintile_counts'], figs/'quintile_mae.pdf')
    gated = [r for r in residual_runs if 'nogate' not in r][:4]
    fig_gates(df, gated, figs/'gates.pdf')
    tsne_runs = [r for r in residual_runs if r.split('@')[0].endswith('noadv')][:1] + \
                [r for r in residual_runs if r.split('@')[0].endswith('full') and 'lam=1' in r][:1]
    if not args.skip_tsne:
        fig_tsne(folder, tsne_runs, seed, figs/'tsne.pdf')
    if best_residual:
        fig_pred_actual(folder, best_residual, seed, figs/'pred_vs_actual.pdf')
    fig_learning_curve(figs/'learning_curve.pdf')
    random = ROOT/'runs'/args.random_out
    if (random/'metrics.jsonl').exists():
        rt = summary_table(load_runs(random))
        report['leakage_gap'] = {r: dict(artist_split_mae=float(table.loc[r, 'mae']), random_split_mae=float(rt.loc[r, 'mae']),
                                         gap=float(table.loc[r, 'mae']-rt.loc[r, 'mae']))
                                 for r in rt.index if r in table.index}
        report['random_split_config'] = json.loads((random/'config.json').read_text())
    if (folder/'test_metrics.json').exists():
        report['test'] = json.loads((folder/'test_metrics.json').read_text())
    (destination/'analysis.json').write_text(json.dumps(report, indent=2, default=float)+'\n')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(table.drop(columns=['label']).round(3))
    print(json.dumps({k: report[k] for k in ('best_residual', 'probe', 'adversary_accuracy')}, indent=1, default=float))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='encore_final_v1')
    p.add_argument('--random-out', default='encore_random_v1')
    p.add_argument('--skip-tsne', action='store_true')
    p.add_argument('--output-dir', type=Path, default=ROOT/'final_report',
                   help='Destination for analysis JSON and figures; use a fresh folder for reproduction')
    main(p.parse_args())
