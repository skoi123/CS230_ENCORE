"""Build an executed notebook from completed metadata-baseline artifacts."""
from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []

    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))

    def code(text):
        cells.append(nbformat.v4.new_code_cell(dedent(text).strip()))

    md('''
    # ENCORE — metadata baselines

    This notebook reviews completed training runs. It does not retrain models or
    access test labels. All models predict recorded Spotify popularity on a 0–100
    scale. Validation artists are absent from training.

    Inputs: log followers, release year and genre indicators. Artist popularity,
    identifiers, artist names and playlist identity are excluded from predictors.
    These experiments establish the metadata comparator; audio and lyrics have
    not yet been tested for incremental prediction.
    ''')
    code('''
    import json
    import sys
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from IPython.display import display, Image

    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'ENCORE_PLAN.md').exists())
    sys.path.insert(0, str(ROOT / 'scripts'))
    from prepare_data import sha256
    from baseline_utils import metrics
    run = ROOT / 'runs' / 'metadata_baselines_v1'
    figures = ROOT / 'reports' / 'figures'
    figures.mkdir(exist_ok=True)
    config = json.loads((run / 'experiment_config.json').read_text())
    selected = json.loads((run / 'selected_configs.json').read_text())
    hashes = json.loads((run / 'artifact_hashes.json').read_text())
    for name, expected in hashes.items():
        assert sha256(run / name) == expected, f'Artifact changed: {name}'
    assert sha256(ROOT / 'data/processed/split_manifest.csv') == config['manifest_sha256']
    scores = pd.read_csv(run / 'validation_metrics.csv')
    predictions = pd.read_csv(run / 'validation_predictions.csv')
    manifest = pd.read_csv(ROOT / 'data/processed/split_manifest.csv')
    validation_ids = set(manifest.loc[manifest.split.eq('validation'), 'track_id'])
    training_ids = pd.read_csv(run / 'training_ids.csv')
    assert set(training_ids.track_id) == set(manifest.loc[manifest.split.eq('train'), 'track_id'])
    assert set(predictions.track_id) == validation_ids
    assert predictions.track_id.is_unique
    assert not set(training_ids.artist_id) & set(predictions.artist_id)
    for row in scores.to_dict(orient='records'):
        actual = metrics(predictions.popularity.to_numpy(), predictions[row['model']].to_numpy(), predictions.artist_id.to_numpy())
        for metric in ['mae', 'rmse', 'spearman', 'artist_macro_mae']:
            np.testing.assert_allclose(actual[metric], row[metric], atol=1e-10, equal_nan=True)
    print('Artifact hashes, split membership, artist separation and saved metrics verified.')
    ''')
    md('''
    ## Training and selection

    Training: 53,626 tracks from 23,517 artists. Validation: 11,316 tracks from
    5,036 artists. All comparisons use identical validation tracks.

    Median imputation and numeric standardization are fitted on training rows.
    Genres appearing for at least five distinct training artists enter a multi-hot
    vocabulary; rare/unseen and empty-genre flags remain available. This yields
    1,374 features, including 1,368 genre indicators. Validation does not fit the vocabulary.

    Each learned model family gets three preset configurations. Selection minimizes
    validation track MAE. The MLP also uses validation early stopping (maximum 60
    epochs, patience 8). The chosen configuration is repeated at seeds 231/232;
    seed 230 remains the primary model. Predictions are clipped to [0,100] for
    every method. Hyperparameters, versions, hashes and seeds are saved with the run.
    ''')
    code('''
    display(scores[['model', 'mae', 'rmse', 'spearman', 'artist_macro_mae', 'train_mae']].round(3))
    display(pd.read_csv(run / 'tuning_results.csv').round(4))
    seeds = pd.read_csv(run / 'mlp_seed_metrics.csv')
    display(seeds.round(4))
    print(f'MLP validation MAE across seeds: {seeds.mae.mean():.4f} ± {seeds.mae.std(ddof=1):.4f} (sample SD, n=3).')
    print('Constant predictions have undefined Spearman correlation; their table entries are missing, not zero.')
    display(pd.DataFrame([{'model': name, 'selected_settings': json.dumps(settings)} for name, settings in selected.items()]))
    ''')
    md('''
    ## Validation errors

    The MLP is the strongest metadata model on aggregate validation MAE in this
    preset search. A difference between two metadata models does not answer the
    content research question. All results are development results, conditional
    on this cohort and its contemporaneous metadata.
    ''')
    code('''
    names = {'training_median': 'Median', 'training_mean': 'Mean', 'metadata_ridge': 'Ridge', 'metadata_tree': 'Boosted tree', 'metadata_mlp': 'MLP'}
    colors = ['#A2A8AE', '#A2A8AE', '#4989B5', '#2878A5', '#21856B']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    bars = ax[0, 0].bar([names[m] for m in scores.model], scores.mae, color=colors)
    ax[0, 0].bar_label(bars, fmt='%.2f', padding=3)
    ax[0, 0].set(title='Same held-out artists for every model', ylabel='Validation MAE (popularity points)', ylim=(0, 15))
    hb = ax[0, 1].hexbin(predictions.popularity, predictions.metadata_mlp, gridsize=40, bins='log', mincnt=1, cmap='Blues')
    ax[0, 1].plot([0, 100], [0, 100], '--', color='#D97632', linewidth=1)
    ax[0, 1].set(title='Metadata MLP predictions', xlabel='Recorded popularity', ylabel='Predicted popularity', xlim=(0, 100), ylim=(0, 100))
    fig.colorbar(hb, ax=ax[0, 1], label='Tracks (log color scale)')
    diagnostics = predictions[['popularity', 'metadata_mlp']].copy()
    diagnostics['error'] = diagnostics.popularity - diagnostics.metadata_mlp
    diagnostics['label_bin'] = pd.cut(diagnostics.popularity, bins=np.arange(0, 101, 10), include_lowest=True)
    errors = diagnostics.groupby('label_bin', observed=True).agg(mean_error=('error', 'mean'), tracks=('error', 'size'))
    ax[1, 0].bar(np.arange(len(errors)), errors.mean_error, color='#2878A5')
    ax[1, 0].axhline(0, color='black', linewidth=0.7)
    ax[1, 0].set_xticks(np.arange(len(errors)), [f'{i*10}–{(i+1)*10}' for i in range(len(errors))], rotation=40)
    ax[1, 0].set(title='MLP signed error by recorded popularity', xlabel='Recorded popularity bin', ylabel='Mean actual − predicted')
    follower = pd.read_csv(run / 'validation_follower_bins.csv')
    for model, color in [('metadata_ridge', '#4989B5'), ('metadata_tree', '#2878A5'), ('metadata_mlp', '#21856B')]:
        rows = follower[follower.model.eq(model)].sort_values('follower_bin')
        ax[1, 1].plot(np.arange(1, 6), rows.mae, marker='o', label=names[model], color=color)
    ax[1, 1].set(title='Error by follower level', xlabel='Follower bin (low → high; training cutoffs)', ylabel='Validation MAE', xticks=np.arange(1, 6))
    ax[1, 1].legend(frameon=False)
    fig.suptitle('ENCORE metadata baselines — validation artists only', fontsize=16, fontweight='bold')
    path = figures / 'metadata_baseline_validation.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    display(Image(filename=str(path)))
    display(errors)
    ''')
    md('''
    ## Learning curves and seed variability

    Train and validation losses have different scales below: the training objective
    is MSE on standardized labels; validation uses MAE in original popularity points.
    The lowest actual validation MAE checkpoint is restored. Later epochs are not
    substituted for that checkpoint.
    ''')
    code('''
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for i in range(3):
        curve = pd.read_csv(run / f'mlp_config_{i}_seed_230_learning_curve.csv')
        ax[0].plot(curve.epoch, curve.validation_mae, marker='.', label=f'Config {i}')
    ax[0].set(title='Preset MLP configurations, seed 230', xlabel='Epoch', ylabel='Validation MAE')
    ax[0].legend(frameon=False)
    best_index = selected['metadata_mlp']['config_index']
    curve = pd.read_csv(run / f'mlp_config_{best_index}_seed_230_learning_curve.csv')
    ax[1].plot(curve.epoch, curve.training_mse_standardized, color='#2878A5')
    ax[1].axvline(selected['metadata_mlp']['best_epoch'], color='#D97632', linestyle='--', label='Restored checkpoint')
    ax[1].set(title='Selected MLP training objective', xlabel='Epoch', ylabel='Training MSE (standardized target)')
    ax[1].legend(frameon=False)
    path = figures / 'metadata_mlp_learning_curves.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    display(Image(filename=str(path)))
    ''')
    md('''
    ## Paired uncertainty

    Bootstrap 5,036 validation artists with replacement for 2,000 replicates,
    preserving all of each artist's tracks and paired model predictions. Positive
    differences favor the named candidate. These are exploratory validation intervals:
    the same validation set selected configurations/checkpoints, and intervals do
    not account for that selection or training randomness. They are not final test claims.
    ''')
    code('''
    bootstrap = json.loads((run / 'paired_validation_bootstrap.json').read_text())
    display(pd.DataFrame([{'comparison': name, 'MAE_improvement': values['delta_mae'],
        'CI_low': values['delta_mae_95pct'][0], 'CI_high': values['delta_mae_95pct'][1],
        'artist_macro_improvement': values['delta_artist_macro_mae']}
        for name, values in bootstrap.items()]).round(4))
    ''')
    md('''
    ## What to test next

    Compare content-only and content-plus-metadata models, starting with precomputed
    audio and available lyric summaries. Match validation rows and training budgets;
    preserve this metadata MLP and tree as comparators. A content effect is still
    unknown. MERT and semantic lyric representations remain later experiments.

    The current cohort includes all languages and unverified preview URLs. Live audio,
    lyric language/quality, unknown recording duplicates, and the scope of spoken-word
    or ambient recordings remain unresolved. Followers may reflect a song's success
    because their timestamp is contemporaneous; these are observational predictions.

    AI assistance record: Codex assisted with code, tests, model training, artifact
    verification and exploratory summaries. Team members should review methods,
    interpret the results and write their own conclusions.
    ''')
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    })
    path = ROOT / 'notebooks' / '02_metadata_baselines.ipynb'
    nbformat.write(notebook, path)
    NotebookClient(notebook, timeout=300, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f'Executed and saved {path}')


if __name__ == '__main__':
    main()
