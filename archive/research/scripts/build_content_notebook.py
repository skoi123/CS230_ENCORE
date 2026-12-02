"""Review completed content comparisons and training-only feasibility checks."""
from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []
    def md(text): cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))
    def code(text): cells.append(nbformat.v4.new_code_cell(dedent(text).strip()))
    md('''
    # ENCORE — supplied content features and input feasibility

    Compare audio-only, lyric-only, content-only and combined MLPs with the frozen
    metadata benchmark. Then review live preview access and lyric quality. These
    are validation-selected development results, not final test results.

    Audio inputs: 13 Spotify descriptors plus 207 supplied low-level summaries.
    Lyric inputs: six supplied stylometric summaries. These are not MERT or
    sentence-transformer embeddings; no transformers were run in this experiment.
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
    run = ROOT / 'runs/content_baselines_v1'
    feasibility = ROOT / 'reports/content_feasibility'
    figures = ROOT / 'reports/figures'
    config = json.loads((run / 'experiment_config.json').read_text())
    for name, expected in json.loads((run / 'artifact_hashes.json').read_text()).items():
        assert sha256(run / name) == expected, name
    assert sha256(ROOT / 'data/processed/split_manifest.csv') == config['manifest_sha256']
    scores = pd.read_csv(run / 'validation_metrics.csv')
    predictions = pd.read_csv(run / 'validation_predictions.csv')
    manifest = pd.read_csv(ROOT / 'data/processed/split_manifest.csv')
    assert set(predictions.track_id) == set(manifest.loc[manifest.split.eq('validation'), 'track_id'])
    assert predictions.track_id.is_unique
    for row in scores.to_dict(orient='records'):
        actual = metrics(predictions.popularity.to_numpy(), predictions[row['model']].to_numpy(), predictions.artist_id.to_numpy())
        for metric in ['mae', 'rmse', 'spearman', 'artist_macro_mae']:
            np.testing.assert_allclose(row[metric], actual[metric], atol=1e-10)
    print('All artifact hashes, validation IDs and saved metrics verified.')
    ''')
    md('''
    ## Matched comparison

    All models train on the same 53,626 training tracks and are evaluated on the
    same 11,316 tracks from 5,036 validation artists. Metadata preprocessing is
    reused from the earlier run. Content values use a fixed signed-log transform,
    training-only median imputation/scaling, and z-scores clipped to [-10,10].

    Three preset MLP configurations per family use the same optimizer, standardized
    MSE loss, maximum epochs and validation-MAE stopping procedure as the metadata
    MLP. Availability flags let models handle missing feature rows. The
    metadata-plus-availability control contains no audio/lyric values, so improvement
    over it is evidence beyond simply observing missingness.

    Input dimension and parameter count differ when adding features; this is a
    straightforward concatenation baseline, not a fully capacity-matched architecture
    study. Configurations and checkpoints are selected on validation, so comparisons
    are exploratory. The final test split remains unused.
    ''')
    code('''
    display(scores[['model', 'mae', 'rmse', 'spearman', 'artist_macro_mae', 'train_mae']].round(4))
    seeds = pd.read_csv(run / 'seed_metrics.csv')
    display(seeds.pivot(index='model', columns='seed', values='mae').round(4))
    display(pd.read_csv(run / 'validation_subset_metrics.csv').round(4))
    bootstrap = json.loads((run / 'paired_validation_bootstrap.json').read_text())
    intervals = pd.DataFrame([{'comparison': name, 'MAE_improvement': x['delta_mae'],
        'CI_low': x['delta_mae_95pct'][0], 'CI_high': x['delta_mae_95pct'][1],
        'artist_macro_improvement': x['delta_artist_macro_mae']}
        for name, x in bootstrap.items()])
    display(intervals.round(4))
    print('Positive improvements favor the combined model. Artist-bootstrap intervals are not adjusted for validation selection or training randomness.')
    ''')
    code('''
    labels = {'metadata_ridge': 'Metadata ridge', 'metadata_tree': 'Metadata tree',
        'metadata_mlp': 'Metadata MLP', 'audio_only': 'Audio only', 'lyrics_only': 'Lyric statistics only',
        'content_only': 'Audio + lyric statistics', 'metadata_availability': 'Metadata + availability',
        'metadata_audio': 'Metadata + audio', 'metadata_content': 'Metadata + audio + lyrics'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    colors = ['#A2A8AE' if m.startswith('metadata_') and m not in ['metadata_audio', 'metadata_content'] else '#2878A5' for m in scores.model]
    colors[-1] = '#21856B'
    bars = ax[0].barh([labels[m] for m in scores.model], scores.mae, color=colors)
    ax[0].bar_label(bars, fmt='%.2f', padding=3)
    ax[0].invert_yaxis()
    ax[0].set(title='Same validation artists and tracks', xlabel='MAE (popularity points)', xlim=(0, 13))
    for model, color in [('metadata_availability', '#A2A8AE'), ('metadata_audio', '#2878A5'), ('metadata_content', '#21856B')]:
        rows = seeds[seeds.model.eq(model)].sort_values('seed')
        ax[1].plot(rows.seed, rows.mae, marker='o', label=labels[model], color=color)
    base_seeds = pd.read_csv(ROOT / 'runs/metadata_baselines_v1/mlp_seed_metrics.csv')
    ax[1].plot(base_seeds.seed, base_seeds.mae, marker='o', linestyle='--', label='Metadata MLP', color='#D97632')
    ax[1].set(title='Selected metadata/content models across seeds', xlabel='Training seed', ylabel='Validation MAE', xticks=[230, 231, 232], ylim=(8.35, 9.15))
    ax[1].legend(frameon=False, loc='upper right')
    fig.suptitle('ENCORE first content experiment — supplied features', fontsize=16, fontweight='bold')
    path = figures / 'content_baseline_validation.png'
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    display(Image(filename=str(path)))
    ''')
    md('''
    ## Interpretation of the initial feature experiment

    The combined primary model improves MAE from 8.833 to 8.424 (0.408 points,
    approximately 4.6%). It also improves over metadata plus availability flags
    (8.736), so missingness alone does not explain the entire observed gain.

    Audio plus metadata reaches 8.455. Adding lyric statistics and the lyric
    availability flag yields only another 0.031 points, with an exploratory interval
    spanning zero. This comparison does not isolate lyric values from lyric
    availability, and it provides no firm evidence of incremental lyric benefit.
    It also does not test semantic lyric representations.

    Evaluating the same fitted models on the 8,857 validation tracks with both audio
    and lyric summary rows reduces the change in population: metadata MAE is 8.717,
    combined MAE is 8.493. These are subset evaluations, not models retrained on a
    complete-case population. Coverage and sample selection matter.
    ''')
    md('''
    ## Preview availability and lyric quality

    The preview sample contains four tracks per popularity/follower stratum, at
    most one per training artist. All 60 original URLs returned HTTP 200 and decoded
    to roughly 30-second, 44.1 kHz audio in this initial audit. This supports a MERT
    extraction pilot, not guaranteed access to every track. Audio is cached only
    for this small sample.

    Language detection on 150 longer training texts suggests a multilingual corpus.
    Its labels and scores are heuristics, and the balanced sample is not an unbiased
    estimate of language prevalence. No language filtering was performed.
    ''')
    code('''
    feasibility_summary = json.loads((feasibility / 'summary.json').read_text())
    print('Preview sample:', feasibility_summary['preview_decoded'], '/', feasibility_summary['preview_sample_size'], 'decoded')
    display(pd.DataFrame({'estimated_language': list(feasibility_summary['sample_estimated_language_counts']),
        'sample_tracks': list(feasibility_summary['sample_estimated_language_counts'].values())}))
    display(pd.Series(feasibility_summary['training_lyric_quality_flags'], name='training_tracks_flagged').to_frame())
    repetition_summary = json.loads((feasibility / 'lyric_repetition_summary.json').read_text())
    display(pd.Series({k:v for k,v in repetition_summary.items() if isinstance(v, int)}, name='count').to_frame())
    ''')
    md('''
    ## Repeated lyric text: review and sensitivity analysis

    Exact normalized lyric text is shared between training and validation for 4,858
    validation tracks. Covers and alternate versions can legitimately share lyrics,
    so this is not proof of identical recordings or target leakage. However, manual
    title inspection also found theme/song text attached to many spoken-word chapter
    titles. These are lyric-to-track alignment review candidates.

    The following is a post hoc sensitivity evaluation of the same already-fitted
    models, excluding validation IDs whose normalized text also appears in training.
    It does not create a new training population or repair incorrect lyrics. No
    test labels or test text were used in this audit. A future semantic-embedding
    experiment should explicitly address repeated text and alignment quality.
    ''')
    code('''
    groups = pd.read_csv(feasibility / 'repeated_lyric_groups.csv')
    shared_groups = set(groups.loc[groups.shared_between_train_and_validation, 'lyric_group_sha256'])
    tracks = pd.read_csv(feasibility / 'repeated_lyric_tracks.csv')
    shared_ids = set(tracks.loc[tracks.split.eq('validation') & tracks.lyric_group_sha256.isin(shared_groups), 'track_id'])
    rows = []
    for scope, mask in [('text_also_in_training', predictions.track_id.isin(shared_ids)),
                        ('other_validation_tracks_including_missing_text', ~predictions.track_id.isin(shared_ids))]:
        for name in ['metadata_mlp', 'metadata_audio', 'metadata_content']:
            rows.append({'scope': scope, 'model': name, **metrics(predictions.loc[mask, 'popularity'].to_numpy(),
                predictions.loc[mask, name].to_numpy(), predictions.loc[mask, 'artist_id'].to_numpy())})
    sensitivity = pd.DataFrame(rows)
    display(sensitivity.round(4))
    sensitivity.to_csv(ROOT / 'reports/content_shared_lyric_sensitivity.csv', index=False)
    ''')
    md('''
    ## Next work

    1. Review flagged lyric alignment cases and define a reproducible scope/cleaning
       rule before generating embeddings at scale. Retain multilingual support or
       use a documented, verified English-only subset.
    2. Benchmark MERT on cached preview samples, resampling to the encoder's required
       rate, before committing to full extraction and estimating compute/storage.
    3. Cache semantic lyric/audio representations, then compare concatenation with
       trainable pooling/fusion using the same validation protocol and appropriate
       repeated-text sensitivity checks.

    No MERT or lyric transformer embeddings have been generated yet. Test evaluation
    remains reserved for the final locked models. AI assistance: Codex assisted with
    code, training, checks and exploratory summaries; the team owns interpretation.
    ''')
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    })
    path = ROOT / 'notebooks/03_content_baselines_and_feasibility.ipynb'
    nbformat.write(notebook, path)
    NotebookClient(notebook, timeout=300, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f'Executed and saved {path}')


if __name__ == '__main__':
    main()
