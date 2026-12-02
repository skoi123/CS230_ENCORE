"""Create and execute the initial ENCORE exploration notebook.

Run after prepare_data.py: python scripts/build_eda_notebook.py
Plots and target summaries use training data; validation is used only for
coverage counts. No test labels are summarized or plotted.
"""
import json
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
    # ENCORE — initial data preparation and exploration

    **Purpose:** inspect the first single-artist cohort, document cleaning and
    recording decisions, and verify a reproducible artist-disjoint split.
    This is a working analysis notebook, not a model-results report.

    Research question: Do audio and lyrics improve recorded Spotify popularity
    prediction beyond observed artist metadata, including for held-out artists?

    Run `python scripts/prepare_data.py` from the project folder first, then run
    this notebook top to bottom. `scripts/build_eda_notebook.py` recreates and
    executes it; edit the builder if you want notebook changes to survive regeneration.
    Raw files are not modified. This notebook performs no model fitting.
    ''')
    code('''
    from pathlib import Path
    import json
    import sys
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from IPython.display import display, Image, Markdown

    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'ENCORE_PLAN.md').exists())
    sys.path.insert(0, str(ROOT / 'scripts'))
    from prepare_data import split_checks, sha256
    processed = ROOT / 'data' / 'processed'
    figures = ROOT / 'reports' / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / 'reports' / 'preparation_audit.json').read_text())
    metadata = json.loads((processed / 'preparation_metadata.json').read_text())
    manifest = pd.read_csv(processed / 'split_manifest.csv')
    assert sha256(processed / 'split_manifest.csv') == metadata['manifest_sha256']
    assert sha256(processed / 'single_artist_tracks.csv.gz') == metadata['processed_table_sha256']

    # Load only fields needed for EDA, and retain development rows immediately.
    eda_columns = ['track_id', 'artist_id', 'album_id', 'split', 'popularity',
        'followers', 'log1p_followers', 'release_year', 'duration_ms',
        'lyrics_status', 'has_lyric_text', 'has_lyric_features', 'has_audio_features',
        'has_spotify_descriptors', 'has_preview_url', 'lyric_words', 'genres_missing']
    parts = []
    for chunk in pd.read_csv(processed / 'single_artist_tracks.csv.gz', usecols=eda_columns, chunksize=10000):
        parts.append(chunk.loc[chunk.split.ne('test')].copy())
    development = pd.concat(parts, ignore_index=True)
    del chunk, parts
    train = development.loc[development.split.eq('train')].copy()
    validation = development.loc[development.split.eq('validation')].copy()
    assert development.split.isin(['train', 'validation']).all()
    print('All target distributions and relationships below use training rows only.')
    ''')
    md('''
    ## Cohort accounting and splitting

    The initial cohort includes all languages and all single-artist tracks that
    survive the operational duplicate rule. Missing lyrics do not cause track exclusion.
    No pretrained encoder has been run.

    Duplicate rule: same artist, same nonempty preview asset, normalized title,
    and exact duration. Keep the smallest track ID; neither popularity nor content
    availability decides which release is retained. Separate Spotify releases can
    carry different labels, so this is a documented modeling choice. Matching metadata
    does not prove full-recording identity; audio fingerprinting remains outstanding.

    Every shared preview asset also connects its credited artists into one split
    component, including ambiguous matches retained as separate rows. This prevents
    known shared preview audio from crossing partitions without assuming all such
    tracks are identical. Repeated titles alone are not deleted.
    ''')
    code('''
    flow = pd.DataFrame([
        ['Raw tracks', audit['raw_tracks']],
        ['Excluded: collaborations', audit['collaborations_excluded']],
        ['Single-artist before deduplication', audit['single_artist_before_deduplication']],
        ['Excluded: operational duplicate releases', audit['duplicate_releases_removed_by_operational_rule']],
        ['Retained tracks', audit['retained_tracks']],
        ['Retained artists', audit['retained_artists']],
        ['Independent split components', audit['independent_split_components']],
    ], columns=['stage', 'count'])
    display(flow)
    display(pd.DataFrame(audit['split_counts']).round(4))
    display(pd.Series(split_checks(manifest), name='overlap_violations').to_frame())
    display(pd.Series({
        'shared_preview_groups_before_deduplication': audit['shared_preview_groups_before_deduplication'],
        'cross_artist_shared_preview_groups': audit['cross_artist_shared_preview_groups'],
        'retained_tracks_with_shared_preview': audit['retained_tracks_with_shared_preview'],
    }, name='count').to_frame())
    ''')
    md('''
    ## Missing content and quality flags

    Raw `-99` lyrics and blank values are masked. Exact instrumental markers are
    preserved as a status and masked for lyric-text models; this does not establish
    whether the audio is instrumental. Ordinary short lyrics remain available and
    are flagged separately. Precomputed lyric `-1` values become missing values.
    Missing-value masks are separate from raw feature values.

    Availability below means text present or a finite feature row, not verified
    lyric quality or an accessible audio download. Audio summaries and lyric
    summary statistics are different representations from MERT and sentence embeddings.
    ''')
    code('''
    availability = ['has_lyric_text', 'has_lyric_features', 'has_audio_features',
                    'has_spotify_descriptors', 'has_preview_url']
    coverage = development.groupby('split')[availability].agg(['sum', 'mean']).reindex(['train', 'validation'])
    display(coverage.round(4))
    display(pd.crosstab(development.lyrics_status, development.split))
    quality = pd.Series(audit['quality_flags'], name='retained_cohort_count').to_frame()
    display(quality)
    ''')
    md('''
    ## Training-set distributions

    Followers are contemporaneous reputation proxies. Their association with
    popularity is descriptive and does not establish a pre-release predictor or a
    causal effect. Release year is used because the collection timestamp is unknown.
    Counts per artist reveal unequal weighting in track-level metrics.
    ''')
    code('''
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.titleweight': 'bold'})
    blue, orange = '#2878A5', '#D97632'
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes[0, 0].hist(train.popularity, bins=np.arange(0, 105, 5), color=blue, edgecolor='white')
    axes[0, 0].set(title='Recorded popularity', xlabel='Spotify popularity (0–100)', ylabel='Tracks')
    axes[0, 1].hist(train.log1p_followers, bins=35, color=blue, edgecolor='white')
    axes[0, 1].set(title='Observed artist followers', xlabel='ln(1 + followers)', ylabel='Tracks')
    years = train.release_year.dropna()
    axes[0, 2].hist(years, bins=np.arange(int(years.min()), int(years.max()) + 2), color=blue)
    axes[0, 2].set(title='Release year', xlabel='Year (not song age at collection)', ylabel='Tracks')
    artist_counts = train.groupby('artist_id').size()
    bins = np.unique(np.geomspace(1, artist_counts.max() + 1, 25))
    axes[1, 0].hist(artist_counts, bins=bins, color=blue, edgecolor='white')
    axes[1, 0].set(xscale='log', yscale='log', title='Tracks per artist', xlabel='Retained tracks per artist (log scale)', ylabel='Artists (log scale)')
    hb = axes[1, 1].hexbin(train.log1p_followers, train.popularity, gridsize=40, bins='log', mincnt=1, cmap='Blues')
    axes[1, 1].set(title='Followers and recorded popularity', xlabel='ln(1 + followers)', ylabel='Spotify popularity')
    fig.colorbar(hb, ax=axes[1, 1], label='Track count (log color scale)')
    labels = ['Lyric text', 'Lyric summaries', 'Audio summaries', 'Spotify descriptors', 'Preview URL present']
    rates = train[availability].mean().to_numpy() * 100
    axes[1, 2].barh(labels, rates, color=[blue, blue, blue, blue, orange])
    axes[1, 2].set(title='Input coverage', xlabel='Percent of training tracks', xlim=(0, 116))
    axes[1, 2].invert_yaxis()
    for i, value in enumerate(rates): axes[1, 2].text(value + 1, i, f'{value:.2f}%', va='center', fontsize=9)
    fig.suptitle(f'ENCORE initial cohort — training artists only ({len(train):,} tracks)', fontsize=17, fontweight='bold')
    figure_path = figures / 'training_overview.png'
    fig.savefig(figure_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    display(Image(filename=str(figure_path)))
    ''')
    code('''
    display(train[['popularity', 'followers', 'release_year', 'duration_ms', 'lyric_words']].describe().round(2))
    rho = train[['popularity', 'log1p_followers']].corr(method='spearman').iloc[0, 1]
    print(f'Training-set Spearman correlation, popularity vs log1p(followers): {rho:.3f}')
    print('This is a descriptive association, not a fitted-model evaluation.')
    ''')
    md('''
    ## Feasibility of within-artist comparisons

    These are development-set counts after the initial duplicate rule. The pair
    counts describe all possible unordered pairs; training should sample/cap pairs
    per artist so prolific artists do not dominate. Equal-popularity pairs need a
    stated evaluation policy. Same-album results cover a narrower population.
    ''')
    code('''
    pair_rows = []
    for split, data in development.groupby('split'):
        for label, keys in [('same_artist', ['artist_id']), ('same_artist_album', ['artist_id', 'album_id'])]:
            sizes = data.groupby(keys).size()
            pair_count = int((sizes * (sizes - 1) // 2).sum())
            ties = data.groupby(keys + ['popularity']).size()
            tie_count = int((ties * (ties - 1) // 2).sum())
            pair_rows.append({'split': split, 'comparison': label,
                'eligible_groups': int(sizes.ge(2).sum()), 'covered_tracks': int(sizes[sizes.ge(2)].sum()),
                'all_possible_pairs': pair_count, 'tied_label_pairs': tie_count,
                'tie_fraction': tie_count / pair_count if pair_count else np.nan})
    pairs = pd.DataFrame(pair_rows)
    display(pairs.round(4))
    pairs.to_csv(ROOT / 'reports' / 'development_pair_counts.csv', index=False)
    ''')
    md('''
    ## Input contract for the next baseline

    Metadata: `log1p_followers`, `release_year`, and multi-hot genres parsed from
    `genres_json`. Fit the genre vocabulary, missing-value imputation and scaling
    on training rows only. Missing content does not disqualify a metadata prediction.

    Identifiers, names, playlist fields, split fields, and artist popularity are
    excluded from model inputs. Use identifiers only for joins and evaluation.
    The source column `Unnamed: 0` is an index, not a feature.

    Precomputed audio features stay in the original file to avoid duplicating the
    large matrix. Join on `track_id`, validate one-to-one correspondence, and respect
    `has_audio_features`. The exact feature allowlists and source hashes are in
    `data/processed/preparation_metadata.json`.

    Next: run training-median/mean baselines, metadata ridge/tree, and a metadata
    MLP; then compare content-only and combined models on identical validation
    tracks. Keep test predictions for the final locked comparison.
    ''')
    code('''
    summary = {
        'scope': 'Training rows only; no fitted model or test-set analysis.',
        'training_tracks': len(train), 'training_artists': train.artist_id.nunique(),
        'popularity_mean': float(train.popularity.mean()),
        'popularity_median': float(train.popularity.median()),
        'popularity_std': float(train.popularity.std()),
        'followers_popularity_spearman': float(rho),
        'training_modality_coverage': train[availability].mean().to_dict(),
        'training_lyric_status_counts': train.lyrics_status.value_counts().to_dict(),
        'training_artists_with_two_or_more_tracks': int(artist_counts.ge(2).sum()),
        'training_release_year_min': int(years.min()), 'training_release_year_max': int(years.max()),
    }
    (ROOT / 'reports' / 'training_eda_summary.json').write_text(json.dumps(summary, indent=2) + '\\n')
    print('Saved figures, descriptive training summaries, and development pair counts.')
    ''')
    md('''
    ## Remaining limitations and decisions

    - Audio availability and fingerprints have not been checked; operational duplicate decisions are reversible using `duplicate_map.csv`.
    - Language and lyric boilerplate/truncation require a subsequent quality check. `text_present` means only that a known missing marker was not found.
    - Spoken-word, ambient/noise and very long recordings may be present; decide the intended music population before making a targeted exclusion rule.
    - Known shared previews are split-safe, but unknown duplicate recordings may remain.
    - Contemporaneous followers and a historical target do not identify future success or causal effects.
    - No baseline or neural-model results have been produced in this notebook.

    AI assistance log: Codex assisted with preparation code, tests, notebook construction and exploratory descriptions. Team members should inspect the rules and own the scientific interpretation.
    ''')
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    })
    folder = ROOT / 'notebooks'
    folder.mkdir(exist_ok=True)
    path = folder / '01_data_preparation_and_eda.ipynb'
    nbformat.write(notebook, path)
    print('Executing notebook...', flush=True)
    NotebookClient(notebook, timeout=300, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.write(notebook, path)
    require_no_errors = all(output.output_type != 'error' for cell in notebook.cells if cell.cell_type == 'code' for output in cell.get('outputs', []))
    if not require_no_errors:
        raise RuntimeError('Notebook contains execution errors')
    print(f'Executed and saved {path}', flush=True)


if __name__ == '__main__':
    main()
