"""Create an executed review of MERT extraction and saved-model diagnostics."""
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
    # ENCORE — MERT pilot, architecture and performance review

    This notebook reviews saved extraction/diagnostic artifacts. It does not train
    models or predict on test rows. Current popularity models use supplied features;
    MERT has been tested only as a frozen feature extractor on six training clips.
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
    sys.path.insert(0,str(ROOT/'scripts'))
    from prepare_data import sha256
    diagnostic = ROOT/'runs/development_diagnostics_v1'
    pilot = ROOT/'runs/mert_pilot_v1'
    figures = ROOT/'reports/figures'
    summary = json.loads((diagnostic/'summary.json').read_text())
    mert = json.loads((pilot/'summary.json').read_text())
    assert not summary['test_evaluated'] and not summary['fitting_performed']
    assert sha256(ROOT/'data/processed/split_manifest.csv') == summary['manifest_sha256'] == mert['manifest_sha256']
    assert max(summary['saved_prediction_checks'].values()) <= 1e-5
    extraction = pd.read_csv(pilot/'extraction_results.csv')
    for row in extraction.to_dict(orient='records'):
        path = pilot/'embeddings'/(row['track_id']+'.npz')
        assert sha256(path) == row['embedding_sha256']
        with np.load(path) as data:
            assert data['layer_chunk_means'].shape == (6,13,768)
            assert np.isfinite(data['last_layer_frames']).all()
    scores = pd.read_csv(diagnostic/'train_validation_metrics.csv')
    architectures = pd.read_csv(diagnostic/'architectures.csv')
    ranking = pd.read_csv(diagnostic/'within_artist_ranking.csv')
    subgroups = pd.read_csv(diagnostic/'validation_subgroups.csv')
    calibration = pd.read_csv(diagnostic/'validation_calibration_bins.csv')
    print('Verified split hashes, reproduced saved predictions, and MERT embedding hashes/shapes.')
    ''')
    md('''
    ## Current architectures

    Each neural predictor concatenates its feature groups and uses an MLP:

    ```text
    selected input features
        → Linear → ReLU → Dropout
        → Linear → ReLU → Dropout
        → Linear(1) → rescale to popularity → clip to [0,100]
    ```

    There are no attention, gating or residual-fusion modules in these current
    predictors. Metadata has 1,374 dimensions, mostly sparse genre indicators.
    Audio has 220 supplied values (13 Spotify descriptors + 207 summaries), and
    lyrics have six supplied statistics. Availability flags are additional inputs.

    Training uses AdamW and MSE on training-standardized targets, batch size 512,
    maximum 60 epochs, validation-MAE early stopping with patience 8, and restoration
    of the best checkpoint. Three presets were compared per family; input sizes and
    parameter counts differ. Content scaling/imputation and the genre vocabulary
    were fitted on training rows only. Ridge and histogram gradient boosting are
    non-neural comparators.
    ''')
    code('''
    display(architectures)
    order = ['training_median','metadata_ridge','metadata_tree','metadata_mlp',
             'audio_only','lyrics_only','content_only','metadata_availability','metadata_audio','metadata_content']
    table = scores.pivot(index='model',columns='split',values='mae').reindex(order)
    table = table.rename(columns={'train':'train_MAE','validation':'validation_MAE'})
    table['gap'] = table.validation_MAE-table.train_MAE
    validation = scores.loc[scores.split.eq('validation')].set_index('model')
    table['validation_RMSE'] = validation.rmse
    table['validation_Spearman'] = validation.spearman
    table['validation_artist_macro_MAE'] = validation.artist_macro_mae
    table['test_MAE'] = pd.NA
    display(table.round(4))
    table.to_csv(ROOT/'reports/current_train_validation_comparison.csv')
    print('Test MAE is unmeasured. A separate 11,356-track test partition is reserved.')
    ''')
    md('''
    ## Generalization, subgroup and calibration checks

    The combined model's training MAE is 7.556 and validation MAE 8.424, a gap of
    0.868 points. This is some generalization loss, not proof that overfitting is
    absent. Validation has been reused for selection; test accuracy is still unknown.

    The overall improvement is not uniform. Lowest-follower-bin MAE decreases from
    9.889 to 8.348, and the no-genre subset decreases from 11.064 to 8.910. Tracks
    with genre tags show 8.273 versus 8.303 (slightly worse combined MAE). These
    are descriptive post hoc subgroups with correlated characteristics, not independent
    causal explanations or simultaneous hypothesis tests.

    Calibration below groups predictions, not true labels. Very small upper bins
    have substantial sampling uncertainty. No recalibration has been fitted.
    ''')
    code('''
    display(subgroups.round(4))
    display(calibration.round(4))
    pair_intervals = json.loads((diagnostic/'paired_ranking_bootstrap.json').read_text())
    display(ranking.round(4))
    display(pd.DataFrame([{'scope':scope,
        'combined_minus_metadata_accuracy_pp':100*x['pair_accuracy_improvement'],
        'CI_low_pp':100*x['pair_accuracy_improvement_95pct'][0],
        'CI_high_pp':100*x['pair_accuracy_improvement_95pct'][1]}
        for scope,x in pair_intervals.items()]).round(3))
    ''')
    md('''
    ## Same-artist ranking is a remaining weakness

    Existing absolute-score models were evaluated on pairs of songs by the same
    held-out artist. Target ties are excluded; prediction ties within 0.0001 popularity
    points receive half credit. Artists are the bootstrap unit, with all eligible
    pairs kept together. These are evaluations, not newly trained pairwise-loss models.

    On 61,189 non-tied same-artist pairs, metadata accuracy is 55.38% and combined
    accuracy is 54.94%. The combined-minus-metadata interval includes zero.

    On 12,629 non-tied same-artist/same-album pairs, metadata scores are identical
    within each group, yielding 50% with half-credit ties. Combined accuracy is
    52.14%, but its improvement interval still includes zero. Artist-macro results
    are also uncertain. Thus the current lower MAE does not establish strong
    within-artist song discrimination. A pairwise objective remains worth testing.
    ''')
    code('''
    labels = {'metadata_mlp':'Metadata','audio_only':'Audio only','lyrics_only':'Lyric stats',
              'metadata_audio':'Metadata + audio','metadata_content':'Combined'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax = plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    names = list(labels)
    train_mae = scores[scores.split.eq('train')].set_index('model').loc[names,'mae']
    val_mae = scores[scores.split.eq('validation')].set_index('model').loc[names,'mae']
    x = np.arange(len(names))
    ax[0,0].bar(x-0.18,train_mae,width=0.36,label='Train',color='#A2A8AE')
    ax[0,0].bar(x+0.18,val_mae,width=0.36,label='Validation',color='#2878A5')
    ax[0,0].set_xticks(x,[labels[n].replace(' + ',chr(10)+'+ ') for n in names],rotation=15)
    ax[0,0].set(title='Generalization gap',ylabel='MAE (popularity points)',ylim=(0,14))
    ax[0,0].legend(frameon=False)
    follower_order = ['lowest','low','middle','high','highest']
    for model,color in [('metadata_mlp','#D97632'),('metadata_audio','#2878A5'),('metadata_content','#21856B')]:
        data = subgroups[subgroups.scope.eq('follower_bin') & subgroups.model.eq(model)].set_index('group').loc[follower_order]
        ax[0,1].plot(follower_order,data.mae,marker='o',label=labels[model],color=color)
    ax[0,1].set(title='Improvement varies by follower level',ylabel='Validation MAE',xlabel='Follower bin (training cutoffs)')
    ax[0,1].legend(frameon=False)
    for j,(model,color) in enumerate([('metadata_mlp','#D97632'),('metadata_audio','#2878A5'),('metadata_content','#21856B')]):
        data = ranking[ranking.model.eq(model)].set_index('scope').loc[['same_artist','same_artist_album']]
        ax[1,0].bar(np.arange(2)+(j-1)*0.23,100*data.pair_accuracy,width=0.23,label=labels[model],color=color)
    ax[1,0].axhline(50,color='black',linestyle='--',linewidth=0.8)
    ax[1,0].set_xticks([0,1],['Same artist','Same artist + album'])
    ax[1,0].set(title='Within-artist ranking remains weak',ylabel='Pair accuracy (%)',ylim=(0,70))
    ax[1,0].legend(frameon=False,ncol=1,fontsize=9)
    data = calibration[calibration.model.eq('metadata_content')]
    ax[1,1].plot([0,100],[0,100],'--',color='#A2A8AE')
    ax[1,1].scatter(data.mean_predicted,data.mean_actual,s=np.sqrt(data.n_tracks)*8,color='#21856B',alpha=0.8)
    ax[1,1].plot(data.mean_predicted,data.mean_actual,color='#21856B',linewidth=1)
    for row in data.itertuples():
        if row.n_tracks < 30: ax[1,1].annotate(f'n={row.n_tracks}',(row.mean_predicted,row.mean_actual),xytext=(4,8),textcoords='offset points',fontsize=8)
    ax[1,1].set(title='Combined model: binned calibration',xlabel='Mean predicted popularity',ylabel='Mean actual popularity',xlim=(0,100),ylim=(0,100))
    fig.suptitle('ENCORE current-model review — development data only',fontsize=16,fontweight='bold')
    path = figures/'current_model_robustness.png'
    fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)
    display(Image(filename=str(path)))
    ''')
    md('''
    ## MERT pilot: extraction works, predictive benefit remains untested

    The pinned MERT-v1-95M checkpoint has 94,371,712 frozen parameters: a convolutional
    audio front end and 12 transformer layers with 768-dimensional hidden states.
    Audio is converted to mono at 24 kHz and processed as six independent 5-second
    windows per preview. The processor normalizes each window. All checkpoint keys
    loaded strictly, including native migration of legacy weight-normalization keys.

    Cached outputs include 13 layer means per window (including the input representation),
    clip-level means, and final-layer time frames. This enables future layer weighting
    and coarse temporal attention without retaining all layers at every frame.
    Chunking changes context compared with a single full-clip forward.

    Official model card: https://huggingface.co/m-a-p/MERT-v1-95M
    No MERT popularity head has been trained. Frozen pretraining may include artists
    or recordings in our dataset; the supervised artist split does not certify
    artist-disjoint pretraining.
    ''')
    code('''
    display(extraction[['track_id','chunks','decode_seconds','resample_seconds','inference_seconds','saving_seconds','total_seconds','actual_npz_bytes']].round(4))
    display(pd.Series(mert['backend_benchmark'],name='benchmark').to_frame())
    n_development = int(pd.read_csv(ROOT/'data/processed/split_manifest.csv').split.ne('test').sum())
    median_time = float(extraction.total_seconds.median())
    pilot_review = {
        'successful_training_clips':mert['sample_tracks'],
        'mean_inference_seconds_per_30s_clip':mert['mean_inference_seconds_per_30s_clip'],
        'median_end_to_end_seconds_per_clip':median_time,
        'mean_end_to_end_seconds_per_clip':mert['mean_total_seconds_per_30s_clip'],
        'process_peak_RSS_GiB':mert['observed_process_peak_rss_gib'],
        'max_observed_MPS_driver_GiB':mert['max_observed_mps_driver_allocation_gib'],
        'estimated_development_hours_at_median_time':median_time*n_development/3600,
        'estimated_development_hours_at_mean_time':mert['estimated_sequential_extraction_hours_development'],
        'estimated_all_tracks_segment_layer_cache_GiB':mert['estimated_chunk_means_float16_gib_all'],
        'estimated_all_tracks_last_layer_frame_cache_GiB':mert['estimated_last_layer_frames_float16_gib_all'],
        'estimated_all_tracks_single_vector_cache_MiB':mert['estimated_single_clip_vector_float32_mib_all'],
    }
    display(pd.Series(pilot_review,name='pilot_measurement_or_projection').to_frame())
    print('Projections use six locally cached clips, excluding downloads and full-run failures/thermal changes. RSS and MPS memory overlap; do not add them.')
    ''')
    md('''
    ## Checks completed and limits

    Completed: artist/shared-preview split checks, train-only preprocessing,
    strict source/artifact hashes, model reload and prediction reproduction,
    three-seed repetitions, paired artist-bootstrap MAE intervals, availability
    controls, common-complete-subset and shared-lyric sensitivity analyses,
    follower/genre subgroups, within-artist/same-album ranking and calibration.
    Thirteen focused unit tests passed, including pair-label/prediction tie rules.
    MERT outputs are finite and cache round trips pass; CPU/MPS mean embeddings
    agree closely, and repeated inference matches exactly in this pilot.

    Outstanding: independent final test evaluation, better lyric alignment/language
    handling, broader audio coverage, MERT-based popularity training, capacity-matched
    fusion ablations and stronger within-artist learning. Lower absolute-score MAE
    is useful evidence, but does not prove that reputation has been removed or that
    the model predicts future popularity.

    AI assistance: Codex assisted with extraction, diagnostics, tests and exploratory
    summaries. The team should review these findings and own final interpretation.
    ''')
    notebook = nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    for cell in notebook.cells:
        if cell.cell_type == 'code': compile(cell.source,'model_review_notebook','exec')
    path = ROOT/'notebooks/04_mert_pilot_and_model_review.ipynb'
    nbformat.write(notebook,path)
    NotebookClient(notebook,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.validate(notebook);nbformat.write(notebook,path)
    print(f'Executed and saved {path}')


if __name__ == '__main__':main()
