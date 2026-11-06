"""Write the verified depth/regularization findings from imported run artifacts."""
import json
from pathlib import Path
import re
import shutil
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/aws_mert_regularization_v1'


def main():
    verified=json.loads((RUN/'verified_summary.json').read_text())
    if verified['status']!='completed' or verified['test_scored']:raise ValueError('Expected verified development-only results')
    selected=json.loads((RUN/'selection.json').read_text())['configuration']
    metrics=pd.read_csv(RUN/'verified_metrics.csv')
    summary=pd.read_csv(RUN/'configuration_summary.csv')
    primary=metrics[metrics.seed.eq(230)].pivot(index='configuration',columns='split',values='mae')
    comparisons=json.loads((RUN/'paired_bootstrap.json').read_text())
    result=next((r for r in comparisons if r['reference']=='shallow_base' and r['candidate']==selected and r['seed']==230),None)
    lines=['## Verified results','',
        'All 39 prespecified fits completed. Exact source/input identities, checkpoint structures,',
        'prediction membership and all four metrics were independently checked. No test scoring occurred.',
        f"The seed-230 baseline's largest prediction difference from the original is {verified['retrained_baseline_max_abs_prediction_difference']:.8g} points.",'',
        '| Configuration | Parameters | Seed230 train MAE | Seed230 val MAE | Gap | Three-seed val mean ± sample SD |',
        '|---|---:|---:|---:|---:|---:|']
    for _,row in summary.iterrows():
        train=primary.loc[row.configuration,'train'];val=primary.loc[row.configuration,'validation']
        lines.append(f'| `{row.configuration}` | {int(row.parameters):,} | {train:.3f} | {val:.3f} | {val-train:.3f} | {row.validation_mae_mean:.3f} ± {row.validation_mae_sd:.3f} |')
    lines+=['',f'Primary selection: **`{selected}`**, using only seed-230 validation MAE. The seed mean',
            'is a stability summary, not a rule for choosing a different primary seed.','']
    if result:
        lo,hi=result['mae_improvement_95pct']
        lines.append(f"Its MAE improvement over the baseline is **{result['mae_improvement']:.4f}**, conditional paired artist-bootstrap 95% interval **[{lo:.4f}, {hi:.4f}]**.")
        lines.append('This interval '+('excludes zero in this exploratory validation comparison.' if lo>0 else 'does not establish a clear improvement over the baseline.'))
    else:lines.append('The original baseline remains the seed-230 selection; no competing configuration improved its primary validation MAE.')
    stable=summary.set_index('configuration')
    base=stable.loc['shallow_base'];drop=stable.loc['shallow_dropout40'];decay=stable.loc['shallow_decay01']
    lines+=['','### What regularization changed','',
        f"Doubling dropout reduced the **three-seed average gap from {base.mean_generalization_gap:.3f} to {drop.mean_generalization_gap:.3f}**,",
        f"but average validation MAE stayed essentially unchanged: **{base.validation_mae_mean:.4f} versus {drop.validation_mae_mean:.4f}**.",
        f"Stronger weight decay improved the average by only **{base.validation_mae_mean-decay.validation_mae_mean:.4f} points** and did not win in every seed.",
        'The smaller head also reduced the gap while validating slightly worse. Stronger',
        'regularization helped several larger models relative to their own unregularized',
        'versions, without producing a clear gain over the original smaller head. No deeper',
        'configuration had a lower three-seed mean MAE than the original head in this grid.','',
        '**Working recommendation:** keep the original two-layer head as the reference.',
        'Retain weight decay 0.01 as a candidate/ablation, not a demonstrated replacement.',
        'Do not increase depth solely to reduce training error or judge success by the gap.',
        'This study holds the combined feature set fixed; it does not re-establish MERT\'s',
        'incremental value after tuning equally strong non-MERT controls.']
    lines+=['','The grid is intentionally limited to one learning rate, two dropout rates and two',
        'weight-decay settings; each model stops using the same validation protocol. These',
        'experiments do not prove that all deeper architectures or all regularization schemes',
        'would behave similarly. Residual normalization/initialization also change architecture.',
        'Multiple configuration selection and repeated validation use are not accounted for',
        'by the conditional intervals. Only a later locked test can support a final claim.','',
        '### Depth with similar parameter counts','',
        '| Reference → deeper model | Seed230 MAE improvement | Paired 95% interval |',
        '|---|---:|---|']
    for r in comparisons:
        if r['reference'] in ('shallow_wide','shallow_wide_regularized'):
            lo,hi=r['mae_improvement_95pct'];lines.append(f"| `{r['reference']}` → `{r['candidate']}` | {r['mae_improvement']:.4f} | [{lo:.4f}, {hi:.4f}] |")
    lines+=['','### Missing-audio and duplicate-preview sensitivity','',
        '| Scope | Configuration | Tracks | MAE | RMSE | Spearman | Artist-macro MAE |',
        '|---|---|---:|---:|---:|---:|---:|']
    for _,r in pd.read_csv(RUN/'sensitivity.csv').iterrows():
        lines.append(f'| {r.scope} | `{r.configuration}` | {int(r.n_tracks):,} | {r.mae:.3f} | {r.rmse:.3f} | {r.spearman:.3f} | {r.artist_macro_mae:.3f} |')
    lines+=['','### Within-artist ranking','',
        '| Scope | Configuration | Pair accuracy | Artist-macro accuracy |',
        '|---|---|---:|---:|']
    for _,r in pd.read_csv(RUN/'within_artist_ranking.csv').iterrows():
        lines.append(f'| {r.scope} | `{r.model}` | {100*r.pair_accuracy:.2f}% | {100*r.artist_macro_pair_accuracy:.2f}% |')
    lines+=['','This ranking check evaluates absolute-score models; pairwise-loss training is still open.',
        'Pairwise bootstrap intervals are in the result archive. A smaller train/validation',
        'gap alone is not evidence of better held-out-artist prediction.','',
        '### Training curves and measured cost','',
        '![Evaluation-mode train and validation MAE](figures/depth_regularization_learning_curves.png)','',
        f"AWS billed **{verified['billable_seconds']:,} seconds**, approximately **${verified['estimated_compute_usd']:.4f}** compute.",
        f"Cumulative measured-job compute estimate is **${verified['cumulative_compute_estimate_usd']:.4f}**, before credits and excluding S3/requests/logs.",
        'Compute stopped automatically. The runtime ceiling was one hour; it was not a duration forecast.','',
        'Aggregate results: [configuration summary](../results/aws_mert_regularization_v1/configuration_summary.csv),',
        '[all train/validation metrics](../results/aws_mert_regularization_v1/verified_metrics.csv),',
        '[settings](../results/aws_mert_regularization_v1/experiment_config.json),',
        '[paired uncertainty](../results/aws_mert_regularization_v1/paired_bootstrap.json),',
        '[epoch logs](../results/aws_mert_regularization_v1/learning_curves.json).']
    report=ROOT/'reports/depth_regularization_findings.md'
    existing=report.read_text().split('## Verified results')[0]
    existing=existing.replace('Predictive results are pending execution and independent import. Implementation\nand launch status must not be interpreted as evidence that stronger regularization\nor depth improves generalization.','The results below supersede the initial execution-pending status. Architecture and\nlaunch checks alone were not treated as evidence of predictive improvement.')
    report.write_text(existing.rstrip()+'\n\n'+'\n'.join(lines)+'\n')
    target=ROOT/'reports/figures/depth_regularization_learning_curves.png';target.parent.mkdir(exist_ok=True)
    shutil.copyfile(RUN/'learning_curves.png',target)
    # Keep the top-level handoff current without rewriting historical stage tables.
    readme=ROOT/'README.md';text=readme.read_text()
    entries=['## Depth and regularization follow-up — November 6','',
        '**All 39 fits are complete:** 13 prespecified configurations × seeds 230/231/232,',
        'with the exact same combined inputs and frozen MERT representations. The test remains unscored.','',
        '| Configuration | Seed230 train MAE | Seed230 val MAE | Gap | Three-seed val mean ± SD |',
        '|---|---:|---:|---:|---:|']
    table=summary.set_index('configuration')
    names=list(dict.fromkeys(['shallow_base',selected,'shallow_dropout40','shallow_wide_regularized','residual128_regularized']))
    for name in names:
        row=table.loc[name];train=primary.loc[name,'train'];val=primary.loc[name,'validation']
        entries.append(f'| `{name}` | {train:.3f} | {val:.3f} | {val-train:.3f} | {row.validation_mae_mean:.3f} ± {row.validation_mae_sd:.3f} |')
    entries+=['',f'Primary selection by seed-230 validation MAE: **`{selected}`**.']
    if result:
        lo,hi=result['mae_improvement_95pct']
        entries.append(f"Its improvement over the baseline is **{result['mae_improvement']:.4f} points**, paired 95% interval **[{lo:.4f}, {hi:.4f}]**.")
    entries+=['A smaller train/validation gap alone is not an improvement criterion. Seed repeats,',
        'matched-size depth comparisons and all trial results are retained. This study',
        'holds features fixed; it does not isolate MERT utility after tuning non-MERT controls.',
        'All uncertainty remains exploratory after validation selection.','',
        '[Full follow-up findings and curves](reports/depth_regularization_findings.md) ·',
        '[All 39 fits](results/aws_mert_regularization_v1/verified_metrics.csv) ·',
        '[Three-seed summary](results/aws_mert_regularization_v1/configuration_summary.csv)','']
    block='<!-- BEGIN DEPTH_REGULARIZATION -->\n'+'\n'.join(entries)+'\n<!-- END DEPTH_REGULARIZATION -->\n\n'
    if '<!-- BEGIN DEPTH_REGULARIZATION -->' in text:
        text=re.sub(r'<!-- BEGIN DEPTH_REGULARIZATION -->.*?<!-- END DEPTH_REGULARIZATION -->\n\n',lambda _:block,text,flags=re.S)
    else:
        if '## Start here' not in text:raise ValueError('README insertion point changed')
        text=text.replace('## Start here',block+'## Start here',1)
    text=text.replace('Latest best combined model:','Initial MERT combined model:')
    text=text.replace('The initial MERT heads have one seed; the depth/regularization follow-up has three;\n  selected earlier baselines have three-seed checks.',
        'The initial MERT comparison used one seed.\n  The depth/regularization follow-up and selected earlier baselines have three-seed checks.')
    costrow=f"| Regularization/depth study | 39 fits, same development inputs | {verified['billable_seconds']:,} | {verified['estimated_compute_usd']:.4f} |"
    if '| Regularization/depth study |' in text:
        text=re.sub(r'^\| Regularization/depth study \|.*$',lambda _:costrow,text,flags=re.M)
    else:text=text.replace('| **Total** |',costrow+'\n| **Total** |',1)
    total=f"| **Total** | | **{16430+verified['billable_seconds']:,}** | **{verified['cumulative_compute_estimate_usd']:.4f}** |"
    text=re.sub(r'^\| \*\*Total\*\* \| \|.*$',lambda _:total,text,flags=re.M)
    readme.write_text(text)
    print('Updated',report.relative_to(ROOT))


if __name__=='__main__':main()
