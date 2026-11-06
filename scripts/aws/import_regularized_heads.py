"""Verify depth/regularization run and compare saved validation predictions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from import_sagemaker_result import unpack_regular
from import_mert_heads import metrics,bootstrap
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from regularized_mert_models import RegularizedMertRegressor


def plot_learning_curves(output,curves,runs,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(dict.fromkeys(['shallow_base','shallow_dropout40',selected]))
    titles={'shallow_base':'Original head','shallow_dropout40':'Dropout 40%',
            'shallow_decay01':'Weight decay 0.01'}
    fig,axes=plt.subplots(1,len(names),figsize=(5.5*len(names),4),squeeze=False,sharey=True)
    for index,(ax,name) in enumerate(zip(axes[0],names)):
        part=curves[(curves.configuration==name)&(curves.seed==230)]
        ax.plot(part.epoch,part.train_mae_eval,label='Train, evaluation mode')
        ax.plot(part.epoch,part.validation_mae,label='Validation')
        best_epoch=next(r['best_epoch'] for r in runs if r['configuration']==name and r['seed']==230)
        ax.axvline(best_epoch,color='gray',linestyle='--',alpha=.7,label='Selected checkpoint')
        ax.set(title=titles.get(name,name),xlabel='Epoch')
        if index==0:ax.set_ylabel('MAE, popularity points')
        ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'learning_curves.png',dpi=160);plt.close(fig)


def main(archive,output):
    outer=unpack_regular(archive.read_bytes(),max_bytes=256*1024**2)
    if set(outer)!={'model.tar.gz','job_description.json'}:raise ValueError('Unexpected bundle')
    receipt=json.loads(outer['job_description.json'])
    folder=ROOT/'output/aws_mert_regularization'
    plan=json.loads((folder/'training_job.json').read_text());config=json.loads((folder/'training_config.json').read_text())
    review=json.loads((folder/'review.json').read_text())
    for name,expected_hash in review['file_sha256'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Reviewed execution package changed: '+name)
    if receipt['TrainingJobStatus']!='Completed':raise ValueError('AWS job not completed')
    for key in ('TrainingJobName','RoleArn','ResourceConfig','StoppingCondition'):
        if receipt[key]!=plan[key]:raise ValueError('Job identity differs: '+key)
    if receipt['AlgorithmSpecification']['TrainingImage']!=plan['AlgorithmSpecification']['TrainingImage']:
        raise ValueError('Image differs')
    actual={c['ChannelName']:c['DataSource'] for c in receipt['InputDataConfig']}
    if actual!={c['ChannelName']:c['DataSource'] for c in plan['InputDataConfig']}:raise ValueError('Channels differ')
    files=unpack_regular(outer['model.tar.gz'],max_bytes=256*1024**2)
    summary=json.loads(files['run_summary.json']);runs=json.loads(files['completed_runs.json'])
    if summary['test_scored'] or summary['completed_runs']!=len(runs):raise ValueError('Unexpected scope/count')
    if summary['status']!='completed' or len(runs)!=39:raise ValueError('Expected all 39 prespecified runs')
    specs={s['name']:s for s in config['experiments']}
    expected_runs={s+'_seed_'+str(seed) for s in specs for seed in config['seeds']}
    if {r['run_id'] for r in runs}!=expected_runs:raise ValueError('Unexpected completed runs')
    expected={'run_summary.json','completed_runs.json','predictions.npz','metrics.json','learning_curves.json',
              'reference_check.json','cache_validation.json','mert_normalizer.npz'}|{r+'.pt' for r in expected_runs}
    if set(files)!=expected:raise ValueError('Unexpected artifact files')
    reference_check=json.loads(files['reference_check.json'])
    if reference_check['original_checkpoint_max_abs_difference']>1e-5:raise ValueError('Original model not reproduced')
    cache=json.loads(files['cache_validation.json'])
    original_cache=json.loads((ROOT/'runs/aws_mert_heads_v1/cache_validation.json').read_text())
    if cache!=original_cache:raise ValueError('Cache/cohort identity changed')
    raw=(ROOT/'output/aws_mert_heads/training_data.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['training_data_sha256']:raise ValueError('Input data changed')
    data=dict(np.load(io.BytesIO(files['predictions.npz']),allow_pickle=False))
    with np.load(io.BytesIO(raw),allow_pickle=False) as inputs:
        for key in ('track_ids','artist_ids','split','y','mert_available'):np.testing.assert_array_equal(data[key],inputs[key])
    if set(data)!={'track_ids','artist_ids','split','y','mert_available'}|expected_runs:raise ValueError('Unexpected predictions')
    old=dict(np.load(ROOT/'runs/aws_mert_heads_v1/predictions.npz',allow_pickle=False))
    np.testing.assert_allclose(data['shallow_base_seed_230'],old['summaries_mert_learned'],rtol=0,atol=1e-4)
    baseline_difference=float(np.max(np.abs(data['shallow_base_seed_230']-old['summaries_mert_learned'])))
    reported=json.loads(files['metrics.json']);verified=[]
    if len(reported)!=78:raise ValueError('Expected two metric rows for each of 39 fits')
    for run in runs:
        run_id=run['run_id'];p=data[run_id]
        if not np.isfinite(p).all() or p.min()<0 or p.max()>100:raise ValueError('Invalid predictions')
        checkpoint=torch.load(io.BytesIO(files[run_id+'.pt']),map_location='cpu',weights_only=True)
        if checkpoint['training_config']!=config or checkpoint['spec']!=specs[run['configuration']]:
            raise ValueError('Checkpoint provenance mismatch')
        if checkpoint['seed']!=run['seed'] or checkpoint['best_epoch']!=run['best_epoch']:
            raise ValueError('Checkpoint seed/selection differs from run record')
        model=RegularizedMertRegressor(checkpoint['context_dim'],checkpoint['spec'])
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        if sum(x.numel() for x in model.parameters())!=run['trainable_parameters']:raise ValueError('Parameter count differs')
        for split in ('train','validation'):
            ix=data['split']==split
            row=dict(run_id=run_id,configuration=run['configuration'],seed=run['seed'],split=split,
                trainable_parameters=run['trainable_parameters'],best_epoch=run['best_epoch'],epochs_run=run['epochs_run'],
                n_tracks=int(ix.sum()),**metrics(data['y'][ix],p[ix],data['artist_ids'][ix]))
            matching=[r for r in reported if r['run_id']==run_id and r['split']==split]
            if len(matching)!=1:raise ValueError('Ambiguous metrics')
            for key in ('mae','rmse','spearman','artist_macro_mae'):
                np.testing.assert_allclose(row[key],matching[0][key],rtol=0,atol=1e-6)
            verified.append(row)
    output.mkdir(parents=True,exist_ok=True)
    for name,content in {**files,'job_description.json':outer['job_description.json']}.items():
        p=output/name
        if p.exists() and p.read_bytes()!=content:raise ValueError('Artifact changed: '+name)
        p.write_bytes(content)
    public_config={k:v for k,v in config.items() if k not in ('bucket','output_prefix')}
    (output/'experiment_config.json').write_text(json.dumps(public_config,indent=2)+'\n')
    frame=pd.DataFrame(verified);frame.to_csv(output/'verified_metrics.csv',index=False)
    val=data['split']=='validation';val_metrics=frame[frame.split.eq('validation')]
    primary=val_metrics[val_metrics.seed.eq(230)].sort_values(['mae','configuration'])
    selected=primary.iloc[0].configuration
    stats=val_metrics.groupby('configuration').agg(validation_mae_mean=('mae','mean'),validation_mae_sd=('mae','std'),
        validation_mae_min=('mae','min'),validation_mae_max=('mae','max'),seeds=('seed','count')).reset_index()
    train_stats=frame[frame.split.eq('train')].groupby('configuration').mae.mean()
    stats['train_mae_mean']=stats.configuration.map(train_stats)
    stats['mean_generalization_gap']=stats.validation_mae_mean-stats.train_mae_mean
    stats['primary_seed_mae']=stats.configuration.map(primary.set_index('configuration').mae)
    stats['parameters']=stats.configuration.map({r['configuration']:r['trainable_parameters'] for r in runs})
    stats=stats.sort_values(['primary_seed_mae','configuration']);stats.to_csv(output/'configuration_summary.csv',index=False)
    contrasts=[('shallow_base',name) for name in specs if name!='shallow_base']
    contrasts += [('shallow_wide','deep_wide'),('shallow_wide_regularized','deep_wide_regularized')]
    comparisons=[]
    for reference,candidate in contrasts:
        comparisons.append(dict(reference=reference,candidate=candidate,seed=230,
            **bootstrap(data['y'][val],data[reference+'_seed_230'][val],data[candidate+'_seed_230'][val],data['artist_ids'][val])))
    for seed in (231,232):
        if selected!='shallow_base':comparisons.append(dict(reference='shallow_base',candidate=selected,seed=seed,
            **bootstrap(data['y'][val],data['shallow_base_seed_'+str(seed)][val],data[selected+'_seed_'+str(seed)][val],data['artist_ids'][val])))
    (output/'paired_bootstrap.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    selected_record=dict(configuration=selected,selection='Lowest seed230 validation MAE; other seeds retained as stability checks.',
        primary_seed=230,seeds=config['seeds'],test_scored=False,
        warning='All comparisons exploratory after repeated validation use; smaller training gap alone is not a success criterion.')
    (output/'selection.json').write_text(json.dumps(selected_record,indent=2)+'\n')
    # Evaluate selected versus baseline on common observed and preview-dedup subsets.
    import gzip
    summary_cache=json.loads(gzip.decompress((ROOT/'runs/aws_mert_full_v1/extraction_summary.json.gz').read_bytes()))
    digests={r['track_id']:r.get('audio_sha256') for r in summary_cache['records']}
    unique=val.copy();seen=set()
    for i in np.flatnonzero(val):
        digest=digests[data['track_ids'][i]]
        if digest and digest in seen:unique[i]=False
        if digest:seen.add(digest)
    subrows=[]
    for scope,ix in [('all_validation',val),('observed_audio',val&data['mert_available']),('unique_preview',unique)]:
        for name in dict.fromkeys(['shallow_base',selected]):
            subrows.append(dict(scope=scope,configuration=name,n_tracks=int(ix.sum()),
                **metrics(data['y'][ix],data[name+'_seed_230'][ix],data['artist_ids'][ix])))
    pd.DataFrame(subrows).to_csv(output/'sensitivity.csv',index=False)
    from evaluate_development_robustness import pairwise_scores,pair_bootstrap
    names=list(dict.fromkeys(['shallow_base',selected]))
    pairs=pd.DataFrame(dict(track_id=data['track_ids'][val],artist_id=data['artist_ids'][val],popularity=data['y'][val],
        **{n:data[n+'_seed_230'][val] for n in names}))
    albums=pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',usecols=['track_id','album_id'])
    pairs=pairs.merge(albums,on='track_id',validate='one_to_one')
    pair_rows=[];pair_intervals=[]
    for scope,keys in [('same_artist',['artist_id']),('same_artist_album',['artist_id','album_id'])]:
        rows,values=pairwise_scores(pairs,names,keys,scope);pair_rows.extend(rows)
        if selected!='shallow_base':pair_intervals.append(dict(scope=scope,**pair_bootstrap(values,'shallow_base',selected)))
    pd.DataFrame(pair_rows).to_csv(output/'within_artist_ranking.csv',index=False)
    (output/'within_artist_bootstrap.json').write_text(json.dumps(pair_intervals,indent=2)+'\n')
    # Plot comparable evaluation-mode training and validation curves.
    curves=pd.DataFrame(json.loads(files['learning_curves.json']))
    plot_learning_curves(output,curves,runs,selected)
    verified_summary=dict(status='completed',completed_runs=len(runs),test_scored=False,
        selected_configuration=selected,billable_seconds=receipt['BillableTimeInSeconds'],
        estimated_compute_usd=receipt['BillableTimeInSeconds']/3600*.736,
        cumulative_compute_estimate_usd=3.3590222222+receipt['BillableTimeInSeconds']/3600*.736,
        costs_exclude='S3, requests, logs and credits',
        download_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        execution_package_sha256=review['file_sha256'],
        retrained_baseline_max_abs_prediction_difference=baseline_difference,
        artifact_sha256={name:hashlib.sha256(content).hexdigest() for name,content in files.items()})
    (output/'verified_summary.json').write_text(json.dumps(verified_summary,indent=2)+'\n')
    print(stats.to_string(index=False));print('Selected by seed230:',selected)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/aws_mert_regularization_v1')
    args=parser.parse_args();main(args.archive,args.output)
