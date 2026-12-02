"""Independently check semantic/fusion/objective predictions and grouped comparisons."""
import argparse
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
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from artist_pairs import all_artist_pairs,pair_metrics
from train_multimodal_worker import make_model


def rank_bootstrap(y,reference,candidate,artists):
    a,b=all_artist_pairs(artists);non_tied=y[a]!=y[b];a=a[non_tied];b=b[non_tied]
    def accuracy(pred):
        delta=pred[a]-pred[b];correct=(np.sign(delta)==np.sign(y[a]-y[b])).astype(float)
        correct[np.abs(delta)<=1e-4]=.5;return correct
    _,group=np.unique(artists[a],return_inverse=True)
    counts=np.bincount(group);delta=np.bincount(group,weights=accuracy(candidate)-accuracy(reference))/counts
    rng=np.random.default_rng(230)
    draws=np.concatenate([delta[rng.integers(len(delta),size=(100,len(delta)))].mean(axis=1) for _ in range(20)])
    return dict(macro_ranking_accuracy_improvement=float(delta.mean()),paired_artist_95pct=np.quantile(draws,[.025,.975]).tolist(),
        bootstrap_replicates=2000,unit='validation artist',limitation='Exploratory validation comparison; no correction for model selection.')


def main(archive,output):
    outer=unpack_regular(archive.read_bytes(),max_bytes=250*1024**2)
    if set(outer)!={'model.tar.gz','job_description.json'}:raise ValueError('Unexpected archive')
    receipt=json.loads(outer['job_description.json']);base=ROOT/'output/aws_multimodal'
    plan=json.loads((base/'training_job.json').read_text());config=json.loads((base/'training_config.json').read_text())
    if receipt['TrainingJobStatus']!='Completed':raise ValueError('Incomplete job')
    for key in ['TrainingJobName','RoleArn','ResourceConfig','StoppingCondition']:
        if receipt[key]!=plan[key]:raise ValueError('Job differs: '+key)
    for key,value in plan['AlgorithmSpecification'].items():
        if receipt['AlgorithmSpecification'].get(key)!=value:raise ValueError('Algorithm differs: '+key)
    if {c['ChannelName']:c['DataSource'] for c in receipt['InputDataConfig']}!={c['ChannelName']:c['DataSource'] for c in plan['InputDataConfig']}:raise ValueError('Input sources differ')
    files=unpack_regular(outer['model.tar.gz'],max_bytes=250*1024**2)
    summary=json.loads(files['run_summary.json']);runs=json.loads(files['completed_runs.json'])
    expected={f+'_seed_'+str(s) for f in config['families'] for s in config['seeds']}
    if summary['status']!='completed' or summary['completed_runs']!=len(expected) or summary['test_scored']:raise ValueError('Unexpected run scope/status')
    if {r['run_id'] for r in runs}!=expected or len(runs)!=len(expected):raise ValueError('Run membership differs')
    expected_files={r+'.pt' for r in expected}|{'run_summary.json','completed_runs.json','cache_validation.json','normalizers.npz','predictions.npz','unclipped_predictions.npz','metrics.json','pair_metrics.json','learning_curves.json'}
    if set(files)!=expected_files:raise ValueError('Unexpected output membership')
    data=dict(np.load(ROOT/'output/aws_mert_heads/training_data.npz',allow_pickle=False));val=data['split']=='validation'
    predictions=dict(np.load(io.BytesIO(files['predictions.npz']),allow_pickle=False))
    raw=dict(np.load(io.BytesIO(files['unclipped_predictions.npz']),allow_pickle=False))
    identity={'track_ids','artist_ids','split','y'}
    for key in identity:
        np.testing.assert_array_equal(predictions[key],data[key]);np.testing.assert_array_equal(raw[key],data[key])
    if set(raw)-identity!=expected or set(predictions)-identity!=expected-{f'pair_pairwise_seed_{s}' for s in config['seeds']}:raise ValueError('Prediction families differ')
    albums=dict(np.load(base/'album_ids.npz',allow_pickle=False));semantic=dict(np.load(ROOT/'runs/semantic_lyrics_v1/embeddings.npz',allow_pickle=False))
    for key in ['track_ids','artist_ids','split']:np.testing.assert_array_equal(semantic[key],data[key])
    np.testing.assert_array_equal(albums['track_ids'],data['track_ids'])
    normalizers=dict(np.load(io.BytesIO(files['normalizers.npz']),allow_pickle=False))
    old_normalizer=dict(np.load(ROOT/'runs/aws_mert_heads_v1/mert_normalizer.npz',allow_pickle=False))
    for key in ['mean','scale']:np.testing.assert_array_equal(normalizers['audio_'+key],old_normalizer[key])
    observed=semantic['vectors'][(data['split']=='train')&semantic['low_risk']].astype(np.float64)
    np.testing.assert_array_equal(normalizers['lyric_mean'],observed.mean(axis=0).astype(np.float32))
    np.testing.assert_array_equal(normalizers['lyric_scale'],observed.std(axis=0).clip(1e-5).astype(np.float32))
    pairs=all_artist_pairs(data['artist_ids'][val]);a,b=pairs
    observed=data['mert_available'][val]&semantic['low_risk'][val];no_shared=~semantic['shared_with_training'][val]
    masks={'all':np.ones(len(a),bool),'same_album':(albums['album_ids'][val][a]==albums['album_ids'][val][b])&(albums['album_ids'][val][a]!=''),
           'both_modalities':observed[a]&observed[b],'no_train_shared_text':no_shared[a]&no_shared[b]}
    reported=pd.DataFrame(json.loads(files['metrics.json']));reported_pair=pd.DataFrame(json.loads(files['pair_metrics.json']))
    verified=[];verified_pair=[]
    for run in runs:
        name=run['run_id'];family=run['family'];checkpoint=torch.load(io.BytesIO(files[name+'.pt']),map_location='cpu',weights_only=True)
        if checkpoint['training_config']!=config or checkpoint['family']!=family or checkpoint['seed']!=run['seed']:raise ValueError('Checkpoint provenance differs')
        model=make_model(family,checkpoint['metadata_dim'],checkpoint['summaries_dim']);model.load_state_dict(checkpoint['state_dict'],strict=True)
        if sum(p.numel() for p in model.parameters())!=checkpoint['trainable_parameters']:raise ValueError('Parameter count differs')
        if raw[name].shape!=data['y'].shape or not np.isfinite(raw[name]).all():raise ValueError('Invalid raw predictions')
        if name in predictions:
            np.testing.assert_array_equal(predictions[name],np.clip(raw[name],0,100))
            for split in ['train','validation']:
                mask=data['split']==split;calculated=metrics(data['y'][mask],predictions[name][mask],data['artist_ids'][mask])
                row=reported.loc[reported.run_id.eq(name)&reported.split.eq(split)]
                if len(row)!=1:raise ValueError('Ambiguous metrics')
                for key,value in calculated.items():np.testing.assert_allclose(value,row.iloc[0][key],rtol=0,atol=1e-6)
                verified.append(dict(run_id=name,family=family,seed=run['seed'],split=split,**calculated))
        for sensitivity,mask in masks.items():
            calculated=pair_metrics(data['y'][val],raw[name][val],data['artist_ids'][val],(a[mask],b[mask]))
            row=reported_pair.loc[reported_pair.run_id.eq(name)&reported_pair.sensitivity.eq(sensitivity)]
            if len(row)!=1:raise ValueError('Ambiguous pair metrics')
            for key,value in calculated.items():
                if value is None:
                    if not pd.isna(row.iloc[0][key]):raise ValueError('Empty pair result differs')
                else:np.testing.assert_allclose(value,row.iloc[0][key],rtol=0,atol=1e-6)
            verified_pair.append(dict(run_id=name,family=family,seed=run['seed'],sensitivity=sensitivity,**calculated))
    if len(reported)!=len(verified) or len(reported_pair)!=len(verified_pair):raise ValueError('Unexpected extra metric rows')
    previous=dict(np.load(ROOT/'runs/aws_mert_heads_v1/predictions.npz',allow_pickle=False));baseline={}
    for family,old in [('metadata_reference','metadata'),('metadata_mert_reference','metadata_mert_learned'),('summaries_mert_reference','summaries_mert_learned')]:
        delta=float(np.max(np.abs(predictions[family+'_seed_230']-previous[old])))
        if delta>1e-4:raise ValueError('Baseline predictions changed: '+family)
        baseline[family]=delta
    output.mkdir(parents=True,exist_ok=True)
    for name,content in dict(files,**{'job_description.json':outer['job_description.json']}).items():
        path=output/name
        if path.exists() and path.read_bytes()!=content:raise ValueError('Artifact changed: '+name)
        path.write_bytes(content)
    verified=pd.DataFrame(verified);verified_pair=pd.DataFrame(verified_pair)
    verified.to_csv(output/'verified_metrics.csv',index=False);verified_pair.to_csv(output/'verified_pair_metrics.csv',index=False)
    verified.groupby(['family','split']).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),spearman_mean=('spearman','mean'),artist_macro_mae_mean=('artist_macro_mae','mean')).reset_index().to_csv(output/'model_summary.csv',index=False)
    verified_pair.groupby(['family','sensitivity']).agg(accuracy_mean=('ranking_accuracy','mean'),macro_accuracy_mean=('artist_macro_ranking_accuracy','mean'),macro_accuracy_sd=('artist_macro_ranking_accuracy','std'),difference_mae_mean=('difference_mae','mean')).reset_index().to_csv(output/'pair_summary.csv',index=False)
    comparisons=[('metadata_flags','metadata_lyrics'),('metadata_mert_flags','metadata_multimodal_concat'),('metadata_multimodal_concat','metadata_multimodal_gated'),
        ('summaries_mert_flags','summaries_multimodal_concat'),('summaries_multimodal_concat','summaries_multimodal_broad')]
    gains=[]
    for reference,candidate in comparisons:
        gains.append(dict(reference=reference,candidate=candidate,seed=230,**bootstrap(data['y'][val],predictions[reference+'_seed_230'][val],predictions[candidate+'_seed_230'][val],data['artist_ids'][val])))
    (output/'paired_global_bootstrap.json').write_text(json.dumps(gains,indent=2)+'\n')
    ranking=[dict(reference='pair_pointwise',candidate='pair_'+objective,seed=230,**rank_bootstrap(data['y'][val],raw['pair_pointwise_seed_230'][val],raw['pair_'+objective+'_seed_230'][val],data['artist_ids'][val])) for objective in ['pairwise','joint']]
    (output/'paired_ranking_bootstrap.json').write_text(json.dumps(ranking,indent=2)+'\n')
    public_config={key:value for key,value in config.items() if key not in ['bucket','output_prefix','semantic_config']}
    public_config['semantic_encoder']={key:config['semantic_config'][key] for key in ['model','model_revision']}
    (output/'experiment_config.json').write_text(json.dumps(public_config,indent=2)+'\n')
    result=dict(status='verified',completed_runs=len(runs),test_scored=False,train_and_validation_metrics_recomputed=True,
        within_artist_metrics_recomputed=True,checkpoint_structures_strictly_loaded=True,baseline_max_abs_difference=baseline,
        billable_seconds=receipt['BillableTimeInSeconds'],estimated_compute_usd=receipt['BillableTimeInSeconds']/3600*.736,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (output/'verified_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,default=ROOT/'runs/multimodal_v1');a=p.parse_args();main(a.archive,a.output)
