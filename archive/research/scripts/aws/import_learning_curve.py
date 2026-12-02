"""Verify grouped data-size job and summarize fixed-validation learning curves."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from import_sagemaker_result import unpack_regular
from import_mert_heads import metrics,bootstrap
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from mert_models import MertRegressor


def main(archive,output):
    outer=unpack_regular(archive.read_bytes(),max_bytes=150*1024**2)
    if set(outer)!={'model.tar.gz','job_description.json'}:raise ValueError('Unexpected archive')
    receipt=json.loads(outer['job_description.json']);base=ROOT/'output/aws_learning_curve'
    plan=json.loads((base/'training_job.json').read_text());config=json.loads((base/'training_config.json').read_text())
    if receipt['TrainingJobStatus']!='Completed':raise ValueError('Incomplete job')
    for key in ['TrainingJobName','RoleArn','ResourceConfig','StoppingCondition']:
        if receipt[key]!=plan[key]:raise ValueError('Job differs: '+key)
    if {c['ChannelName']:c['DataSource'] for c in receipt['InputDataConfig']}!={c['ChannelName']:c['DataSource'] for c in plan['InputDataConfig']}:
        raise ValueError('Input channels differ')
    files=unpack_regular(outer['model.tar.gz'],max_bytes=150*1024**2)
    summary=json.loads(files['run_summary.json']);runs=json.loads(files['completed_runs.json'])
    if summary['status']!='completed' or summary['completed_runs']!=18 or summary['test_scored']:raise ValueError('Unexpected scope/status')
    data=dict(np.load(ROOT/'output/aws_mert_heads/training_data.npz',allow_pickle=False));val=data['split']=='validation'
    predictions=dict(np.load(io.BytesIO(files['validation_predictions.npz']),allow_pickle=False))
    for key in ['track_ids','artist_ids','y']:np.testing.assert_array_equal(predictions[key],data[key][val])
    memberships=dict(np.load(io.BytesIO(files['training_membership.npz']),allow_pickle=False))
    np.testing.assert_array_equal(memberships['track_ids'],data['track_ids'])
    expected={f['tag']+'_'+family+'_seed_'+str(seed) for f in config['fractions'] for family in ['metadata','combined_mert'] for seed in config['seeds']}
    if set(predictions)-{'track_ids','artist_ids','y'}!=expected or {r['run_id'] for r in runs}!=expected:raise ValueError('Run membership differs')
    reported=pd.DataFrame(json.loads(files['metrics.json']));verified=[]
    for fraction in config['fractions']:
        tag=fraction['tag']
        with np.load(base/(tag+'.npz'),allow_pickle=False) as local:np.testing.assert_array_equal(memberships['train_mask_'+tag],local['train_mask'])
    for run in runs:
        checkpoint=torch.load(io.BytesIO(files[run['run_id']+'.pt']),map_location='cpu',weights_only=True)
        if checkpoint['training_config']!=config:raise ValueError('Checkpoint provenance differs')
        if checkpoint['family']=='metadata':
            model=nn.Sequential(nn.Linear(checkpoint['metadata_dim'],128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
        else:model=MertRegressor(metadata_dim=checkpoint['context_dim'])
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        p=predictions[run['run_id']]
        if not np.isfinite(p).all() or p.min()<0 or p.max()>100:raise ValueError('Invalid predictions')
        row=reported.loc[reported.run_id.eq(run['run_id'])&reported.split.eq('validation')]
        if len(row)!=1:raise ValueError('Ambiguous metrics')
        calculated=metrics(predictions['y'],p,predictions['artist_ids'])
        for key,value in calculated.items():np.testing.assert_allclose(value,row.iloc[0][key],rtol=0,atol=1e-6)
        verified.append(dict(row.iloc[0],**calculated))
    old=dict(np.load(ROOT/'runs/aws_mert_heads_v1/predictions.npz',allow_pickle=False))
    baseline_diff={}
    for family,old_name in [('metadata','metadata'),('combined_mert','summaries_mert_learned')]:
        delta=float(np.max(np.abs(predictions['f100_'+family+'_seed_230']-old[old_name][val])))
        if delta>1e-4:raise ValueError('Full-size baseline changed: '+family)
        baseline_diff[family]=delta
    output.mkdir(parents=True,exist_ok=True)
    for name,content in {**files,'job_description.json':outer['job_description.json']}.items():
        path=output/name
        if path.exists() and path.read_bytes()!=content:raise ValueError('Artifact changed: '+name)
        path.write_bytes(content)
    reported.to_csv(output/'train_validation_metrics.csv',index=False)
    pd.DataFrame(verified).to_csv(output/'verified_validation_metrics.csv',index=False)
    stats=pd.DataFrame(verified).groupby(['fraction','family']).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),spearman_mean=('spearman','mean'),artist_macro_mae_mean=('artist_macro_mae','mean')).reset_index()
    stats['n_training_tracks']=stats.fraction.map({f['fraction']:f['n_training_tracks'] for f in config['fractions']})
    stats.to_csv(output/'size_summary.csv',index=False)
    comparisons=[]
    for family in ['metadata','combined_mert']:
        for smaller,bigger in [('f025','f050'),('f050','f100')]:
            comparisons.append(dict(family=family,reference=smaller,candidate=bigger,seed=230,
                **bootstrap(predictions['y'],predictions[smaller+'_'+family+'_seed_230'],predictions[bigger+'_'+family+'_seed_230'],predictions['artist_ids'])))
    (output/'paired_size_bootstrap.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    public={k:v for k,v in config.items() if k not in ['bucket','output_prefix']}
    (output/'experiment_config.json').write_text(json.dumps(public,indent=2)+'\n')
    result=dict(status='completed',completed_runs=18,test_scored=False,validation_metrics_independently_recomputed=True,
        training_metrics='Reported by verified worker; per-track training predictions are not in this artifact.',
        full_size_baseline_max_abs_difference=baseline_diff,billable_seconds=receipt['BillableTimeInSeconds'],
        estimated_compute_usd=receipt['BillableTimeInSeconds']/3600*.736,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),artifact_sha256={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    (output/'verified_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    for family,group in stats.groupby('family'):
        ax.errorbar(group.n_training_tracks,group.mae_mean,yerr=group.mae_sd,marker='o',capsize=4,label=family)
    ax.set(xlabel='Training tracks in nested artist-component subsets',ylabel='Fixed-validation MAE',title='Artist-grouped data-size learning curve')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/'learning_curve.png',dpi=160);plt.close(fig)
    print(stats.to_string(index=False));print('Full-size reference reproduction:',baseline_diff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,default=ROOT/'runs/artist_learning_curve_v1');a=p.parse_args();main(a.archive,a.output)
