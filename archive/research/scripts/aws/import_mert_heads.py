"""Verify AWS head artifacts and evaluate development predictions only.

Input: a regular-file tar.gz containing model.tar.gz and job_description.json.
The extraction cache stays in S3; its complete binary audit runs on the GPU job.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from import_sagemaker_result import unpack_regular

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))


def metrics(y, pred, artists):
    err = np.abs(y-pred)
    _, group = np.unique(artists, return_inverse=True)
    return dict(mae=float(err.mean()), rmse=float(np.sqrt(np.mean((y-pred)**2))),
                spearman=float(spearmanr(y,pred).statistic),
                artist_macro_mae=float((np.bincount(group,weights=err)/np.bincount(group)).mean()))


def bootstrap(y, reference, candidate, artists):
    """Paired cluster resampling; retain all songs of a sampled artist together."""
    _, group = np.unique(artists,return_inverse=True)
    counts = np.bincount(group)
    improvement = np.bincount(group,weights=np.abs(y-reference)-np.abs(y-candidate))
    rng = np.random.default_rng(230)
    means, macros = [], []
    for _ in range(20):
        ix = rng.integers(len(counts),size=(100,len(counts)))
        means.extend(improvement[ix].sum(axis=1)/counts[ix].sum(axis=1))
        macros.extend((improvement/counts)[ix].mean(axis=1))
    return dict(mae_improvement=float(improvement.sum()/counts.sum()),
                mae_improvement_95pct=np.quantile(means,[.025,.975]).tolist(),
                macro_mae_improvement=float((improvement/counts).mean()),
                macro_mae_improvement_95pct=np.quantile(macros,[.025,.975]).tolist(),
                replicates=2000,unit='validation artist',
                limitation='Exploratory validation comparisons; intervals do not account for model selection.')


def main(archive, output):
    files_outer = unpack_regular(archive.read_bytes(),max_bytes=100*1024*1024)
    if set(files_outer)!={'model.tar.gz','job_description.json'}:
        raise ValueError('Expected model archive and AWS receipt')
    receipt=json.loads(files_outer['job_description.json'])
    plan=json.loads((ROOT/'output/aws_mert_heads/training_job.json').read_text())
    if receipt['TrainingJobStatus']!='Completed':raise ValueError('Job not completed')
    for field in ('TrainingJobName','RoleArn','ResourceConfig','StoppingCondition'):
        if receipt[field]!=plan[field]:raise ValueError('Job differs: '+field)
    actual_channels={c['ChannelName']:c for c in receipt['InputDataConfig']}
    if set(actual_channels)!={c['ChannelName'] for c in plan['InputDataConfig']}:
        raise ValueError('Unexpected input channels')
    for channel in plan['InputDataConfig']:
        if actual_channels[channel['ChannelName']]['DataSource']!=channel['DataSource']:
            raise ValueError('Input source differs')
    if receipt['AlgorithmSpecification']['TrainingImage']!=plan['AlgorithmSpecification']['TrainingImage']:
        raise ValueError('Unexpected image')
    files=unpack_regular(files_outer['model.tar.gz'],max_bytes=100*1024*1024)
    run=json.loads(files['run_summary.json'])
    families=run['families_completed']
    expected_families={'metadata','metadata_availability','summaries','summaries_availability',
        'mert_fixed','metadata_mert_fixed','metadata_mert_learned','summaries_mert_learned'}
    if len(set(families))!=len(families) or not set(families)<=expected_families:
        raise ValueError('Unexpected model families')
    if run['status']=='completed' and set(families)!=expected_families:
        raise ValueError('Incomplete model list marked completed')
    if run['status'] not in ('completed','partial_time_limit') or run['test_scored']:
        raise ValueError('Unexpected training status or test use')
    expected={'run_summary.json','mert_normalizer.npz','cache_validation.json','predictions.npz',
              'metrics.json','learning_curves.json'}|{f+'.pt' for f in families}
    if set(files)!=expected:raise ValueError('Unexpected artifact membership')
    config=json.loads((ROOT/'output/aws_mert_heads/training_config.json').read_text())
    audit=json.loads(files['cache_validation.json'])
    if (audit['status']!='all_shards_verified' or audit['shards']!=4059 or audit['tracks']!=64942 or
        audit['successful']!=64662 or audit['missing']!=280 or audit['cross_split_identical_audio_groups']!=0 or
        audit['split_manifest_sha256']!=config['split_manifest_sha256'] or
        audit['extraction_input_manifest_sha256']!=config['extraction_input_manifest_sha256']):
        raise ValueError('Cache validation mismatch')
    raw=(ROOT/'output/aws_mert_heads/training_data.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['training_data_sha256']:
        raise ValueError('Local training inputs changed')
    with np.load(io.BytesIO(raw),allow_pickle=False) as labels:
        data=dict(np.load(io.BytesIO(files['predictions.npz']),allow_pickle=False))
        for key in ('track_ids','artist_ids','split','y','mert_available'):
            np.testing.assert_array_equal(data[key],labels[key])
    if set(data)!={'track_ids','artist_ids','split','y','mert_available'}|set(families):
        raise ValueError('Unexpected prediction columns')
    if not set(data['split'])=={'train','validation'}:raise ValueError('Unexpected partitions')
    reported=json.loads(files['metrics.json'])
    checked=[]
    for family in families:
        pred=data[family]
        if pred.shape!=data['y'].shape or not np.isfinite(pred).all() or pred.min()<0 or pred.max()>100:
            raise ValueError('Invalid predictions')
        for split in ('train','validation'):
            mask=data['split']==split
            row=dict(model=family,split=split,n_tracks=int(mask.sum()),
                **metrics(data['y'][mask],pred[mask],data['artist_ids'][mask]))
            matching=[r for r in reported if r['model']==family and r['split']==split]
            if len(matching)!=1:raise ValueError('Ambiguous metrics')
            for key in ('mae','rmse','spearman','artist_macro_mae'):
                np.testing.assert_allclose(row[key],matching[0][key],rtol=0,atol=1e-6)
            checked.append(row)
    # Validate own saved state dicts without executing pickled application classes.
    import torch
    from mert_models import MertRegressor
    for family in families:
        checkpoint=torch.load(io.BytesIO(files[family+'.pt']),map_location='cpu',weights_only=True)
        if checkpoint['family']!=family or checkpoint['training_config']!=config:
            raise ValueError('Checkpoint provenance mismatch')
        if family.endswith('_learned'):
            model=MertRegressor(metadata_dim=checkpoint['context_dim'])
        else:
            model=torch.nn.Sequential(torch.nn.Linear(checkpoint['input_dim'],128),torch.nn.ReLU(),
                torch.nn.Dropout(.2),torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(64,1))
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        if sum(p.numel() for p in model.parameters())!=checkpoint['trainable_parameters']:
            raise ValueError('Parameter count mismatch')
    output.mkdir(parents=True,exist_ok=True)
    for name,content in {**files,'job_description.json':files_outer['job_description.json']}.items():
        destination=output/name
        if destination.exists() and destination.read_bytes()!=content:raise ValueError('Artifact differs: '+name)
        destination.write_bytes(content)
    pd.DataFrame(checked).to_csv(output/'verified_metrics.csv',index=False)
    # Compare the same validation rows, with explicit missingness/dedup sensitivity.
    val=data['split']=='validation'
    # Audio hashes come from the committed extraction summary, not availability assumptions.
    import gzip
    summary=json.loads(gzip.decompress((ROOT/'runs/aws_mert_full_v1/extraction_summary.json.gz').read_bytes()))
    audio_hash={r['track_id']:r.get('audio_sha256') for r in summary['records']}
    seen=set();unique=val.copy()
    for i in np.flatnonzero(val):
        digest=audio_hash[data['track_ids'][i]]
        if digest and digest in seen:unique[i]=False
        if digest:seen.add(digest)
    scopes={'all_validation':val,'audio_observed_validation':val&data['mert_available'],
            'unique_preview_validation':unique}
    rows=[];comparisons=[]
    contrasts=[('metadata','metadata_mert_fixed'),('metadata_availability','metadata_mert_fixed'),
               ('metadata_mert_fixed','metadata_mert_learned'),
               ('summaries','summaries_mert_learned'),('summaries_availability','summaries_mert_learned')]
    for scope,mask in scopes.items():
        for family in families:
            rows.append(dict(scope=scope,model=family,n_tracks=int(mask.sum()),
                **metrics(data['y'][mask],data[family][mask],data['artist_ids'][mask])))
        for reference,candidate in contrasts:
            if reference in families and candidate in families:
                comparisons.append(dict(scope=scope,reference=reference,candidate=candidate,
                    **bootstrap(data['y'][mask],data[reference][mask],data[candidate][mask],data['artist_ids'][mask])))
    pd.DataFrame(rows).to_csv(output/'validation_sensitivity.csv',index=False)
    (output/'paired_bootstrap.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    # Ranking is descriptive evaluation of absolute-score models, not pairwise-loss training.
    from evaluate_development_robustness import pairwise_scores, pair_bootstrap
    frame=pd.DataFrame(dict(track_id=data['track_ids'][val],artist_id=data['artist_ids'][val],popularity=data['y'][val],
                            **{f:data[f][val] for f in families}))
    albums=pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',usecols=['track_id','album_id'])
    frame=frame.merge(albums,on='track_id',validate='one_to_one')
    pairs=[];pair_intervals=[]
    for scope,keys in [('same_artist',['artist_id']),('same_artist_album',['artist_id','album_id'])]:
        scores,values=pairwise_scores(frame,families,keys,scope);pairs.extend(scores)
        for reference,candidate in contrasts:
            if reference in families and candidate in families:
                pair_intervals.append(dict(scope=scope,**pair_bootstrap(values,reference,candidate)))
    pd.DataFrame(pairs).to_csv(output/'within_artist_ranking.csv',index=False)
    (output/'within_artist_bootstrap.json').write_text(json.dumps(pair_intervals,indent=2)+'\n')
    verified=dict(status=run['status'],families=families,test_scored=False,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        billable_seconds=receipt['BillableTimeInSeconds'],
        compute_estimate_usd=receipt['BillableTimeInSeconds']/3600*.736,
        prior_compute_estimate_usd=3.2424888889,
        cumulative_compute_estimate_usd=3.2424888889+receipt['BillableTimeInSeconds']/3600*.736,
        costs_exclude='S3, requests, logs and credits',
        artifact_sha256={name:hashlib.sha256(content).hexdigest() for name,content in files.items()})
    (output/'verified_summary.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(pd.DataFrame(checked).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/aws_mert_heads_v1')
    args=parser.parse_args();main(args.archive,args.output)
