"""Prepare (without launching) a bounded semantic/fusion/pairwise development study.

`--study residual` instead prepares the proposal's gated residual fusion with an
adversarial follower head, its ablations, and same-job reference controls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
FAMILIES=['metadata_reference','metadata_flags','metadata_lyrics','metadata_mert_reference',
    'metadata_mert_flags','metadata_multimodal_concat','metadata_multimodal_gated',
    'summaries_mert_reference','summaries_mert_flags','summaries_multimodal_concat',
    'summaries_multimodal_broad','pair_pointwise','pair_pairwise','pair_joint']
# References first so they reproduce earlier predictions inside the same job.
RESIDUAL_FAMILIES=['metadata_reference','metadata_mert_flags','metadata_multimodal_concat',
    'residual_metadata_full','residual_metadata_noadv','residual_metadata_nogate',
    'residual_metadata_audio_full','residual_summaries_full']
STUDIES={
    'multimodal':dict(families=FAMILIES,out='aws_multimodal',prefix='multimodal-v1',job='encore-mert-benchmark-multimodal-v1',
        tag='semantic-fusion-matched-artist-pair-objectives',extra={}),
    'residual':dict(families=RESIDUAL_FAMILIES,out='aws_residual',prefix='residual-v1',job='encore-mert-benchmark-residual-v1',
        tag='gated-residual-fusion-adversarial-followers',
        extra=dict(adversarial_weight=.1,huber_delta=1.,follower_buckets=5,modality_dropout=.1,
            residual_note='y=f_m(m)+g(m)f_c(h); Huber on standardized targets plus lambda*CE(d(GRL(h)),follower quintile); content-only modality dropout during training.'))}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(study='multimodal'):
    spec=STUDIES[study]
    base=ROOT/'output/aws_mert_heads';semantic=ROOT/'output/aws_semantic_lyrics';verified=ROOT/'runs/semantic_lyrics_v1'
    if json.loads((verified/'verified_summary.json').read_text())['status']!='verified': raise ValueError('Verify extraction first')
    out=ROOT/'output'/spec['out'];out.mkdir(parents=True,exist_ok=True)
    source=pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',usecols=['track_id','album_id'],dtype=str).fillna('').set_index('track_id')
    with np.load(base/'training_data.npz',allow_pickle=False) as data:
        np.savez_compressed(out/'album_ids.npz',track_ids=data['track_ids'],album_ids=source.loc[data['track_ids'],'album_id'].to_numpy(dtype=str))
    shutil.copyfile(semantic/'development_ids.npz',out/'development_ids.npz')
    config=json.loads((base/'training_config.json').read_text())
    config.update(families=spec['families'],seeds=[230,231,232],worker_seconds=4800,
        output_prefix='encore-benchmark/outputs/'+spec['prefix'],
        semantic_config=json.loads((semantic/'training_config.json').read_text()),
        semantic_summary_sha256=sha(verified/'extraction_summary.json'),album_ids_sha256=sha(out/'album_ids.npz'),
        selection_rule='Global models: validation MAE. Matched pair-objective models: validation artist-macro ranking accuracy.',
        model_selection_note='Exploratory validation study. Primary seed230; others stability. No test extraction or scoring.',
        pair_objectives=['pointwise','pairwise','joint'],joint_pair_weight=1.,test_scored=False,**spec['extra'])
    config['training']='Global: AdamW lr0.0003 wd0.001, batch512, max60, validation MAE patience8/min_delta0.005. Paired: same optimizer/batch/epoch bound; len(train) artist-uniform pairs per epoch; select artist-macro ranking accuracy with patience8/min_delta0.0002.'
    config['preprocessing']='Reuse frozen training-only metadata/content encoders. Refit MERT normalization on observed training audio; fit lyric normalization on low-risk training lyrics and share it with the broad branch.'
    (out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    names=['album_ids.npz','development_ids.npz','training_config.json']
    for source in ['scripts/mert_models.py','scripts/multimodal_models.py','scripts/residual_fusion_models.py','scripts/artist_pairs.py','scripts/semantic_artifacts.py',
                   'scripts/aws/train_mert_heads_worker.py','scripts/aws/train_multimodal_worker.py']:
        path=ROOT/source;shutil.copyfile(path,out/path.name);names.append(path.name)
    for name in ['role_trust.json','role_policy.json','sagemaker_cloud.py']:
        shutil.copyfile(base/name,out/name);names.append(name)
    entry=(base/'heads_entry.py').read_text().replace('train_mert_heads_worker.py','train_multimodal_worker.py').replace('timeout=6500','timeout=5100')
    (out/'multimodal_entry.py').write_text(entry);names.append('multimodal_entry.py')
    job=json.loads((base/'training_job.json').read_text());job['TrainingJobName']=spec['job']
    job['StoppingCondition']['MaxRuntimeInSeconds']=5400
    job['AlgorithmSpecification']['ContainerArguments']=['python3 /opt/ml/input/data/code/multimodal_entry.py']
    template=job['InputDataConfig'][0];job['InputDataConfig']=[]
    for channel,prefix in [('code',spec['prefix']+'/code'),('data','heads-v1/data'),('cache','mert-cache-v1'),('lyrics','semantic-lyrics-v1/verified')]:
        item=json.loads(json.dumps(template));item['ChannelName']=channel
        item['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/'+prefix+'/'
        job['InputDataConfig'].append(item)
    job['Tags'][1]['Value']=spec['tag']
    (out/'training_job.json').write_text(json.dumps(job,indent=2)+'\n');names.append('training_job.json')
    review=dict(status='prepared_not_launched',region='us-west-2',bucket=config['bucket'],role_name='EncoreMertBenchmarkRole',
        max_job_seconds=5400,max_runtime_compute_usd=1.104,total_authorized_allowance_usd=10,role_policy_unchanged=True,
        file_sha256={name:sha(out/name) for name in names})
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    with tarfile.open(ROOT/'output'/('encore_'+study+'.tar.gz'),'w:gz') as archive:
        for name in names+['review.json']:archive.add(out/name,arcname='encore_'+study+'/'+name)
    print('Prepared',len(spec['families'])*3,'fits for',study+'; no launch. Stage only verified semantic embeddings/summary into approved input prefix.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',choices=sorted(STUDIES),default='multimodal')
    main(parser.parse_args().study)
