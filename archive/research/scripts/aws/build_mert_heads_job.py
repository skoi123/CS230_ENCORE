"""Build the bounded, development-only MERT head-training package locally."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from train_metadata_baselines import load_development
from content_utils import mask_unavailable


def main():
    out=ROOT/'output/aws_mert_heads';out.mkdir(exist_ok=True)
    train,val,provenance=load_development()
    frame=pd.concat([train,val],ignore_index=True)
    metadata_encoder=joblib.load(ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib')
    content_encoder=joblib.load(ROOT/'runs/content_baselines_v1/models/content_encoder.joblib')
    prep=provenance['model_inputs'];spotify=prep['spotify_descriptors'];lyrics=prep['precomputed_lyric_features']
    columns=['track_id','has_audio_features','has_lyric_features']+spotify+lyrics
    content=pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',usecols=columns)
    content=content.loc[content.track_id.isin(frame.track_id)].rename(columns={c:'spotify__'+c for c in spotify})
    audio_cols=prep['precomputed_audio_columns']
    audio=pd.read_csv(ROOT/prep['precomputed_audio_source'],usecols=['track_id']+audio_cols,
                      dtype={c:np.float32 for c in audio_cols})
    audio=audio.loc[audio.track_id.isin(frame.track_id)].rename(columns={c:'audio__'+c for c in audio_cols})
    content=content.merge(audio,on='track_id',how='left',validate='one_to_one')
    content=mask_unavailable(content,['audio__'+c for c in audio_cols],lyrics)
    frame=frame.merge(content,on='track_id',how='left',validate='one_to_one')
    x_meta=metadata_encoder.transform(frame)
    x_content=content_encoder.transform(frame)
    x_summary=np.concatenate([x_meta,x_content,frame[['has_audio_features','has_lyric_features']].to_numpy(dtype=np.float32)],axis=1)
    coverage=pd.read_csv(ROOT/'runs/aws_mert_full_v1/coverage_by_track.csv.gz').set_index('track_id')
    available=coverage.loc[frame.track_id,'status'].eq('success').to_numpy()
    np.savez_compressed(out/'training_data.npz',track_ids=frame.track_id.to_numpy(dtype='<U22'),
        artist_ids=frame.artist_id.to_numpy(dtype='<U22'),split=frame.split.to_numpy(dtype='<U10'),
        y=frame.popularity.to_numpy(dtype=np.float32),x_metadata=x_meta,x_summaries=x_summary,
        mert_available=available)
    raw=gzip.decompress((ROOT/'runs/aws_mert_full_v1/extraction_summary.json.gz').read_bytes())
    summary=json.loads(raw)
    config={'seed':230,'training_data_sha256':hashlib.sha256((out/'training_data.npz').read_bytes()).hexdigest(),
        'cache_summary_sha256':hashlib.sha256(raw).hexdigest(),
        'extraction_input_manifest_sha256':summary['input_manifest_sha256'],
        'split_manifest_sha256':summary['split_manifest_sha256'],'model_revision':summary['model_revision'],
        'bucket':'encore-mert-benchmark-461905260955-us-west-2',
        'output_prefix':'encore-benchmark/outputs/heads-v1','worker_seconds':6000,
        'training_tracks':len(train),'validation_tracks':len(val),'metadata_dimensions':x_meta.shape[1],
        'summary_dimensions':x_summary.shape[1],
        'preprocessing':'Reuse frozen original training-only metadata/content encoders; MERT normalization fitted on observed training windows only.',
        'training':'One prespecified config per family: AdamW lr=0.0003 wd=0.001, batch512, max60 epochs, validation MAE early stopping patience8/min_delta0.005, seed230.',
        'selection':'Checkpoint selection on validation; no test evaluation. Exploratory comparisons, not capacity matched.',
        'metadata_encoder_sha256':hashlib.sha256((ROOT/'runs/metadata_baselines_v1/models/metadata_encoder.joblib').read_bytes()).hexdigest(),
        'content_encoder_sha256':hashlib.sha256((ROOT/'runs/content_baselines_v1/models/content_encoder.joblib').read_bytes()).hexdigest()}
    (out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    for src in (ROOT/'scripts/aws/train_mert_heads_worker.py',ROOT/'scripts/mert_models.py'):
        shutil.copyfile(src,out/src.name)
    entry='''import os,subprocess,sys
from pathlib import Path
try:
    subprocess.run([sys.executable,'-m','pip','install','--target','/tmp/encore-deps','numpy==1.26.4','scipy==1.13.1'],check=True,timeout=600)
    subprocess.run([sys.executable,'/opt/ml/input/data/code/train_mert_heads_worker.py'],env=dict(os.environ,PYTHONPATH='/tmp/encore-deps',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),check=True,timeout=6500)
except Exception as error:
    p=Path('/opt/ml/output/failure');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(type(error).__name__+': '+str(error)[:1500]);raise
'''
    (out/'heads_entry.py').write_text(entry)
    base=ROOT/'output/aws_mert_sagemaker'
    for name in ('role_trust.json','role_policy.json','sagemaker_cloud.py'):
        shutil.copyfile(base/name,out/name)
    job=json.loads((base/'training_job.json').read_text())
    job['TrainingJobName']='encore-mert-benchmark-heads-v1'
    job['AlgorithmSpecification']['ContainerArguments']=['python3 /opt/ml/input/data/code/heads_entry.py']
    job['StoppingCondition']['MaxRuntimeInSeconds']=7200
    template=job['InputDataConfig'][0]
    job['InputDataConfig']=[]
    for channel,prefix in [('code','heads-v1/code'),('data','heads-v1/data'),('cache','mert-cache-v1')]:
        item=json.loads(json.dumps(template));item['ChannelName']=channel
        item['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/'+prefix+'/'
        job['InputDataConfig'].append(item)
    job['Tags'][1]['Value']='MERT-cache-validation-and-head-training'
    (out/'training_job.json').write_text(json.dumps(job,indent=2)+'\n')
    review={'status':'prepared_not_launched','region':'us-west-2','bucket':config['bucket'],'role_name':'EncoreMertBenchmarkRole',
        'max_job_seconds':7200,'max_runtime_compute_usd':1.472,'prior_compute_estimate_usd':3.2424888889,
        'total_authorized_allowance_usd':10,'role_policy_unchanged':True,
        'notes':'Validate every binary shard before fitting; no test tracks. Persistent cached inputs/results incur storage charges.',
        'file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='review.json'}}
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    with tarfile.open(ROOT/'output/encore_mert_heads.tar.gz','w:gz') as t:
        for p in sorted(out.iterdir()):t.add(p,arcname='encore_mert_heads/'+p.name)
    print(json.dumps({'tracks':len(frame),'train':len(train),'validation':len(val),
        'metadata_dimensions':x_meta.shape[1],'summary_dimensions':x_summary.shape[1],
        'mert_missing':int((~available).sum()),'bundle_bytes':(ROOT/'output/encore_mert_heads.tar.gz').stat().st_size},indent=2))


if __name__=='__main__':main()
