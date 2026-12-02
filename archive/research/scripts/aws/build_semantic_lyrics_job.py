"""Prepare bounded semantic extraction, no AWS mutation."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    base=ROOT/'output/aws_mert_heads';out=ROOT/'output/aws_semantic_lyrics';out.mkdir(exist_ok=True)
    source=ROOT/'data/processed/semantic_lyrics_v1';shutil.copyfile(source/'texts.jsonl.gz',out/'texts.jsonl.gz')
    quality=pd.read_csv(source/'quality_by_track.csv.gz').set_index('track_id')
    with np.load(base/'training_data.npz',allow_pickle=False) as d:
        ordered=quality.loc[d['track_ids']]
        np.savez_compressed(out/'development_ids.npz',track_ids=d['track_ids'],artist_ids=d['artist_ids'],split=d['split'],
            available=ordered.semantic_available.to_numpy(),low_risk=ordered.low_risk_text.to_numpy(),
            shared_with_training=ordered.text_seen_in_training.to_numpy(),normalized_text_sha256=ordered.text_sha256.to_numpy(dtype='<U64'))
    model=json.loads((ROOT/'data/external/lyrics_minilm/download_manifest.json').read_text())
    config=dict(model=model['model'],model_revision=model['revision'],model_file_sha256=model['file_sha256'],
        split_manifest_sha256=json.loads((base/'training_config.json').read_text())['split_manifest_sha256'],
        input_sha256={n:sha(out/n) for n in ['texts.jsonl.gz','development_ids.npz']},
        worker_seconds=3000,bucket='encore-mert-benchmark-461905260955-us-west-2',output_prefix='encore-benchmark/outputs/semantic-lyrics-v1',test_scored=False)
    (out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    names=['training_config.json','texts.jsonl.gz','development_ids.npz']
    for src in [ROOT/'scripts/download_lyric_model.py',ROOT/'scripts/semantic_lyric_encoder.py',ROOT/'scripts/aws/extract_semantic_lyrics_worker.py']:
        shutil.copyfile(src,out/src.name);names.append(src.name)
    for name in ['role_trust.json','role_policy.json','sagemaker_cloud.py']:shutil.copyfile(base/name,out/name);names.append(name)
    entry=(base/'heads_entry.py').read_text().replace("'numpy==1.26.4','scipy==1.13.1'","'numpy==1.26.4','scipy==1.13.1','transformers==4.38.2','tokenizers==0.15.2','huggingface-hub>=0.19.3,<1.0'")
    entry=entry.replace('train_mert_heads_worker.py','extract_semantic_lyrics_worker.py').replace('timeout=6500','timeout=3250')
    (out/'semantic_entry.py').write_text(entry);names.append('semantic_entry.py')
    job=json.loads((base/'training_job.json').read_text());job['TrainingJobName']='encore-mert-benchmark-semantic-lyrics-v1'
    job['StoppingCondition']['MaxRuntimeInSeconds']=3600
    job['AlgorithmSpecification']['ContainerArguments']=['python3 /opt/ml/input/data/code/semantic_entry.py']
    template=job['InputDataConfig'][0];job['InputDataConfig']=[]
    for channel in ['code','text']:
        item=json.loads(json.dumps(template));item['ChannelName']=channel
        item['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/semantic-lyrics-v1/'+channel+'/'
        job['InputDataConfig'].append(item)
    job['Tags'][1]['Value']='frozen-multilingual-lyric-encoding-no-labels'
    (out/'training_job.json').write_text(json.dumps(job,indent=2)+'\n');names.append('training_job.json')
    review=dict(status='prepared_not_launched',region='us-west-2',bucket=config['bucket'],role_name='EncoreMertBenchmarkRole',
        max_job_seconds=3600,max_runtime_compute_usd=.736,total_authorized_allowance_usd=10,role_policy_unchanged=True,
        file_sha256={n:sha(out/n) for n in names})
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    with tarfile.open(ROOT/'output/encore_semantic_lyrics.tar.gz','w:gz') as t:
        for name in names+['review.json']:t.add(out/name,arcname='encore_semantic_lyrics/'+name)
    print('Semantic extraction package ready; no labels, no test rows, no cloud launch.')


if __name__=='__main__':main()
