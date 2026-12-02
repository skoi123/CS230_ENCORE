"""Prepare nested artist-component size experiment with refitted preprocessing."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import joblib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from research_data import load_content_development,nested_group_masks
from baseline_utils import MetadataEncoder
from content_utils import ContentEncoder


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=ROOT/'output/aws_learning_curve';out.mkdir(exist_ok=True)
    frame,numeric,provenance=load_content_development();masks=nested_group_masks(frame)
    base=ROOT/'output/aws_mert_heads';old=dict(np.load(base/'training_data.npz',allow_pickle=False))
    np.testing.assert_array_equal(frame.track_id.to_numpy(),old['track_ids'])
    config=json.loads((base/'training_config.json').read_text());config.update(experiment='artist_grouped_learning_curve_v1',
        output_prefix='encore-benchmark/outputs/learning-curve-v1',seeds=[230,231,232],worker_seconds=3000,
        group_order_seed=230,fractions=[],training='Fixed128/64 dropout0.2 AdamW lr0.0003 wd0.001 MSE batch512 max60 patience8/min_delta0.005; all preprocessing and target/MERT statistics refit per training fraction.',
        interpretation='One fixed nested component draw; repeats vary model initialization/shuffle, not subset draw. Model selection uses fixed validation artists; no test.')
    for fraction,mask in masks.items():
        tag=f'f{round(fraction*100):03d}';sub=frame.loc[mask]
        meta=MetadataEncoder(min_genre_artists=5).fit(sub);content=ContentEncoder(numeric).fit(sub)
        xm=meta.transform(frame);xc=content.transform(frame)
        xs=np.concatenate([xm,xc,frame[['has_audio_features','has_lyric_features']].to_numpy(dtype=np.float32)],axis=1)
        if fraction==1:
            np.testing.assert_array_equal(xm,old['x_metadata']);np.testing.assert_array_equal(xs,old['x_summaries'])
        joblib.dump(meta,out/(tag+'_metadata_encoder.joblib'));joblib.dump(content,out/(tag+'_content_encoder.joblib'))
        path=out/(tag+'.npz');np.savez_compressed(path,x_metadata=xm,x_summaries=xs,train_mask=mask)
        config['fractions'].append(dict(tag=tag,fraction=fraction,n_training_tracks=int(mask.sum()),
            n_training_artists=int(sub.artist_id.nunique()),n_training_components=int(sub.split_group_id.nunique()),
            metadata_dim=xm.shape[1],summary_dim=xs.shape[1],npz_sha256=sha(path),
            membership_sha256=hashlib.sha256('\n'.join(sub.track_id).encode()).hexdigest()))
        print(tag,config['fractions'][-1],flush=True)
    (out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    for src in [ROOT/'scripts/mert_models.py',ROOT/'scripts/aws/train_mert_heads_worker.py',ROOT/'scripts/aws/train_learning_curve_worker.py']:
        shutil.copyfile(src,out/src.name)
    for name in ['role_trust.json','role_policy.json','sagemaker_cloud.py']:shutil.copyfile(base/name,out/name)
    entry=(base/'heads_entry.py').read_text().replace('train_mert_heads_worker.py','train_learning_curve_worker.py').replace('timeout=6500','timeout=3250')
    (out/'learning_curve_entry.py').write_text(entry)
    job=json.loads((base/'training_job.json').read_text());job['TrainingJobName']='encore-mert-benchmark-learning-curve-v1'
    job['StoppingCondition']['MaxRuntimeInSeconds']=3600
    job['AlgorithmSpecification']['ContainerArguments']=['python3 /opt/ml/input/data/code/learning_curve_entry.py']
    job['InputDataConfig'][0]['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/learning-curve-v1/code/'
    fractions=json.loads(json.dumps(job['InputDataConfig'][1]));fractions['ChannelName']='fractions'
    fractions['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/learning-curve-v1/fractions/'
    job['InputDataConfig'].append(fractions);job['Tags'][1]['Value']='nested-artist-group-learning-curve'
    (out/'training_job.json').write_text(json.dumps(job,indent=2)+'\n')
    names=['training_config.json','mert_models.py','train_mert_heads_worker.py','train_learning_curve_worker.py',
           'learning_curve_entry.py','role_trust.json','role_policy.json','sagemaker_cloud.py','training_job.json']+[x['tag']+'.npz' for x in config['fractions']]
    review=dict(status='prepared_not_launched',region='us-west-2',bucket=config['bucket'],role_name='EncoreMertBenchmarkRole',
        max_job_seconds=3600,max_runtime_compute_usd=.736,prior_compute_estimate_usd=3.8652266667,
        total_authorized_allowance_usd=10,role_policy_unchanged=True,file_sha256={n:sha(out/n) for n in names})
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    with tarfile.open(ROOT/'output/encore_learning_curve.tar.gz','w:gz') as t:
        for n in names+['review.json']:t.add(out/n,arcname='encore_learning_curve/'+n)
    print('Prepared eighteen fits; no cloud job launched.',flush=True)


if __name__=='__main__':main()
