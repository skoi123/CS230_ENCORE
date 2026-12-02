"""Prepare a separate bounded depth/regularization experiment; no AWS calls."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from regularized_mert_models import experiment_grid,RegularizedMertRegressor


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    base=ROOT/'output/aws_mert_heads';out=ROOT/'output/aws_mert_regularization';out.mkdir(exist_ok=True)
    config=json.loads((base/'training_config.json').read_text())
    config.update(experiment='mert_depth_regularization_v1',seeds=[230,231,232],experiments=experiment_grid(),
        worker_seconds=3000,output_prefix='encore-benchmark/outputs/regularization-v1',
        reference_sha256={n:digest(ROOT/'runs/aws_mert_heads_v1'/n) for n in
            ['mert_normalizer.npz','summaries_mert_learned.pt','predictions.npz']},
        training='13 prespecified head/regularization settings x 3 seeds; original normalized inputs, fixed AdamW lr0.0003/MSE/batch512/max60/patience8/min_delta0.005; MERT frozen.',
        selection='Primary configuration selected on seed230 validation MAE; repeat seeds231/232 for stability. No test evaluation; not selection-adjusted uncertainty.')
    (out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    for src in [ROOT/'scripts/mert_models.py',ROOT/'scripts/regularized_mert_models.py',
                ROOT/'scripts/aws/train_mert_heads_worker.py',ROOT/'scripts/aws/train_regularized_heads_worker.py']:
        shutil.copyfile(src,out/src.name)
    for name in ['role_trust.json','role_policy.json','sagemaker_cloud.py']:
        shutil.copyfile(base/name,out/name)
    entry=(base/'heads_entry.py').read_text().replace('train_mert_heads_worker.py','train_regularized_heads_worker.py').replace('timeout=6500','timeout=3250')
    (out/'regularization_entry.py').write_text(entry)
    job=json.loads((base/'training_job.json').read_text());job['TrainingJobName']='encore-mert-benchmark-regularization-v1'
    job['StoppingCondition']['MaxRuntimeInSeconds']=3600
    job['AlgorithmSpecification']['ContainerArguments']=['python3 /opt/ml/input/data/code/regularization_entry.py']
    job['InputDataConfig'][0]['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/regularization-v1/code/'
    reference=json.loads(json.dumps(job['InputDataConfig'][1]));reference['ChannelName']='reference'
    reference['DataSource']['S3DataSource']['S3Uri']='s3://'+config['bucket']+'/encore-benchmark/inputs/regularization-v1/reference/'
    job['InputDataConfig'].append(reference);job['Tags'][1]['Value']='depth-regularization-controlled-study'
    (out/'training_job.json').write_text(json.dumps(job,indent=2)+'\n')
    names=['training_config.json','mert_models.py','regularized_mert_models.py','train_mert_heads_worker.py',
           'train_regularized_heads_worker.py','role_trust.json','role_policy.json','sagemaker_cloud.py',
           'regularization_entry.py','training_job.json']
    review=dict(status='prepared_not_launched',region='us-west-2',bucket=config['bucket'],role_name='EncoreMertBenchmarkRole',
        total_authorized_allowance_usd=10,prior_compute_estimate_usd=3.3590222222,
        max_runtime_compute_usd=.736,max_job_seconds=3600,role_policy_unchanged=True,
        file_sha256={n:digest(out/n) for n in names})
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    with tarfile.open(ROOT/'output/encore_regularization.tar.gz','w:gz') as tar:
        for n in names+['review.json']:tar.add(out/n,arcname='encore_regularization/'+n)
    for spec in config['experiments']:
        print(spec['name'],sum(p.numel() for p in RegularizedMertRegressor(1602,spec).parameters()))
    print('Prepared 39 runs; no job launched; maximum runtime compute $0.736 plus ancillary costs.')


if __name__=='__main__':main()
