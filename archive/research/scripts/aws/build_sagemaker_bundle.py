"""Prepare reviewable SageMaker resources locally; never calls AWS."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/aws_mert_sagemaker'
ACCOUNT = '461905260955'
REGION = 'us-west-2'
BUCKET = f'encore-mert-benchmark-{ACCOUNT}-{REGION}'
ROLE = 'EncoreMertBenchmarkRole'
PREFIX = 'encore-benchmark'
IMAGE = ('763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:'
         '2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker')


def documents():
    trust = {'Version': '2012-10-17', 'Statement': [{
        'Effect': 'Allow', 'Principal': {'Service': 'sagemaker.amazonaws.com'},
        'Action': 'sts:AssumeRole', 'Condition': {
            'StringEquals': {'aws:SourceAccount': ACCOUNT},
            'ArnLike': {'aws:SourceArn': f'arn:aws:sagemaker:{REGION}:{ACCOUNT}:*'},
        },
    }]}
    policy = {'Version': '2012-10-17', 'Statement': [
        {'Sid': 'LocateBenchmarkBucket', 'Effect': 'Allow',
         'Action': 's3:GetBucketLocation', 'Resource': f'arn:aws:s3:::{BUCKET}'},
        {'Sid': 'ListBenchmarkPrefix', 'Effect': 'Allow', 'Action': 's3:ListBucket',
         'Resource': f'arn:aws:s3:::{BUCKET}',
         'Condition': {'StringLike': {'s3:prefix': [PREFIX, PREFIX+'/*']}}},
        {'Sid': 'ReadBenchmarkInputs', 'Effect': 'Allow', 'Action': 's3:GetObject',
         'Resource': f'arn:aws:s3:::{BUCKET}/{PREFIX}/inputs/*'},
        {'Sid': 'WriteBenchmarkOutputs', 'Effect': 'Allow',
         'Action': ['s3:PutObject', 's3:AbortMultipartUpload'],
         'Resource': f'arn:aws:s3:::{BUCKET}/{PREFIX}/outputs/*'},
        {'Sid': 'AuthorizeOfficialImagePull', 'Effect': 'Allow',
         'Action': 'ecr:GetAuthorizationToken', 'Resource': '*'},
        {'Sid': 'PullOfficialPyTorchImage', 'Effect': 'Allow',
         'Action': ['ecr:BatchCheckLayerAvailability', 'ecr:GetDownloadUrlForLayer',
                    'ecr:BatchGetImage'],
         'Resource': f'arn:aws:ecr:{REGION}:763104351884:repository/pytorch-training'},
        {'Sid': 'CreateTrainingLogGroup', 'Effect': 'Allow',
         'Action': 'logs:CreateLogGroup',
         'Resource': f'arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:*'},
        {'Sid': 'WriteBenchmarkLogs', 'Effect': 'Allow',
         'Action': ['logs:CreateLogStream', 'logs:PutLogEvents'],
         'Resource': f'arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:log-stream:encore-mert-benchmark-*'},
    ]}
    job = {
        'TrainingJobName': 'encore-mert-benchmark-v1',
        'RoleArn': f'arn:aws:iam::{ACCOUNT}:role/{ROLE}',
        'AlgorithmSpecification': {
            'TrainingImage': IMAGE, 'TrainingInputMode': 'File',
            'ContainerEntrypoint': ['/bin/bash', '-lc'],
            'ContainerArguments': ['python3 /opt/ml/input/data/code/sagemaker_entry.py'],
            'EnableSageMakerMetricsTimeSeries': False,
        },
        'InputDataConfig': [{'ChannelName': 'code', 'DataSource': {'S3DataSource': {
            'S3DataType': 'S3Prefix',
            'S3Uri': f's3://{BUCKET}/{PREFIX}/inputs/v1/',
            'S3DataDistributionType': 'FullyReplicated',
        }}}],
        'OutputDataConfig': {'S3OutputPath': f's3://{BUCKET}/{PREFIX}/outputs/'},
        'ResourceConfig': {'InstanceType': 'ml.g4dn.xlarge', 'InstanceCount': 1,
                           'VolumeSizeInGB': 30},
        'StoppingCondition': {'MaxRuntimeInSeconds': 3600},
        'EnableManagedSpotTraining': False,
        'EnableNetworkIsolation': False,
        'EnableInterContainerTrafficEncryption': True,
        'Environment': {'PYTHONUNBUFFERED': '1'},
        'Tags': [{'Key': 'Project', 'Value': 'ENCORE'},
                 {'Key': 'Purpose', 'Value': '12-clip-MERT-benchmark'}],
    }
    return trust, policy, job


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('mert_gpu_worker.py', 'sagemaker_entry.py', 'sagemaker_cloud.py'):
        shutil.copyfile(ROOT/'scripts/aws'/name, OUT/name)
    manifest = json.loads((ROOT/'output/aws_mert_benchmark/manifest.json').read_text())
    manifest.update(planning_instance='ml.g4dn.xlarge', planning_region=REGION,
                    planning_instance_usd_per_hour=0.736)
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    trust, policy, job = documents()
    for name, data in [('role_trust.json', trust), ('role_policy.json', policy),
                       ('training_job.json', job)]:
        (OUT/name).write_text(json.dumps(data, indent=2)+'\n')
    review = {
        'status': 'approved_not_launched', 'region': REGION,
        'bucket': BUCKET, 'role_name': ROLE, 'instance': 'ml.g4dn.xlarge',
        'instance_count': 1, 'training_clips': len(manifest['tracks']),
        'max_training_runtime_seconds': 3600, 'hourly_compute_usd': 0.736,
        'compute_at_runtime_limit_usd': 0.736, 'benchmark_total_allowance_usd': 10,
        'cost_limits': 'Runtime limit is not an account-wide hard spending cap; input download/startup and storage/logs may add charges.',
        'resources': 'One private encrypted S3 bucket, one scoped SageMaker execution role, one GPU training job. No notebook, endpoint, warm pool, or user access keys.',
        'credit_scope': 'Stanford credit applicable-products list includes Amazon SageMaker; billing application remains subject to AWS credit terms.',
        'price_source': 'https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-west-2/index.json',
        'image_source': 'https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/pytorch-training/2.8-gpu-sagemaker.yml',
    }
    review['file_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in OUT.iterdir() if p.is_file() and p.name != 'review.json'}
    (OUT/'review.json').write_text(json.dumps(review, indent=2)+'\n')
    print(json.dumps(review, indent=2))


if __name__ == '__main__':
    main()
