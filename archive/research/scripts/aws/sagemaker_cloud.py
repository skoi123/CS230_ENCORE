"""Run only in the user's authenticated CloudShell; no credentials are exported.

prepare mutates IAM and must receive action-time approval before browser execution.
launch creates one bounded job; status/retrieve only read AWS state/artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_text())


def main(action):
    import boto3
    plan = load('review.json')
    job = load('training_job.json')
    region, bucket, role = plan['region'], plan['bucket'], plan['role_name']
    account = boto3.client('sts').get_caller_identity()['Account']
    if account != job['RoleArn'].split(':')[4]:
        raise RuntimeError('Unexpected AWS account')
    for name, expected in plan['file_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Package hash mismatch: '+name)
    sm = boto3.client('sagemaker', region_name=region)
    s3 = boto3.client('s3', region_name=region)
    if action == 'prepare':
        iam = boto3.client('iam')
        # Fail if this name already exists; never silently expand an existing role.
        try:
            iam.get_role(RoleName=role)
        except iam.exceptions.NoSuchEntityException:
            pass
        else:
            raise RuntimeError('Role already exists; inspect it before reusing')
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={'LocationConstraint': region})
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
            'BlockPublicAcls': True, 'IgnorePublicAcls': True,
            'BlockPublicPolicy': True, 'RestrictPublicBuckets': True})
        s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={
            'Rules': [{'ApplyServerSideEncryptionByDefault': {'SSEAlgorithm': 'AES256'}}]})
        s3.put_bucket_tagging(Bucket=bucket, Tagging={'TagSet': job['Tags']})
        iam.create_role(RoleName=role, AssumeRolePolicyDocument=json.dumps(load('role_trust.json')),
                        Description='ENCORE 12-clip frozen-MERT benchmark; scoped S3 and logs',
                        Tags=job['Tags'])
        iam.put_role_policy(RoleName=role, PolicyName='EncoreMertBenchmarkOnly',
                            PolicyDocument=json.dumps(load('role_policy.json')))
        for name in ('manifest.json', 'mert_gpu_worker.py', 'sagemaker_entry.py'):
            s3.upload_file(str(ROOT/name), bucket, 'encore-benchmark/inputs/v1/'+name,
                           ExtraArgs={'ServerSideEncryption': 'AES256'})
        print(json.dumps({'prepared': True, 'bucket': bucket, 'role': role,
                          'job_launched': False}), flush=True)
    elif action == 'launch':
        # Recheck actual role/trust/policy and bucket privacy immediately before use.
        iam = boto3.client('iam')
        actual = iam.get_role(RoleName=role)['Role']['AssumeRolePolicyDocument']
        if actual != load('role_trust.json'):
            raise RuntimeError('Role trust differs from reviewed plan')
        actual = iam.get_role_policy(RoleName=role, PolicyName='EncoreMertBenchmarkOnly')['PolicyDocument']
        if actual != load('role_policy.json'):
            raise RuntimeError('Role policy differs from reviewed plan')
        if iam.list_attached_role_policies(RoleName=role)['AttachedPolicies']:
            raise RuntimeError('Unexpected attached policy')
        if iam.list_role_policies(RoleName=role)['PolicyNames'] != ['EncoreMertBenchmarkOnly']:
            raise RuntimeError('Unexpected additional inline policy')
        if not all(s3.get_public_access_block(Bucket=bucket)['PublicAccessBlockConfiguration'].values()):
            raise RuntimeError('Bucket public-access block is incomplete')
        response = sm.create_training_job(**job)
        print(json.dumps({'TrainingJobArn': response['TrainingJobArn']}), flush=True)
    elif action in ('status', 'retrieve'):
        d = sm.describe_training_job(TrainingJobName=job['TrainingJobName'])
        report = {k: d[k] for k in ('TrainingJobName', 'TrainingJobStatus', 'SecondaryStatus',
                                   'FailureReason', 'TrainingTimeInSeconds',
                                   'BillableTimeInSeconds', 'ModelArtifacts') if k in d}
        print(json.dumps(report, default=str), flush=True)
        if action == 'retrieve':
            if d['TrainingJobStatus'] != 'Completed':
                raise RuntimeError('Job has not completed successfully')
            uri = d['ModelArtifacts']['S3ModelArtifacts']
            actual_bucket, key = uri.removeprefix('s3://').split('/', 1)
            if actual_bucket != bucket or not key.startswith('encore-benchmark/outputs/'):
                raise RuntimeError('Unexpected output location')
            s3.download_file(bucket, key, str(ROOT/'model.tar.gz'))
            print('Saved model.tar.gz', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'launch', 'status', 'retrieve'])
    main(parser.parse_args().action)
